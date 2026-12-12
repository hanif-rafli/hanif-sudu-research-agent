"""Minimal monochrome Streamlit web interface for the LangGraph Research Assistant Agent.

Uses a restrained dark-grey-and-white palette configured via ``.streamlit/config.toml``
and minimal structural CSS. Persists conversations and verified sources in SQLite
(shared with ``cli.py``), syncs active threads across browser refreshes via ``?thread=``,
and renders only data-bearing elements (per-turn node/tool execution traces, verified
sources, and runtime error notices when present).
"""

import html
from typing import Any

import streamlit as st

from src.citations import extract_domain
from src.config import ConfigurationError, Settings, build_llm, load_settings
from src.errors import classify_error
from src.graph import build_research_graph, run_research_turn
from src.nodes import extract_message_text
from src.persistence import PersistenceError, ThreadMetadataStore, create_checkpointer
from src.retrieval import BM25Retriever, KnowledgeBaseError, KnowledgeBaseManager
from src.state import SourceRecord
from src.tools import ToolRegistry, build_default_tool_registry
from src.ui_helpers import (
    TurnView,
    extract_conversation_turns,
    format_trace_label,
    new_thread_id,
    partition_sources_by_citation,
    resolve_active_thread_id,
)

MONOCHROME_CSS = """
<style>
    .stApp {
        background-color: #141414;
        color: #F2F2F2;
    }
    section[data-testid="stSidebar"] {
        background-color: #1C1C1C;
        border-right: 1px solid #2E2E2E;
    }
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        text-align: left;
        justify-content: flex-start;
        background-color: #1C1C1C;
        color: #D4D4D4;
        border: 1px solid #2E2E2E;
        border-radius: 6px;
        font-weight: 400;
        padding: 0.45rem 0.7rem;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #262626;
        color: #FFFFFF;
        border-color: #4A4A4A;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #2A2A2A;
        color: #FFFFFF;
        border-color: #F2F2F2;
        font-weight: 600;
    }
    div[data-testid="stChatMessage"] {
        background-color: #191919;
        border: 1px solid #2A2A2A;
        border-radius: 8px;
        padding: 0.75rem 1rem;
    }
    div[data-testid="stExpander"] {
        background-color: #181818;
        border: 1px solid #2E2E2E;
        border-radius: 6px;
    }
    .mono-notice {
        background-color: #1C1C1C;
        border: 1px solid #5A5A5A;
        border-left: 3px solid #F2F2F2;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin: 0.75rem 0;
        color: #E5E5E5;
        font-size: 0.9rem;
    }
    .mono-notice-title {
        font-weight: 600;
        color: #FFFFFF;
        margin-bottom: 0.35rem;
    }
    .source-meta {
        color: #A3A3A3;
        font-size: 0.82rem;
        word-break: break-all;
    }
    .sidebar-section-label {
        color: #A3A3A3;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 1rem;
        margin-bottom: 0.45rem;
    }
    hr {
        border-color: #2E2E2E;
    }
</style>
"""


def _render_notice(title: str, lines: list[str]) -> None:
    """Render a monochrome bordered notice box for real configuration or runtime errors."""
    safe_title = html.escape(title)
    body_items = "".join(f"<div>- {html.escape(line)}</div>" for line in lines)
    st.markdown(
        f'<div class="mono-notice">'
        f'<div class="mono-notice-title">{safe_title}</div>'
        f"{body_items}"
        f"</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def _load_runtime_resources() -> (
    tuple[Settings, BM25Retriever, KnowledgeBaseManager, ToolRegistry, Any]
):
    """Initialize settings, BM25 retriever, KB manager, tool registry, and Gemini client.

    Caching ``ToolRegistry`` preserves the thread-safe ``TTLCache`` and per-backend
    ``CircuitBreaker`` state across Streamlit script reruns, while sharing the live
    ``BM25Retriever`` instance so uploads and deletions take effect immediately.
    """
    settings = load_settings(require_api_key=True)
    retriever = BM25Retriever(settings.knowledge_base_dir, settings.user_kb_dir)
    kb_manager = KnowledgeBaseManager(
        settings.knowledge_base_dir,
        settings.user_kb_dir,
        retriever,
    )
    registry = build_default_tool_registry(
        retriever,
        tavily_api_key=settings.tavily_api_key,
        cache_ttl_seconds=settings.tool_cache_ttl_seconds,
        timeout_seconds=settings.tool_timeout_seconds,
    )
    llm = build_llm(settings)
    return settings, retriever, kb_manager, registry, llm


def _load_thread_state(
    settings: Settings,
    registry: ToolRegistry,
    llm: Any,
    thread_id: str,
) -> dict[str, Any]:
    """Read the persisted LangGraph checkpoint state for ``thread_id`` from SQLite."""
    with create_checkpointer("sqlite", settings.checkpoint_db_path) as checkpointer:
        graph = build_research_graph(llm, registry, checkpointer=checkpointer)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        return dict(snapshot.values) if snapshot and snapshot.values else {}


def _render_source_entry(src: SourceRecord) -> None:
    """Render one sidebar source record with domain, clickable link, and collapsed excerpt."""
    st.markdown(f"**[{src['id']}] {src['title']}**")
    loc = src["location"]
    if loc.startswith(("http://", "https://")):
        domain = extract_domain(loc)
        if domain:
            st.markdown(
                f'<div class="source-meta">{html.escape(domain)}</div>',
                unsafe_allow_html=True,
            )
        st.markdown(f"[{loc}]({loc})")
    else:
        st.markdown(
            f'<div class="source-meta">{html.escape(loc)}</div>',
            unsafe_allow_html=True,
        )
    if src.get("snippet"):
        with st.expander("Excerpt", expanded=False):
            st.write(src["snippet"])


def _render_sidebar(
    meta_store: ThreadMetadataStore,
    retriever: BM25Retriever,
    kb_manager: KnowledgeBaseManager,
    active_thread_id: str,
    sources: list[SourceRecord],
    turns: list[TurnView],
) -> None:
    """Render the monochrome sidebar with threads, KB management, and partitioned sources."""
    with st.sidebar:
        if st.button("+ New Thread", key="new_thread_btn"):
            fresh_id = new_thread_id()
            st.session_state["thread_id"] = fresh_id
            st.query_params["thread"] = fresh_id
            st.rerun()

        threads = meta_store.list_threads()
        saved_ids = {item.thread_id for item in threads}

        if threads:
            st.markdown(
                '<div class="sidebar-section-label">Conversations</div>',
                unsafe_allow_html=True,
            )
            for item in threads:
                is_active = item.thread_id == active_thread_id
                if st.button(
                    item.title,
                    key=f"thread_{item.thread_id}",
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state["thread_id"] = item.thread_id
                    st.query_params["thread"] = item.thread_id
                    st.rerun()

        if active_thread_id in saved_ids:
            st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
            if st.button("Delete Thread", key="delete_thread_btn"):
                meta_store.delete_thread(active_thread_id)
                remaining = meta_store.list_threads()
                next_id = remaining[0].thread_id if remaining else new_thread_id()
                st.session_state["thread_id"] = next_id
                st.query_params["thread"] = next_id
                st.rerun()

        st.divider()
        docs = retriever.list_documents()
        with st.expander(f"Knowledge Base ({len(docs)})", expanded=False):
            uploader_nonce = int(st.session_state.get("kb_uploader_nonce", 0))
            uploaded = st.file_uploader(
                "Upload .pdf, .txt, or .md",
                type=["pdf", "txt", "md"],
                key=f"kb_uploader_{uploader_nonce}",
            )
            if st.button("Add Document", key="kb_add_btn", disabled=uploaded is None):
                if uploaded is not None:
                    try:
                        kb_manager.add_document(uploaded.name, uploaded.getvalue())
                        st.session_state.pop("kb_error", None)
                        st.session_state["kb_uploader_nonce"] = uploader_nonce + 1
                        st.rerun()
                    except KnowledgeBaseError as exc:
                        st.session_state["kb_error"] = str(exc)

            kb_error = st.session_state.get("kb_error")
            if kb_error:
                _render_notice("Knowledge Base Error", [kb_error])

            for doc in docs:
                section_word = "section" if doc.chunk_count == 1 else "sections"
                tier_note = " · bundled" if not doc.deletable else ""
                st.markdown(
                    f'<div class="source-meta"><strong>{html.escape(doc.filename)}</strong>'
                    f" · {doc.chunk_count} {section_word}{tier_note}</div>",
                    unsafe_allow_html=True,
                )
                if doc.deletable and st.button("Remove", key=f"kb_del_{doc.filename}"):
                    try:
                        kb_manager.delete_document(doc.filename)
                        st.session_state.pop("kb_error", None)
                        st.rerun()
                    except KnowledgeBaseError as exc:
                        st.session_state["kb_error"] = str(exc)

        cited_sources, uncited_sources = partition_sources_by_citation(sources, turns)
        if cited_sources or uncited_sources:
            st.divider()
            if cited_sources:
                st.markdown(
                    f'<div class="sidebar-section-label">Cited Sources ({len(cited_sources)})</div>',
                    unsafe_allow_html=True,
                )
                for src in cited_sources:
                    _render_source_entry(src)
            if uncited_sources:
                with st.expander(f"Other Retrieved ({len(uncited_sources)})", expanded=False):
                    for src in uncited_sources:
                        _render_source_entry(src)


def _stream_live_turn(
    settings: Settings,
    registry: ToolRegistry,
    llm: Any,
    meta_store: ThreadMetadataStore,
    thread_id: str,
    prompt: str,
) -> None:
    """Execute one research turn with live node/tool status updates and persist metadata."""
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        final_answer = ""
        error_lines: list[str] = []
        visited_nodes: list[str] = []
        tools_used: list[str] = []

        try:
            with (
                st.status("Running workflow...", expanded=True) as status_box,
                create_checkpointer("sqlite", settings.checkpoint_db_path) as checkpointer,
            ):
                graph = build_research_graph(llm, registry, checkpointer=checkpointer)
                for event in run_research_turn(
                    graph,
                    thread_id,
                    prompt,
                    max_steps=settings.max_steps,
                ):
                    visited_nodes.append(event.node)

                    if event.node == "planner":
                        needs = event.update.get("needs_research")
                        plan = event.update.get("research_plan") or []
                        st.write(f"planner — needs_research={needs}, sub_questions={len(plan)}")
                    elif event.node == "researcher":
                        msgs = event.update.get("messages") or []
                        calls = getattr(msgs[-1], "tool_calls", None) if msgs else None
                        if calls:
                            names = [str(c.get("name", "")) for c in calls]
                            for name in names:
                                if name and name not in tools_used:
                                    tools_used.append(name)
                            st.write(f"researcher — requested {', '.join(names)}")
                        else:
                            st.write("researcher — evidence gathered")
                    elif event.node == "tools":
                        src_count = len(event.update.get("sources") or [])
                        errs = event.update.get("error_log") or []
                        if errs:
                            error_lines.extend(errs)
                            st.write(f"tools — {src_count} new source(s), {len(errs)} error(s) handled")
                        else:
                            st.write(f"tools — {src_count} new source(s)")
                    elif event.node in {"responder", "__error_handler__responder"}:
                        msgs = event.update.get("messages") or []
                        if msgs:
                            final_answer = extract_message_text(msgs[-1].content)
                        st.write(f"{event.node} — synthesis complete")
                    elif event.node == "recursion_guard":
                        errs = event.update.get("error_log") or []
                        error_lines.extend(errs)
                        st.write("recursion_guard — execution budget reached")
                    else:
                        st.write(event.node)

                tool_part = f" ({', '.join(tools_used)})" if tools_used else ""
                summary_label = f"Trace: {' -> '.join(visited_nodes)}{tool_part}"
                status_box.update(label=summary_label, state="complete", expanded=False)

            meta_store.upsert_thread(thread_id, prompt)
            st.query_params["thread"] = thread_id

            if final_answer:
                st.markdown(final_answer)
            if error_lines:
                _render_notice("Runtime Warnings / Errors", error_lines)
            st.rerun()

        except Exception as exc:
            classified = classify_error(exc)
            _render_notice(
                f"Execution Error ({classified.category})",
                [classified.summary, classified.llm_guidance],
            )


def main() -> None:
    """Render the Streamlit Research Assistant application."""
    st.set_page_config(
        page_title="Research Assistant",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(MONOCHROME_CSS, unsafe_allow_html=True)

    try:
        settings, retriever, kb_manager, registry, llm = _load_runtime_resources()
        meta_store = ThreadMetadataStore(settings.checkpoint_db_path)
    except (ConfigurationError, PersistenceError) as exc:
        st.title("Research Assistant")
        _render_notice("Startup Error", [str(exc)])
        return

    saved_threads = meta_store.list_threads()
    query_thread = st.query_params.get("thread")
    if isinstance(query_thread, list):
        query_thread = query_thread[0] if query_thread else None

    if "thread_id" not in st.session_state:
        resolved = resolve_active_thread_id(query_thread, saved_threads)
        st.session_state["thread_id"] = resolved
        st.query_params["thread"] = resolved
    elif query_thread and query_thread != st.session_state["thread_id"]:
        st.session_state["thread_id"] = query_thread

    active_thread_id: str = st.session_state["thread_id"]

    try:
        state_values = _load_thread_state(settings, registry, llm, active_thread_id)
    except PersistenceError as exc:
        st.title("Research Assistant")
        _render_notice("Persistence Error", [str(exc)])
        return

    sources: list[SourceRecord] = list(state_values.get("sources") or [])
    turns = extract_conversation_turns(list(state_values.get("messages") or []))

    _render_sidebar(meta_store, retriever, kb_manager, active_thread_id, sources, turns)

    st.markdown("### Research Assistant")

    for turn in turns:
        with st.chat_message("user"):
            st.markdown(turn.user_text)
        if turn.assistant_text:
            with st.chat_message("assistant"):
                with st.expander(format_trace_label(turn), expanded=False):
                    if turn.tools_called:
                        st.write("Tools executed: " + ", ".join(turn.tools_called))
                    else:
                        st.write("No external tools executed on this turn.")
                st.markdown(turn.assistant_text)
                if turn.turn_errors:
                    _render_notice("Runtime Warnings / Errors", list(turn.turn_errors))

    prompt = st.chat_input("Ask a research question...")
    if prompt and prompt.strip():
        _stream_live_turn(settings, registry, llm, meta_store, active_thread_id, prompt.strip())


if __name__ == "__main__":
    main()
