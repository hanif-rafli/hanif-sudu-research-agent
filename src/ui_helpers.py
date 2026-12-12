"""Pure UI state, conversation-turn grouping, and thread-resolution helpers.

Kept free of Streamlit runtime imports so conversation parsing, trace label
formatting, and URL thread-parameter resolution can be unit-tested deterministically.
"""

import uuid
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from src.citations import extract_cited_ids
from src.nodes import extract_message_text
from src.persistence import ThreadMetadata
from src.state import SourceRecord


@dataclass(frozen=True)
class TurnView:
    """User-facing representation of one persisted conversation turn.

    Attributes:
        user_text: Text submitted by the user in this turn.
        assistant_text: Terminal grounded synthesis text produced by ``responder_node``.
        tools_called: Unique tool names executed during this turn, in invocation order.
        had_tool_errors: ``True`` if any ``ToolMessage`` in this turn carried ``status="error"``.
        used_research: ``True`` if the turn executed ``researcher_node`` rather than taking
            the direct ``planner -> responder`` shortcut.
        turn_errors: Concise diagnostic error summaries recorded during this turn only.
        cited_source_ids: Unique ``S#`` citation identifiers referenced in ``assistant_text``.
    """

    user_text: str
    assistant_text: str
    tools_called: tuple[str, ...]
    had_tool_errors: bool
    used_research: bool
    turn_errors: tuple[str, ...] = ()
    cited_source_ids: tuple[str, ...] = ()


def _extract_tool_error_summary(raw_content: str) -> str:
    """Extract the concise diagnostic summary line from a fenced ``<tool_error>`` payload."""
    for line in raw_content.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned in {"<tool_error>", "</tool_error>"}:
            continue
        if cleaned.startswith("Guidance:"):
            continue
        return cleaned
    return "Tool execution failed."


def extract_conversation_turns(messages: list[BaseMessage]) -> list[TurnView]:
    """Group persisted LangGraph messages into user-facing ``TurnView`` items.

    Hides intermediate tool-call stubs, raw ``ToolMessage`` blocks, and intermediate
    researcher notes from the main chat transcript while preserving the exact tool
    names and error status needed to render each turn's collapsed execution trace
    across browser refreshes.

    Args:
        messages: Chronological list of messages loaded from ``SqliteSaver``.

    Returns:
        Ordered list of ``TurnView`` records, one per ``HumanMessage``.
    """
    turns: list[TurnView] = []
    current_user: str | None = None
    ai_text_messages: list[str] = []
    tools_seen: list[str] = []
    turn_errors: list[str] = []
    had_tool_errors = False
    saw_tool_activity = False

    def flush() -> None:
        if current_user is None:
            return
        assistant_text = ai_text_messages[-1] if ai_text_messages else ""
        # A direct planner -> responder shortcut produces at most one AIMessage and
        # zero tool activity; a research turn produces tool activity or intermediate notes.
        used_research = saw_tool_activity or len(ai_text_messages) > 1
        turns.append(
            TurnView(
                user_text=current_user,
                assistant_text=assistant_text,
                tools_called=tuple(tools_seen),
                had_tool_errors=had_tool_errors,
                used_research=used_research,
                turn_errors=tuple(turn_errors),
                cited_source_ids=extract_cited_ids(assistant_text),
            )
        )

    for msg in messages:
        if isinstance(msg, HumanMessage) or msg.type == "human":
            flush()
            current_user = extract_message_text(msg.content).strip()
            ai_text_messages = []
            tools_seen = []
            turn_errors = []
            had_tool_errors = False
            saw_tool_activity = False
            continue

        if current_user is None:
            continue

        if isinstance(msg, ToolMessage) or msg.type == "tool":
            saw_tool_activity = True
            tool_name = str(getattr(msg, "name", "") or "").strip()
            if tool_name and tool_name not in tools_seen:
                tools_seen.append(tool_name)
            if getattr(msg, "status", "success") == "error":
                had_tool_errors = True
                summary = _extract_tool_error_summary(extract_message_text(msg.content))
                if summary not in turn_errors:
                    turn_errors.append(summary)
            continue

        if isinstance(msg, AIMessage) or msg.type == "ai":
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                saw_tool_activity = True
                for call in tool_calls:
                    name = str(call.get("name") or "").strip()
                    if name and name not in tools_seen:
                        tools_seen.append(name)
            text = extract_message_text(msg.content).strip()
            if text:
                ai_text_messages.append(text)

    flush()
    return turns


def format_trace_label(turn: TurnView) -> str:
    """Build a concise plain-text execution path summary for a completed turn.

    Args:
        turn: Grouped ``TurnView`` record.

    Returns:
        Single-line node-and-tool path string without timing telemetry.
    """
    if turn.tools_called:
        tool_list = ", ".join(turn.tools_called)
        suffix = " [tool error recovered]" if turn.had_tool_errors else ""
        return f"Trace: planner -> researcher -> tools ({tool_list}) -> responder{suffix}"
    if turn.used_research:
        return "Trace: planner -> researcher -> responder"
    return "Trace: planner -> responder (answered from thread state)"


def new_thread_id() -> str:
    """Generate a compact unique thread identifier for Streamlit sessions."""
    return f"ui-{uuid.uuid4().hex[:8]}"


def resolve_active_thread_id(
    query_thread: str | None,
    saved_threads: list[ThreadMetadata],
    *,
    force_new: bool = False,
) -> str:
    """Determine the active ``thread_id`` from URL query parameters and SQLite history.

    Resolution order:
        1. If ``force_new`` is ``True``, return a newly generated thread ID.
        2. If ``query_thread`` is a non-empty string, return it directly so browser
           refreshes preserve the exact active thread.
        3. If ``saved_threads`` is non-empty, reopen the most recently updated thread.
        4. Otherwise generate a new thread ID.

    Args:
        query_thread: Raw ``thread`` query parameter from ``st.query_params``.
        saved_threads: Existing threads ordered newest-first from ``ThreadMetadataStore``.
        force_new: When ``True``, bypass existing thread lookup and allocate a fresh ID.

    Returns:
        Resolved ``thread_id`` string.
    """
    if force_new:
        return new_thread_id()
    cleaned = (query_thread or "").strip()
    if cleaned:
        return cleaned
    if saved_threads:
        return saved_threads[0].thread_id
    return new_thread_id()


def partition_sources_by_citation(
    sources: list[SourceRecord],
    turns: list[TurnView],
) -> tuple[list[SourceRecord], list[SourceRecord]]:
    """Split thread sources into cited vs. uncited lists while preserving order.

    Args:
        sources: All ``SourceRecord`` entries stored in ``ResearchState["sources"]``.
        turns: Extracted conversation turns for the active thread.

    Returns:
        Two-tuple ``(cited_sources, uncited_sources)`` where ``cited_sources`` contains
        records referenced by at least one assistant turn in ``turns``.
    """
    cited_ids: set[str] = set()
    for turn in turns:
        cited_ids.update(turn.cited_source_ids)

    cited: list[SourceRecord] = []
    uncited: list[SourceRecord] = []
    for src in sources:
        if src["id"] in cited_ids:
            cited.append(src)
        else:
            uncited.append(src)
    return cited, uncited
