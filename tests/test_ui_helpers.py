"""Unit tests for pure Streamlit UI state, trace reconstruction, and thread resolution."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.persistence import ThreadMetadata
from src.state import SourceRecord
from src.ui_helpers import (
    extract_conversation_turns,
    format_trace_label,
    partition_sources_by_citation,
    resolve_active_thread_id,
)


def test_extract_conversation_turns_groups_research_and_shortcut_turns() -> None:
    """Turn 1 collapses tool calls and notes into one TurnView; Turn 2 detects the direct shortcut."""
    messages = [
        # Turn 1: multi-tool research turn
        HumanMessage(content="Explain MES OEE and 2026 manufacturing AI trends."),
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c1", "name": "search_knowledge_base", "args": {"query": "MES OEE"}},
                {"id": "c2", "name": "web_search", "args": {"query": "manufacturing AI 2026"}},
            ],
        ),
        ToolMessage(content="KB result", name="search_knowledge_base", tool_call_id="c1", status="success"),
        ToolMessage(content="Web result", name="web_search", tool_call_id="c2", status="success"),
        AIMessage(content="Intermediate researcher notes."),
        AIMessage(content="Final cited answer for Turn 1.\n\n### Sources\n- [S1]"),
        # Turn 2: planner -> responder shortcut
        HumanMessage(content="Summarize that in 2 bullets."),
        AIMessage(content="- Bullet 1\n- Bullet 2"),
    ]

    turns = extract_conversation_turns(messages)
    assert len(turns) == 2

    t1, t2 = turns
    assert t1.user_text == "Explain MES OEE and 2026 manufacturing AI trends."
    assert t1.assistant_text.startswith("Final cited answer for Turn 1.")
    assert t1.tools_called == ("search_knowledge_base", "web_search")
    assert t1.used_research is True
    assert t1.had_tool_errors is False
    assert (
        format_trace_label(t1)
        == "Trace: planner -> researcher -> tools (search_knowledge_base, web_search) -> responder"
    )

    assert t2.user_text == "Summarize that in 2 bullets."
    assert t2.assistant_text == "- Bullet 1\n- Bullet 2"
    assert t2.tools_called == ()
    assert t2.used_research is False
    assert format_trace_label(t2) == "Trace: planner -> responder (answered from thread state)"


def test_extract_conversation_turns_flags_recovered_tool_errors() -> None:
    """Tool errors attach strictly to the failing turn and do not leak onto later clean turns."""
    messages = [
        HumanMessage(content="Check WMS KPIs and live news."),
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c1", "name": "web_search", "args": {"query": "warehouse news"}},
                {"id": "c2", "name": "search_knowledge_base", "args": {"query": "WMS KPIs"}},
            ],
        ),
        ToolMessage(
            content="<tool_error>\n[TRANSIENT] web_search: RatelimitException: 429\nGuidance: Retry later.\n</tool_error>",
            name="web_search",
            tool_call_id="c1",
            status="error",
        ),
        ToolMessage(content="KB excerpt", name="search_knowledge_base", tool_call_id="c2", status="success"),
        AIMessage(content="Fallback synthesis grounded in local KB."),
        HumanMessage(content="Summarize that in one sentence."),
        AIMessage(content="WMS tracks order fill rate and inventory accuracy."),
    ]

    turns = extract_conversation_turns(messages)
    assert len(turns) == 2
    assert turns[0].had_tool_errors is True
    assert turns[0].turn_errors == ("[TRANSIENT] web_search: RatelimitException: 429",)
    assert "[tool error recovered]" in format_trace_label(turns[0])
    assert turns[1].had_tool_errors is False
    assert turns[1].turn_errors == ()


def test_resolve_active_thread_id_respects_query_param_and_history() -> None:
    """Query parameter takes precedence over latest saved thread, while force_new allocates fresh IDs."""
    saved = [
        ThreadMetadata(thread_id="ui-latest", title="Recent", updated_at="2026-12-12 06:00:00 UTC"),
        ThreadMetadata(thread_id="ui-older", title="Older", updated_at="2026-12-12 05:00:00 UTC"),
    ]

    assert resolve_active_thread_id("ui-older", saved) == "ui-older"
    assert resolve_active_thread_id(None, saved) == "ui-latest"
    assert resolve_active_thread_id("  ", saved) == "ui-latest"

    fresh_empty = resolve_active_thread_id(None, [])
    assert fresh_empty.startswith("ui-")

    forced = resolve_active_thread_id("ui-older", saved, force_new=True)
    assert forced.startswith("ui-")
    assert forced != "ui-older"


def test_partition_sources_by_citation_separates_cited_and_uncited_in_order() -> None:
    """TurnView records cited IDs and partition_sources_by_citation preserves source ordering."""
    messages = [
        HumanMessage(content="Explain OEE and 2026 AI trends."),
        AIMessage(
            content="OEE is 85% [S1] and AI agents automate ERP [[S3]](https://example.com/ai)."
        ),
    ]
    turns = extract_conversation_turns(messages)
    assert turns[0].cited_source_ids == ("S1", "S3")

    sources: list[SourceRecord] = [
        {"id": "S1", "tool": "search_knowledge_base", "title": "MES", "location": "mes.md § OEE", "snippet": "..."},
        {"id": "S2", "tool": "search_knowledge_base", "title": "WMS", "location": "wms.md § KPI", "snippet": "..."},
        {"id": "S3", "tool": "web_search", "title": "AI Trends", "location": "https://example.com/ai", "snippet": "..."},
    ]
    cited, uncited = partition_sources_by_citation(sources, turns)
    assert [s["id"] for s in cited] == ["S1", "S3"]
    assert [s["id"] for s in uncited] == ["S2"]
