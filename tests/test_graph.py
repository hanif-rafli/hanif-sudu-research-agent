"""Deterministic end-to-end LangGraph workflow, fault-tolerance, and SQLite persistence tests.

All tests inject real library exception classes and scripted LLM runnables so the
suite verifies genuine production error paths rapidly in CI without live API keys.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import ddgs.exceptions as ddgs_exc
import langchain_google_genai.chat_models as lc_genai
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import RetryPolicy

from src.errors import is_transient_llm_error
from src.graph import build_research_graph, export_mermaid, run_research_turn
from src.nodes import build_researcher_messages, extract_message_text
from src.persistence import ThreadMetadataStore, create_checkpointer
from src.retrieval import BM25Retriever
from src.state import ResearchPlan
from src.tools import build_default_tool_registry

FAST_RETRY_POLICY = RetryPolicy(
    initial_interval=0.0,
    backoff_factor=1.0,
    max_interval=0.0,
    max_attempts=3,
    jitter=False,
    retry_on=is_transient_llm_error,
)


class _ScriptedRunnable:
    """Minimal runnable wrapper returning scripted outputs per invocation."""

    def __init__(self, handler: Callable[[list[BaseMessage]], Any]) -> None:
        self._handler = handler

    def invoke(self, messages: list[BaseMessage]) -> Any:
        return self._handler(messages)


class FakeResearchLLM:
    """Scripted chat-model double supporting structured output, bound tools, and synthesis."""

    def __init__(
        self,
        *,
        planner_fn: Callable[[list[BaseMessage]], ResearchPlan],
        researcher_fn: Callable[[list[BaseMessage]], AIMessage],
        responder_fn: Callable[[list[BaseMessage]], AIMessage],
    ) -> None:
        self._planner_fn = planner_fn
        self._researcher_fn = researcher_fn
        self._responder_fn = responder_fn

    def with_structured_output(self, _schema: type) -> _ScriptedRunnable:
        return _ScriptedRunnable(self._planner_fn)

    def bind_tools(self, _tools: list[Any]) -> _ScriptedRunnable:
        return _ScriptedRunnable(self._researcher_fn)

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        return self._responder_fn(messages)


def _make_registry(ddgs_fn: Callable[[str, int, float], list[dict[str, str]]] | None = None):
    kb_dir = Path(__file__).resolve().parent.parent / "knowledge_base"
    retriever = BM25Retriever(kb_dir)
    default_fn = ddgs_fn or (
        lambda _q, _k, _t: [
            {
                "title": "2026 Enterprise Manufacturing AI",
                "url": "https://example.com/manufacturing-ai-2026",
                "snippet": "Stateful agents automate ERP and WMS exception reconciliation.",
            }
        ]
    )
    return build_default_tool_registry(
        retriever,
        max_tool_retries=1,
        ddgs_search_fn=default_fn,
        sleep_fn=lambda _s: None,
    )


def test_turn1_mandatory_research_guard_and_parallel_tools() -> None:
    """Turn 1 upgrades answer_from_history to research, executes both tools, and cites sources."""
    researcher_calls = 0

    def planner_fn(_msgs):
        return ResearchPlan(route="answer_from_history", sub_questions=[], reasoning="Attempted skip.")

    def researcher_fn(_msgs):
        nonlocal researcher_calls
        researcher_calls += 1
        if researcher_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_kb_1",
                        "name": "search_knowledge_base",
                        "args": {"query": "MES ERP OEE benchmark", "top_k": 2},
                    },
                    {
                        "id": "call_web_1",
                        "name": "web_search",
                        "args": {"query": "manufacturing AI agents 2026", "max_results": 2},
                    },
                ],
            )
        return AIMessage(content="Evidence gathered from local KB and web search.")

    def responder_fn(_msgs):
        return AIMessage(content="MES tracks OEE [S1] and AI agents automate ERP exceptions [S3].")

    llm = FakeResearchLLM(planner_fn=planner_fn, researcher_fn=researcher_fn, responder_fn=responder_fn)
    registry = _make_registry()

    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, registry, checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        mermaid = export_mermaid(graph)
        assert "planner" in mermaid and "researcher" in mermaid and "tools" in mermaid

        events = list(run_research_turn(graph, "t-parallel", "Explain MES OEE and 2026 manufacturing AI."))
        assert [e.node for e in events] == ["planner", "researcher", "tools", "researcher", "responder"]

        state = graph.get_state({"configurable": {"thread_id": "t-parallel"}}).values
        assert state["route"] == "research"
        assert {s["tool"] for s in state["sources"]} == {"search_knowledge_base", "web_search"}
        final_text = extract_message_text(state["messages"][-1].content)
        assert "### Sources" in final_text
        assert "[S1]" in final_text


def test_real_ddgs_ratelimit_fallback_emits_error_tool_message_and_uses_kb() -> None:
    """Real ddgs RatelimitException emits ToolMessage(status='error') while local KB still grounds answer."""
    pass_count = 0

    def failing_ddgs(*_args):
        raise ddgs_exc.RatelimitException("429 DuckDuckGo rate limit")

    def planner_fn(_msgs):
        return ResearchPlan(route="research", sub_questions=["WMS KPIs", "Web trends"])

    def researcher_fn(_msgs):
        nonlocal pass_count
        pass_count += 1
        if pass_count == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_web_err", "name": "web_search", "args": {"query": "warehouse AI trends"}},
                    {"id": "call_kb_ok", "name": "search_knowledge_base", "args": {"query": "WMS order fill rate", "top_k": 2}},
                ],
            )
        return AIMessage(content="Web rate-limited; proceeding with local WMS knowledge base.")

    def responder_fn(_msgs):
        return AIMessage(content="Web search was rate-limited. WMS tracks order fill rate [S1].\n\n### Sources\n- [S1]")

    llm = FakeResearchLLM(planner_fn=planner_fn, researcher_fn=researcher_fn, responder_fn=responder_fn)
    registry = _make_registry(ddgs_fn=failing_ddgs)

    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, registry, checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        events = list(run_research_turn(graph, "t-err", "Explain WMS KPIs and latest trends."))
        assert [e.node for e in events] == ["planner", "researcher", "tools", "researcher", "responder"]

        state = graph.get_state({"configurable": {"thread_id": "t-err"}}).values
        tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        assert any(m.name == "web_search" and m.status == "error" for m in tool_msgs)
        assert any(m.name == "search_knowledge_base" and m.status == "success" for m in tool_msgs)
        assert len(state["error_log"]) == 1
        assert "[TRANSIENT] web_search:" in state["error_log"][0]
        assert any(s["tool"] == "search_knowledge_base" for s in state["sources"])


def test_langgraph_retry_policy_retries_transient_rate_limit_but_not_auth_error() -> None:
    """RetryPolicy retries GoogleRateLimitError to recovery and fails fast on GoogleAuthenticationError."""
    planner_attempts = 0

    def flaky_planner(_msgs):
        nonlocal planner_attempts
        planner_attempts += 1
        if planner_attempts == 1:
            raise lc_genai.GoogleRateLimitError("429 temporary burst")
        return ResearchPlan(route="research", sub_questions=["ERP modules"])

    def researcher_fn(_msgs):
        return AIMessage(content="Ready to answer.")

    def responder_fn(_msgs):
        return AIMessage(content="Recovered after retry.\n\n### Sources\n- None")

    llm_ok = FakeResearchLLM(planner_fn=flaky_planner, researcher_fn=researcher_fn, responder_fn=responder_fn)
    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm_ok, _make_registry(), checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        events = list(run_research_turn(graph, "t-retry", "Explain ERP."))
        assert planner_attempts == 2
        assert [e.node for e in events] == ["planner", "researcher", "responder"]

    auth_attempts = 0

    def auth_failing_planner(_msgs):
        nonlocal auth_attempts
        auth_attempts += 1
        raise lc_genai.GoogleAuthenticationError("401 invalid API key")

    llm_bad_key = FakeResearchLLM(
        planner_fn=auth_failing_planner,
        researcher_fn=researcher_fn,
        responder_fn=responder_fn,
    )
    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm_bad_key, _make_registry(), checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        with pytest.raises(lc_genai.GoogleAuthenticationError):
            list(run_research_turn(graph, "t-auth", "Explain ERP."))
        assert auth_attempts == 1


def test_planner_structured_output_failure_degrades_to_default_plan() -> None:
    """OutputParserException in planner triggers planner_error_handler so research still completes."""
    pass_count = 0

    def broken_planner(_msgs):
        raise OutputParserException("Model emitted malformed JSON")

    def researcher_fn(_msgs):
        nonlocal pass_count
        pass_count += 1
        if pass_count == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_1", "name": "search_knowledge_base", "args": {"query": "OEE benchmark", "top_k": 1}}
                ],
            )
        return AIMessage(content="Fetched OEE benchmark.")

    def responder_fn(_msgs):
        return AIMessage(content="World-class OEE is 85% [S1].\n\n### Sources\n- [S1]")

    llm = FakeResearchLLM(planner_fn=broken_planner, researcher_fn=researcher_fn, responder_fn=responder_fn)
    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, _make_registry(), checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        events = list(run_research_turn(graph, "t-plan-fallback", "What is world-class OEE?"))
        assert [e.node for e in events] == [
            "__error_handler__planner",
            "researcher",
            "tools",
            "researcher",
            "responder",
        ]

        state = graph.get_state({"configurable": {"thread_id": "t-plan-fallback"}}).values
        assert any("[PLANNER_FALLBACK]" in e for e in state["error_log"])
        assert state["research_plan"] == ["What is world-class OEE?"]


def test_unknown_tool_and_invalid_tool_args_return_error_tool_messages() -> None:
    """Hallucinated tool names and invalid args return ToolMessage(status='error') without crashing."""
    pass_count = 0

    def planner_fn(_msgs):
        return ResearchPlan(route="research", sub_questions=["Check OEE"])

    def researcher_fn(_msgs):
        nonlocal pass_count
        pass_count += 1
        if pass_count == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "bad_name", "name": "nonexistent_tool", "args": {"query": "OEE"}},
                    {"id": "bad_args", "name": "search_knowledge_base", "args": {"query": "   ", "top_k": 99}},
                ],
            )
        if pass_count == 2:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "good_call", "name": "search_knowledge_base", "args": {"query": "OEE benchmark", "top_k": 1}}
                ],
            )
        return AIMessage(content="Recovered after correcting tool call.")

    def responder_fn(_msgs):
        return AIMessage(content="World-class OEE is 85% [S1].\n\n### Sources\n- [S1]")

    llm = FakeResearchLLM(planner_fn=planner_fn, researcher_fn=researcher_fn, responder_fn=responder_fn)
    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, _make_registry(), checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        events = list(run_research_turn(graph, "t-val", "What is world-class OEE?"))
        assert [e.node for e in events] == [
            "planner",
            "researcher",
            "tools",
            "researcher",
            "tools",
            "researcher",
            "responder",
        ]
        state = graph.get_state({"configurable": {"thread_id": "t-val"}}).values
        tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        assert sum(1 for m in tool_msgs if m.status == "error") == 2
        assert sum(1 for m in tool_msgs if m.status == "success") == 1
        assert len(state["sources"]) == 1


def test_responder_degrades_to_source_excerpts_when_final_llm_call_fails() -> None:
    """If responder LLM fails after retries exhaust, responder_error_handler preserves verified sources."""
    pass_count = 0

    def planner_fn(_msgs):
        return ResearchPlan(route="research", sub_questions=["MES overview"])

    def researcher_fn(_msgs):
        nonlocal pass_count
        pass_count += 1
        if pass_count == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_kb", "name": "search_knowledge_base", "args": {"query": "MES ISA-95", "top_k": 1}}
                ],
            )
        return AIMessage(content="Evidence retrieved.")

    def failing_responder(_msgs):
        raise lc_genai.GoogleRateLimitError("429 synthesis quota exhausted")

    llm = FakeResearchLLM(planner_fn=planner_fn, researcher_fn=researcher_fn, responder_fn=failing_responder)
    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, _make_registry(), checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        events = list(run_research_turn(graph, "t-resp-deg", "Explain MES."))
        assert [e.node for e in events] == [
            "planner",
            "researcher",
            "tools",
            "researcher",
            "__error_handler__responder",
        ]
        state = graph.get_state({"configurable": {"thread_id": "t-resp-deg"}}).values
        final_text = extract_message_text(state["messages"][-1].content)
        assert "Degraded Response" in final_text
        assert "[S1]" in final_text
        assert any("[RESPONDER_DEGRADED]" in e for e in state["error_log"])


def test_max_steps_bound_and_recursion_limit_guard() -> None:
    """max_steps terminates tool loops cleanly, and tight recursion_limit yields recursion_guard."""

    def planner_fn(_msgs):
        return ResearchPlan(route="research", sub_questions=["Loop test"])

    def looping_researcher(_msgs):
        return AIMessage(
            content="",
            tool_calls=[
                {"id": "call_loop", "name": "search_knowledge_base", "args": {"query": "ERP modules", "top_k": 1}}
            ],
        )

    def responder_fn(_msgs):
        return AIMessage(content="Synthesized after step budget.\n\n### Sources\n- [S1]")

    llm = FakeResearchLLM(planner_fn=planner_fn, researcher_fn=looping_researcher, responder_fn=responder_fn)

    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, _make_registry(), checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        events = list(run_research_turn(graph, "t-bound", "Keep searching ERP.", max_steps=2))
        assert [e.node for e in events] == ["planner", "researcher", "tools", "researcher", "responder"]

        # Force GraphRecursionError before max_steps is reached.
        rec_events = list(
            run_research_turn(graph, "t-rec", "Force recursion guard.", max_steps=10, recursion_limit=3)
        )
        assert rec_events[-1].node == "recursion_guard"
        assert "[RECURSION_LIMIT]" in rec_events[-1].update["error_log"][0]


def test_cross_restart_sqlite_persistence_and_turn2_shortcut(tmp_path: Path) -> None:
    """State persists across closing and reopening SQLite, and Turn 2 shortcuts planner -> responder."""
    db_path = tmp_path / "checkpoints.db"
    registry = _make_registry()
    meta_store = ThreadMetadataStore(db_path)

    pass_count = 0

    def planner_t1(_msgs):
        return ResearchPlan(route="research", sub_questions=["ERP and MES roles"])

    def researcher_t1(_msgs):
        nonlocal pass_count
        pass_count += 1
        if pass_count == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_t1", "name": "search_knowledge_base", "args": {"query": "ERP MES integration", "top_k": 1}}
                ],
            )
        return AIMessage(content="Retrieved ERP and MES integration notes.")

    def responder_t1(_msgs):
        return AIMessage(content="ERP handles Level 4 planning; MES handles Level 3 execution [S1].\n\n### Sources\n- [S1]")

    llm_t1 = FakeResearchLLM(planner_fn=planner_t1, researcher_fn=researcher_t1, responder_fn=responder_t1)

    with create_checkpointer("sqlite", db_path) as cp1:
        graph1 = build_research_graph(llm_t1, registry, checkpointer=cp1, llm_retry_policy=FAST_RETRY_POLICY)
        events1 = list(run_research_turn(graph1, "session-42", "How do ERP and MES interact?"))
        assert [e.node for e in events1] == ["planner", "researcher", "tools", "researcher", "responder"]
        meta_store.upsert_thread("session-42", "How do ERP and MES interact?")

    def planner_t2(_msgs):
        return ResearchPlan(
            route="answer_from_history",
            sub_questions=[],
            reasoning="Formatting prior answer.",
        )

    def researcher_should_not_run(_msgs):
        raise AssertionError("researcher_node should not execute when Turn 2 shortcuts to responder")

    def responder_t2(_msgs):
        return AIMessage(content="- ERP: planning\n- MES: execution [S1]\n\n### Sources\n- [S1]")

    llm_t2 = FakeResearchLLM(planner_fn=planner_t2, researcher_fn=researcher_should_not_run, responder_fn=responder_t2)

    with create_checkpointer("sqlite", db_path) as cp2:
        graph2 = build_research_graph(llm_t2, registry, checkpointer=cp2, llm_retry_policy=FAST_RETRY_POLICY)
        events2 = list(run_research_turn(graph2, "session-42", "Summarize that in 2 bullets."))
        assert [e.node for e in events2] == ["planner", "responder"]

        restored = graph2.get_state({"configurable": {"thread_id": "session-42"}}).values
        assert restored["step_count"] == 0
        assert len(restored["sources"]) == 1
        assert len(restored["messages"]) >= 6

    threads = meta_store.list_threads()
    assert len(threads) == 1
    assert threads[0].thread_id == "session-42"

    meta_store.delete_thread("session-42")
    assert meta_store.list_threads() == []


def test_responder_citation_postprocessing_url_dedup_and_zero_citation_turn() -> None:
    """Graph canonicalizes/deduplicates web URLs, hyperlinks citations, strips hallucinations, and omits Sources when uncited."""
    call_idx = 0

    def duplicate_utm_ddgs(_q: str, _k: int, _t: float) -> list[dict[str, str]]:
        return [
            {
                "title": "ERP Trends 2026",
                "url": "https://example.com/erp-2026/?utm_source=ddg#top",
                "snippet": "Cloud ERP platforms adopt agentic workflows.",
            },
            {
                "title": "ERP Trends 2026 Duplicate",
                "url": "https://example.com/erp-2026",
                "snippet": "Duplicate tracking-free URL.",
            },
        ]

    def planner_fn(msgs):
        # Turn 1 researches; Turn 2 shortcuts conversationally.
        user_turns = [m for m in msgs if m.type == "human"]
        if len(user_turns) <= 1 and "Just confirm" not in extract_message_text(msgs[-1].content):
            return ResearchPlan(route="research", sub_questions=["ERP trends"])
        return ResearchPlan(route="conversational_or_clarify", sub_questions=[])

    def researcher_fn(_msgs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c_web", "name": "web_search", "args": {"query": "ERP trends 2026", "max_results": 2}}
                ],
            )
        return AIMessage(content="Web search complete.")

    resp_turn = 0

    def responder_fn(_msgs):
        nonlocal resp_turn
        resp_turn += 1
        if resp_turn == 1:
            return AIMessage(
                content="Cloud ERP uses agentic workflows [S1] and unverified claim [S99]."
            )
        return AIMessage(
            content="Sure, let me know what topic you want next.\n\n### Sources\n- None"
        )

    llm = FakeResearchLLM(
        planner_fn=planner_fn,
        researcher_fn=researcher_fn,
        responder_fn=responder_fn,
    )
    registry = _make_registry(ddgs_fn=duplicate_utm_ddgs)

    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, registry, checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        list(run_research_turn(graph, "t-cite", "What are 2026 ERP trends?"))
        state1 = graph.get_state({"configurable": {"thread_id": "t-cite"}}).values

        # Canonical URL deduplication collapses tracking/fragment variants into one source.
        assert len(state1["sources"]) == 1
        assert state1["sources"][0]["location"] == "https://example.com/erp-2026"
        reply1 = extract_message_text(state1["messages"][-1].content)
        assert "[[S1]](https://example.com/erp-2026)" in reply1
        assert "[S99]" not in reply1
        assert "### Sources" in reply1
        assert "[ERP Trends 2026](https://example.com/erp-2026)" in reply1
        assert any("[CITATION_SANITIZED]" in e for e in state1["error_log"])

        list(run_research_turn(graph, "t-cite", "Just confirm you can help with cars."))
        state2 = graph.get_state({"configurable": {"thread_id": "t-cite"}}).values
        reply2 = extract_message_text(state2["messages"][-1].content)
        assert "### Sources" not in reply2
        assert reply2 == "Sure, let me know what topic you want next."


def test_turn1_conversational_route_bypasses_researcher_while_history_route_is_guarded() -> None:
    """Turn 1 conversational_or_clarify routes straight to responder; answer_from_history upgrades to research."""
    captured_system_prompts: list[str] = []

    def planner_conv(_msgs):
        return ResearchPlan(
            route="conversational_or_clarify",
            sub_questions=[],
            reasoning="Greeting / capability question.",
        )

    def researcher_forbidden(_msgs):
        raise AssertionError("researcher_node should not run on conversational_or_clarify turns")

    def responder_conv(msgs):
        captured_system_prompts.append(extract_message_text(msgs[0].content))
        return AIMessage(content="I can search local ERP/WMS/MES docs and live web sources.")

    llm = FakeResearchLLM(
        planner_fn=planner_conv,
        researcher_fn=researcher_forbidden,
        responder_fn=responder_conv,
    )
    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, _make_registry(), checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        events = list(run_research_turn(graph, "t-conv", "Hi, what can you help me with?"))
        assert [e.node for e in events] == ["planner", "responder"]
        state = graph.get_state({"configurable": {"thread_id": "t-conv"}}).values
        assert state["route"] == "conversational_or_clarify"
        assert "### Sources" not in extract_message_text(state["messages"][-1].content)
        assert "Turn mode: conversational_or_clarify" in captured_system_prompts[0]


def test_per_turn_error_scoping_prevents_turn1_errors_leaking_into_turn2_responder() -> None:
    """Turn 1 tool errors are disclosed on Turn 1 only; Turn 2 responder sees Tool Errors: None."""
    ddgs_calls = 0
    researcher_calls = 0
    responder_system_prompts: list[str] = []

    def flaky_first_turn_ddgs(_q: str, _k: int, _t: float) -> list[dict[str, str]]:
        nonlocal ddgs_calls
        ddgs_calls += 1
        raise ddgs_exc.RatelimitException("429 Turn 1 rate limit")

    def planner_fn(msgs):
        if "Summarize" in extract_message_text(msgs[-1].content):
            return ResearchPlan(route="answer_from_history", sub_questions=[])
        return ResearchPlan(route="research", sub_questions=["WMS KPIs", "Web trends"])

    def researcher_fn(_msgs):
        nonlocal researcher_calls
        researcher_calls += 1
        if researcher_calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c_web", "name": "web_search", "args": {"query": "warehouse AI"}},
                    {"id": "c_kb", "name": "search_knowledge_base", "args": {"query": "WMS order fill rate", "top_k": 1}},
                ],
            )
        return AIMessage(content="KB fallback gathered.")

    def responder_fn(msgs):
        responder_system_prompts.append(extract_message_text(msgs[0].content))
        if len(responder_system_prompts) == 1:
            return AIMessage(content="Web search was unavailable; WMS tracks order fill rate [S1].")
        return AIMessage(content="Summary: WMS tracks order fill rate [S1].")

    llm = FakeResearchLLM(planner_fn=planner_fn, researcher_fn=researcher_fn, responder_fn=responder_fn)
    registry = _make_registry(ddgs_fn=flaky_first_turn_ddgs)

    with create_checkpointer("memory") as cp:
        graph = build_research_graph(llm, registry, checkpointer=cp, llm_retry_policy=FAST_RETRY_POLICY)
        list(run_research_turn(graph, "t-err-scope", "Explain WMS KPIs and live warehouse AI."))
        list(run_research_turn(graph, "t-err-scope", "Summarize that in one line."))

        assert len(responder_system_prompts) == 2
        assert "[TRANSIENT] web_search:" in responder_system_prompts[0]
        assert "Tool Errors Recorded:\nNone" in responder_system_prompts[1]

        final_state = graph.get_state({"configurable": {"thread_id": "t-err-scope"}}).values
        # Full thread audit log remains preserved in SQLite/checkpointer state.
        assert len(final_state["error_log"]) == 1
        assert final_state["turn_error_start_idx"] == 1


def test_build_researcher_messages_strips_prior_tool_noise_and_preserves_active_turn() -> None:
    """build_researcher_messages caps prior user/AI turns, drops old tool dumps, and keeps active turn verbatim."""
    messages: list[BaseMessage] = []
    for idx in range(1, 7):
        messages.extend(
            [
                HumanMessage(content=f"Question {idx}"),
                AIMessage(
                    content="",
                    tool_calls=[{"id": f"call_{idx}", "name": "web_search", "args": {"query": f"q{idx}"}}],
                ),
                ToolMessage(content=f"Huge raw web payload {idx}", name="web_search", tool_call_id=f"call_{idx}"),
                AIMessage(content=f"Intermediate notes {idx}"),
                AIMessage(content=f"Final grounded answer {idx}"),
            ]
        )

    # Append active Turn 7 currently mid-tool-loop.
    active_human = HumanMessage(content="Active Question 7")
    active_call = AIMessage(
        content="",
        tool_calls=[{"id": "call_7", "name": "search_knowledge_base", "args": {"query": "OEE"}}],
    )
    active_tool = ToolMessage(content="Fresh KB excerpt 7", name="search_knowledge_base", tool_call_id="call_7")
    messages.extend([active_human, active_call, active_tool])

    window = build_researcher_messages(messages, max_prior_turns=2)

    # Expect: Turn 5 (H + final AI), Turn 6 (H + final AI), plus verbatim Turn 7 (3 msgs) = 7 messages.
    assert len(window) == 7
    assert [extract_message_text(m.content) for m in window[:4]] == [
        "Question 5",
        "Final grounded answer 5",
        "Question 6",
        "Final grounded answer 6",
    ]
    assert all(not getattr(m, "tool_calls", None) for m in window[:4])
    assert all(not isinstance(m, ToolMessage) for m in window[:4])
    assert window[4:] == [active_human, active_call, active_tool]
