"""LangGraph StateGraph compilation, retry policies, conditional routers, and turn runner.

Wires the four nodes (``planner``, ``researcher``, ``tools``, ``responder``) with
native LangGraph ``RetryPolicy`` (retrying strictly transient LLM faults) and
post-retry ``error_handler`` callbacks, plus ``GraphRecursionError`` boundary handling.
"""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

from src.errors import ErrorCategory, is_transient_llm_error
from src.nodes import (
    make_planner_error_handler,
    make_planner_node,
    make_researcher_error_handler,
    make_researcher_node,
    make_responder_error_handler,
    make_responder_node,
    make_tool_executor_node,
)
from src.state import ResearchState
from src.tools import ToolRegistry

DEFAULT_RECURSION_LIMIT = 25


def default_llm_retry_policy() -> RetryPolicy:
    """Return the default LangGraph ``RetryPolicy`` for LLM nodes."""
    return RetryPolicy(
        initial_interval=0.5,
        backoff_factor=2.0,
        max_interval=8.0,
        max_attempts=3,
        jitter=True,
        retry_on=is_transient_llm_error,
    )


@dataclass(frozen=True)
class TraceEvent:
    """Per-node execution telemetry emitted during ``run_research_turn``."""

    node: str
    elapsed_ms: float
    update: dict[str, Any]


def route_after_planner(state: ResearchState) -> Literal["researcher", "responder"]:
    """Route to ``researcher`` when new retrieval is required, else shortcut to ``responder``."""
    return "researcher" if state.get("needs_research", True) else "responder"


def route_after_researcher(state: ResearchState) -> Literal["tools", "responder"]:
    """Route to ``tools`` when tool calls were emitted and ``step_count < max_steps``."""
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 4)
    if step_count >= max_steps:
        return "responder"

    messages = state.get("messages", [])
    if not messages:
        return "responder"

    last_msg = messages[-1]
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return "responder"


def build_research_graph(
    llm: Any,
    registry: ToolRegistry,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    llm_retry_policy: RetryPolicy | None = None,
) -> CompiledStateGraph:
    """Assemble and compile the 4-node research ``StateGraph``.

    Topology:
        - ``START -> planner``
        - ``planner -> researcher | responder`` (conditional)
        - ``researcher -> tools | responder`` (conditional, bounded by ``max_steps``)
        - ``tools -> researcher`` (fixed)
        - ``responder -> END`` (fixed)

    Fault tolerance:
        - LLM nodes (``planner``, ``researcher``, ``responder``) attach ``llm_retry_policy``
          (retrying strictly transient LLM errors) and post-retry ``error_handler`` callbacks.
        - ``tools`` catches and classifies tool errors per call inside ``tool_executor_node``
          so partial concurrent tool outputs are preserved.

    Args:
        llm: Chat model supporting ``with_structured_output``, ``bind_tools``, and ``invoke``.
        registry: ``ToolRegistry`` supplying schemas and runners for active tools.
        checkpointer: Optional LangGraph checkpointer for thread-scoped state persistence.
        llm_retry_policy: Optional ``RetryPolicy`` override (e.g., zero-delay policy in tests).

    Returns:
        A compiled ``CompiledStateGraph`` ready for ``.invoke()`` or ``.stream()``.
    """
    policy = llm_retry_policy if llm_retry_policy is not None else default_llm_retry_policy()

    builder = StateGraph(ResearchState)
    builder.add_node(
        "planner",
        make_planner_node(llm),
        retry_policy=policy,
        error_handler=make_planner_error_handler(),
    )
    builder.add_node(
        "researcher",
        make_researcher_node(llm, registry),
        retry_policy=policy,
        error_handler=make_researcher_error_handler(),
    )
    builder.add_node("tools", make_tool_executor_node(registry))
    builder.add_node(
        "responder",
        make_responder_node(llm),
        retry_policy=policy,
        error_handler=make_responder_error_handler(),
    )

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {"researcher": "researcher", "responder": "responder"},
    )
    builder.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {"tools": "tools", "responder": "responder"},
    )
    builder.add_edge("tools", "researcher")
    builder.add_edge("responder", END)

    return builder.compile(checkpointer=checkpointer)


def export_mermaid(graph: CompiledStateGraph) -> str:
    """Return the compiled graph's Mermaid flowchart definition."""
    return graph.get_graph().draw_mermaid()


def run_research_turn(
    graph: CompiledStateGraph,
    thread_id: str,
    user_message: str,
    *,
    max_steps: int = 4,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> Iterator[TraceEvent]:
    """Stream one user turn through ``graph`` and yield per-node ``TraceEvent`` objects.

    Catches ``GraphRecursionError`` if the graph exceeds ``recursion_limit`` supersteps
    and yields a terminal ``TraceEvent(node="recursion_guard", ...)`` instead of raising
    an unhandled Pregel error.

    Args:
        graph: Compiled LangGraph workflow.
        thread_id: Persistence thread identifier passed via ``config["configurable"]``.
        user_message: Raw user query for the current turn.
        max_steps: Upper bound on researcher iterations for this turn.
        recursion_limit: LangGraph global superstep safety limit.

    Yields:
        ``TraceEvent`` records containing node name, elapsed wall time in milliseconds,
        and the partial state update returned by that node.
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": max(2, recursion_limit),
    }
    payload = {
        "messages": [HumanMessage(content=user_message)],
        "max_steps": max(1, max_steps),
    }

    last_ts = time.perf_counter()
    try:
        for event in graph.stream(payload, config=config, stream_mode="updates"):
            now = time.perf_counter()
            elapsed_ms = (now - last_ts) * 1000.0
            last_ts = now
            for node_name, update in event.items():
                yield TraceEvent(
                    node=str(node_name),
                    elapsed_ms=elapsed_ms,
                    update=dict(update) if isinstance(update, dict) else {},
                )
    except GraphRecursionError as exc:
        elapsed_ms = (time.perf_counter() - last_ts) * 1000.0
        yield TraceEvent(
            node="recursion_guard",
            elapsed_ms=elapsed_ms,
            update={
                "error_log": [
                    f"[{ErrorCategory.RECURSION_LIMIT}] Execution halted at recursion_limit={recursion_limit}: {exc}"
                ]
            },
        )
