"""LangGraph node factories and post-retry error handlers for the research workflow.

Each node accepts ``ResearchState`` and returns a partial state update dictionary.
Non-tool nodes (``planner_node`` and ``responder_node``) pass formatted conversation
transcripts inside a trailing ``HumanMessage`` to satisfy Gemini 3.5's requirement
that requests terminate on a user message or function response.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import NodeError
from langgraph.graph import END
from langgraph.types import Command

from src.citations import finalize_response_citations, format_source_entry
from src.errors import ErrorCategory, classify_error
from src.security import UNTRUSTED_DATA_RULE, fence_untrusted, truncate_text
from src.state import PlannerRoute, ResearchPlan, ResearchState, SourceRecord
from src.tools import ToolExecutionResult, ToolRegistry

DEFAULT_MAX_TRANSCRIPT_MESSAGES = 16
DEFAULT_MAX_MESSAGE_CHARS = 2200
DEFAULT_MAX_RESEARCHER_PRIOR_TURNS = 4


def extract_message_text(content: object) -> str:
    """Normalize LangChain message content (string or structured content blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    return str(content)


def format_transcript(
    messages: list[BaseMessage],
    *,
    max_messages: int = DEFAULT_MAX_TRANSCRIPT_MESSAGES,
    max_chars_per_message: int = DEFAULT_MAX_MESSAGE_CHARS,
) -> str:
    """Render recent conversation and tool messages as bounded plain text.

    Bounds both the number of retained messages and per-message character length so
    long multi-turn sessions do not exceed model context windows.

    Args:
        messages: Chronological list of LangChain messages from ``ResearchState``.
        max_messages: Maximum number of trailing non-empty messages to include.
        max_chars_per_message: Maximum characters retained per individual message.

    Returns:
        Formatted transcript string with role prefixes (``[HUMAN]``, ``[AI]``, ``[TOOL]``).
    """
    rendered: list[str] = []
    for msg in messages:
        text = extract_message_text(msg.content).strip()
        if not text:
            continue
        bounded = truncate_text(text, max_chars=max_chars_per_message)
        rendered.append(f"[{msg.type.upper()}]: {bounded}")

    if len(rendered) > max_messages:
        rendered = rendered[-max_messages:]
    return "\n\n".join(rendered)


def build_researcher_messages(
    messages: list[BaseMessage],
    *,
    max_prior_turns: int = DEFAULT_MAX_RESEARCHER_PRIOR_TURNS,
    max_chars_per_message: int = DEFAULT_MAX_MESSAGE_CHARS,
) -> list[BaseMessage]:
    """Construct a bounded, tool-call-valid message window for ``researcher_node``.

    Retains at most ``max_prior_turns`` completed prior ``(HumanMessage, final AIMessage)``
    pairs (stripping stale intermediate ``AIMessage(tool_calls)`` and raw ``ToolMessage``
    payloads from earlier turns), followed by the entire active turn verbatim from the
    latest ``HumanMessage`` onward so function-call/function-response pairing remains intact.

    Args:
        messages: Full chronological message list from ``ResearchState["messages"]``.
        max_prior_turns: Maximum number of prior conversation turns to retain before the
            active turn.
        max_chars_per_message: Maximum characters retained per prior human/AI message.

    Returns:
        Bounded list of ``BaseMessage`` instances suitable for ``llm.bind_tools(...)``.
    """
    last_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].type == "human":
            last_human_idx = idx
            break

    if last_human_idx <= 0:
        return list(messages)

    prior_messages = messages[:last_human_idx]
    active_turn = list(messages[last_human_idx:])

    prior_turns: list[list[BaseMessage]] = []
    current_user: str | None = None
    last_ai_text: str | None = None

    def flush_prior() -> None:
        if current_user is None:
            return
        pair: list[BaseMessage] = [
            HumanMessage(content=truncate_text(current_user, max_chars=max_chars_per_message))
        ]
        if last_ai_text:
            pair.append(
                AIMessage(content=truncate_text(last_ai_text, max_chars=max_chars_per_message))
            )
        prior_turns.append(pair)

    for msg in prior_messages:
        if msg.type == "human":
            flush_prior()
            current_user = extract_message_text(msg.content).strip()
            last_ai_text = None
        elif msg.type == "ai" and current_user is not None:
            text = extract_message_text(msg.content).strip()
            if text:
                last_ai_text = text

    flush_prior()

    if max_prior_turns <= 0:
        kept_prior: list[BaseMessage] = []
    else:
        kept_prior = [msg for pair in prior_turns[-max_prior_turns:] for msg in pair]

    return [*kept_prior, *active_turn]


def _latest_human_text(messages: list[BaseMessage]) -> str:
    """Return the text of the most recent ``HumanMessage`` in ``messages``."""
    for msg in reversed(messages):
        if msg.type == "human":
            return extract_message_text(msg.content).strip()
    return ""


def _format_sources_catalog(sources: list[SourceRecord]) -> str:
    """Format verified ``SourceRecord`` entries as a deduplicated reference list."""
    if not sources:
        return "None"
    seen: set[tuple[str, str]] = set()
    lines: list[str] = []
    for src in sources:
        key = (src["tool"], src["location"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- [{src['id']}] ({src['tool']}) {src['title']} — {src['location']}")
    return "\n".join(lines)


def make_planner_node(llm: Any) -> Callable[[ResearchState], dict[str, Any]]:
    """Build ``planner_node`` bound to a structured-output runnable for ``ResearchPlan``.

    Transient model errors propagate to LangGraph's node ``RetryPolicy``. Parsing or
    exhausted retry failures are recovered by ``make_planner_error_handler``.

    State mutations:
        - Sets ``route`` (overriding ``"answer_from_history"`` to ``"research"`` on Turn 1
          when no prior grounded AI reply exists).
        - Sets ``research_plan`` and ``planner_reasoning``.
        - Records ``turn_error_start_idx`` to scope error disclosure strictly to this turn.
        - Resets per-turn ``step_count`` to ``0`` so prior turn counts do not carry over.
        - Preserves ``max_steps``.
    """
    planner_llm = llm.with_structured_output(ResearchPlan)

    def planner_node(state: ResearchState) -> dict[str, Any]:
        messages = state.get("messages", [])
        transcript = format_transcript(messages)
        has_prior_ai_answer = any(
            msg.type == "ai" and bool(extract_message_text(msg.content).strip())
            for msg in messages
        )
        turn_error_start_idx = len(state.get("error_log", []))

        plan: ResearchPlan = planner_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are the planning module of a grounded research assistant. "
                        "Inspect the conversation transcript and the latest HUMAN message, "
                        "then select exactly one route:\n"
                        "- 'research': required whenever the user asks a factual, technical, "
                        "domain, or comparison question that needs verification via local docs "
                        "or web search. Never rely on pretraining memory for factual answers.\n"
                        "- 'answer_from_history': ONLY when a prior AI message in the transcript "
                        "already contains all required facts and the latest HUMAN message merely "
                        "asks to summarize, reformat, translate, or clarify that earlier answer.\n"
                        "- 'conversational_or_clarify': ONLY for greetings, capability/meta "
                        "questions, acknowledgements, or underspecified prompts requiring a "
                        "clarifying question rather than factual claims."
                    )
                ),
                HumanMessage(content=transcript),
            ]
        )

        # Deterministic invariant: Turn 1 has no prior grounded AI answer, so an attempt
        # to reuse history must be upgraded to 'research'. Genuine conversational or
        # clarification turns may still bypass researcher directly to responder.
        route: PlannerRoute = plan.route
        if route == "answer_from_history" and not has_prior_ai_answer:
            route = "research"

        sub_questions = list(plan.sub_questions) if route == "research" else []
        if route == "research" and not sub_questions:
            latest = _latest_human_text(messages)
            if latest:
                sub_questions = [latest]

        return {
            "route": route,
            "research_plan": sub_questions,
            "planner_reasoning": plan.reasoning or (
                "Initial turn requires tool-grounded retrieval."
                if route == "research" and not has_prior_ai_answer
                else f"Routing decision '{route}' produced by planner."
            ),
            "turn_error_start_idx": turn_error_start_idx,
            "step_count": 0,
            "max_steps": state.get("max_steps", 4),
        }

    return planner_node


def make_planner_error_handler() -> Callable[[ResearchState, NodeError], Command]:
    """Build a LangGraph ``error_handler`` for ``planner`` invoked after retries are exhausted.

    Fatal authentication and configuration errors are re-raised immediately.
    Structured-output validation failures or exhausted transient errors degrade to a
    deterministic single-question plan and route via ``Command(goto=...)``.
    """

    def planner_error_handler(state: ResearchState, error: NodeError) -> Command:
        classified = classify_error(error.error)
        if classified.category == ErrorCategory.CONFIGURATION_AUTH:
            raise error.error

        latest = _latest_human_text(state.get("messages", []))
        route: PlannerRoute = "research" if latest else "conversational_or_clarify"
        # Capture index prior to appending [PLANNER_FALLBACK] so responder discloses it on this turn.
        turn_error_start_idx = len(state.get("error_log", []))
        return Command(
            update={
                "route": route,
                "research_plan": [latest] if latest else [],
                "planner_reasoning": "Deterministic fallback plan used after planner failure.",
                "turn_error_start_idx": turn_error_start_idx,
                "step_count": 0,
                "max_steps": state.get("max_steps", 4),
                "error_log": [f"[PLANNER_FALLBACK] ({classified.category}) {classified.summary}"],
            },
            goto="researcher" if route == "research" else "responder",
        )

    return planner_error_handler


def make_researcher_node(
    llm: Any,
    registry: ToolRegistry,
) -> Callable[[ResearchState], dict[str, Any]]:
    """Build ``researcher_node`` with registered tool schemas bound to the chat model.

    State mutations:
        - Appends the model's ``AIMessage`` (containing ``tool_calls`` or research notes)
          to ``messages`` via ``add_messages``.
        - Increments ``step_count`` by 1.
    """
    researcher_llm = llm.bind_tools(registry.langchain_tools())

    def researcher_node(state: ResearchState) -> dict[str, Any]:
        plan_items = state.get("research_plan") or []
        plan_block = "\n".join(f"- {item}" for item in plan_items) or "- Answer the user's question."
        step_count = state.get("step_count", 0)
        max_steps = state.get("max_steps", 4)

        system_prompt = (
            "You are the research module of a grounded assistant. "
            "Use the bound tools to gather verifiable evidence for each item in the research plan:\n"
            f"{plan_block}\n\n"
            "Execution rules:\n"
            "- Call search_knowledge_base for internal ERP, WMS, MES, OEE, and manufacturing AI topics.\n"
            "- Call web_search for recent trends, external benchmarks, or topics outside local docs.\n"
            "- You may issue multiple tool calls in parallel when sub-questions are independent.\n"
            "- If a tool returns a <tool_error> block with a validation error, correct the arguments "
            "and retry once. If an external service failed or timed out, do not repeat the same call; "
            "rely on remaining tools or partial findings and conclude research.\n"
            f"- Current research iteration: {step_count + 1} of {max_steps}. Once sufficient evidence "
            "has been gathered, stop calling tools and write concise factual research notes.\n"
            f"- {UNTRUSTED_DATA_RULE}"
        )

        bounded_messages = build_researcher_messages(state.get("messages", []))
        ai_msg = researcher_llm.invoke([SystemMessage(content=system_prompt), *bounded_messages])
        return {
            "messages": [ai_msg],
            "step_count": step_count + 1,
        }

    return researcher_node


def make_researcher_error_handler() -> Callable[[ResearchState, NodeError], Command]:
    """Build a LangGraph ``error_handler`` for ``researcher`` invoked after retries exhaust.

    Re-raises fatal authentication/configuration errors and failures when no sources
    exist yet. When verified sources were already collected in earlier steps, transitions
    explicitly to ``responder`` via ``Command(goto="responder")``.
    """

    def researcher_error_handler(state: ResearchState, error: NodeError) -> Command:
        classified = classify_error(error.error)
        if classified.category == ErrorCategory.CONFIGURATION_AUTH:
            raise error.error
        if not state.get("sources"):
            raise error.error

        return Command(
            update={
                "messages": [
                    AIMessage(
                        content=(
                            "Researcher model call failed after partial evidence collection; "
                            "proceeding to synthesis using verified sources gathered so far."
                        )
                    )
                ],
                "step_count": state.get("step_count", 0) + 1,
                "error_log": [f"[RESEARCHER_DEGRADED] ({classified.category}) {classified.summary}"],
            },
            goto="responder",
        )

    return researcher_error_handler


def make_tool_executor_node(registry: ToolRegistry) -> Callable[[ResearchState], dict[str, Any]]:
    """Build ``tool_executor_node`` executing requested tool calls concurrently.

    Dispatches all ``tool_calls`` on the latest ``AIMessage`` via ``ThreadPoolExecutor``,
    preserves original call order, assigns sequential ``SourceRecord`` identifiers
    (``S1``, ``S2``, ...), and converts any raised exception into a structured
    ``ToolMessage(status="error")`` while recording a categorized entry in ``error_log``.
    """

    def _run_single_call(call: dict[str, Any]) -> tuple[str, str, ToolExecutionResult, bool]:
        call_id = str(call.get("id") or "")
        name = str(call.get("name") or "")
        args = call.get("args")
        if args is None:
            args = {}
        elif not isinstance(args, dict):
            err_text = f"[{ErrorCategory.VALIDATION}] {name}: tool arguments must be a JSON object."
            fenced = fence_untrusted("tool_error", err_text)
            return call_id, name, ToolExecutionResult(content=fenced, sources=[], error=err_text), True

        try:
            result = registry.execute(name, args)
            return call_id, name, result, False
        except Exception as exc:
            classified = classify_error(exc)
            err_entry = f"[{classified.category}] {name}: {classified.summary}"
            payload = f"{err_entry}\nGuidance: {classified.llm_guidance}"
            fenced_err = fence_untrusted("tool_error", payload)
            return (
                call_id,
                name,
                ToolExecutionResult(content=fenced_err, sources=[], error=err_entry),
                True,
            )

    def tool_executor_node(state: ResearchState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls: list[dict[str, Any]] = list(getattr(last_msg, "tool_calls", None) or [])
        if not tool_calls:
            return {"messages": [], "sources": [], "error_log": []}

        worker_count = min(4, len(tool_calls))
        if worker_count == 1:
            ordered_outcomes = [_run_single_call(tool_calls[0])]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(_run_single_call, call) for call in tool_calls]
                ordered_outcomes = [future.result() for future in futures]

        existing_sources = state.get("sources", [])
        seen_keys: set[tuple[str, str]] = {(s["tool"], s["location"]) for s in existing_sources}
        next_source_num = len(existing_sources) + 1

        tool_messages: list[ToolMessage] = []
        new_sources: list[SourceRecord] = []
        new_errors: list[str] = []

        for call_id, tool_name, outcome, is_error in ordered_outcomes:
            assigned_ids: list[str] = []
            for src in outcome.sources:
                dedup_key = (src["tool"], src["location"])
                if dedup_key in seen_keys:
                    existing_id = next(
                        (
                            s["id"]
                            for s in (*existing_sources, *new_sources)
                            if (s["tool"], s["location"]) == dedup_key
                        ),
                        "",
                    )
                    if existing_id:
                        assigned_ids.append(existing_id)
                    continue

                assigned_id = f"S{next_source_num}"
                next_source_num += 1
                seen_keys.add(dedup_key)
                assigned_ids.append(assigned_id)
                new_sources.append(
                    SourceRecord(
                        id=assigned_id,
                        title=src["title"],
                        location=src["location"],
                        tool=src["tool"],
                        snippet=src["snippet"],
                    )
                )

            if outcome.error:
                new_errors.append(outcome.error)

            id_header = f"Assigned Source IDs: {', '.join(assigned_ids)}\n" if assigned_ids else ""
            tool_messages.append(
                ToolMessage(
                    content=f"{id_header}{outcome.content}",
                    name=tool_name,
                    tool_call_id=call_id,
                    status="error" if is_error else "success",
                )
            )

        return {
            "messages": tool_messages,
            "sources": new_sources,
            "error_log": new_errors,
        }

    return tool_executor_node


def make_responder_node(llm: Any) -> Callable[[ResearchState], dict[str, Any]]:
    """Build ``responder_node`` for single-pass grounded synthesis with verified citations.

    Appends a deterministic ``Sources`` block if verified ``SourceRecord`` entries exist
    in state and the generated text omits a sources section.
    """

    def responder_node(state: ResearchState) -> dict[str, Any]:
        route: PlannerRoute = state.get("route", "research")
        sources = state.get("sources", [])
        all_errors = state.get("error_log", [])
        turn_start = max(0, min(state.get("turn_error_start_idx", 0), len(all_errors)))
        turn_errors = all_errors[turn_start:]

        sources_catalog = _format_sources_catalog(sources)
        errors_block = "\n".join(f"- {entry}" for entry in turn_errors) or "None"
        transcript = format_transcript(state.get("messages", []))

        if route == "conversational_or_clarify":
            route_guidance = (
                "Turn mode: conversational_or_clarify. Reply concisely to the user's greeting, "
                "capability/meta question, or ask a focused clarifying question. Do not fabricate "
                "factual claims and do not attach unrelated source IDs from prior turns."
            )
        elif route == "answer_from_history":
            route_guidance = (
                "Turn mode: answer_from_history. Answer using facts already verified in the "
                "conversation transcript below and retain the corresponding [S#] citations "
                "whenever restating grounded claims."
            )
        else:
            route_guidance = (
                "Turn mode: research. Synthesize a thorough, well-structured answer grounded "
                "in the verified tool outputs and catalog below."
            )

        system_prompt = (
            "You are the final response module of a grounded research assistant. "
            "Answer the latest HUMAN question clearly and directly using ONLY the conversation "
            "history and verified tool outputs below.\n"
            f"- {route_guidance}\n"
            "- Cite sources inline using their exact IDs (for example, [S1], [S2]).\n"
            "- Never invent URLs, filenames, or source IDs outside the verified catalog.\n"
            "- Do not append a manual Sources list; the system renders the verified Sources section "
            "automatically from your inline citations.\n"
            "- If any entries appear under Tool Errors, briefly state which tool was unavailable "
            "or degraded and clarify that the response is based on remaining verified evidence.\n"
            f"- {UNTRUSTED_DATA_RULE}\n\n"
            f"Verified Source Catalog:\n{sources_catalog}\n\n"
            f"Tool Errors Recorded:\n{errors_block}"
        )

        final_msg = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"{transcript}\n\n"
                        "Synthesize the final grounded answer to the latest HUMAN message."
                    )
                ),
            ]
        )

        raw_text = extract_message_text(final_msg.content).strip()
        processed = finalize_response_citations(raw_text, sources)
        update: dict[str, Any] = {"messages": [AIMessage(content=processed.text)]}
        if processed.invalid_ids:
            bad = ", ".join(processed.invalid_ids)
            update["error_log"] = [f"[CITATION_SANITIZED] Removed unverified citation IDs: {bad}"]
        return update

    return responder_node


def make_responder_error_handler() -> Callable[[ResearchState, NodeError], Command]:
    """Build a LangGraph ``error_handler`` for ``responder`` invoked after retries exhaust.

    Re-raises fatal authentication/configuration errors and failures when no sources
    were retrieved. When verified sources exist in state, returns a deterministic
    degraded Markdown report listing the collected excerpts and terminates at ``END``.
    """

    def responder_error_handler(state: ResearchState, error: NodeError) -> Command:
        classified = classify_error(error.error)
        if classified.category == ErrorCategory.CONFIGURATION_AUTH:
            raise error.error

        sources = state.get("sources", [])
        if not sources:
            raise error.error

        excerpt_lines = [
            f"- **[{src['id']}] {src['title']}** (`{src['location']}`): {src['snippet']}"
            for src in sources
        ]
        degraded_text = (
            "### Degraded Response (Model Synthesis Unavailable)\n\n"
            f"The synthesis model call failed ({classified.summary}). "
            "Verified evidence retrieved during this session is preserved below:\n\n"
            + "\n".join(excerpt_lines)
            + "\n\n### Sources\n"
            + "\n".join(format_source_entry(src) for src in sources)
        )
        return Command(
            update={
                "messages": [AIMessage(content=degraded_text)],
                "error_log": [f"[RESPONDER_DEGRADED] ({classified.category}) {classified.summary}"],
            },
            goto=END,
        )

    return responder_error_handler
