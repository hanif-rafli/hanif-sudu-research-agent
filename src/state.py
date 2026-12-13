"""Typed state and structured-output schemas for the LangGraph research workflow.

Defines the persistent and per-turn fields stored in ``ResearchState`` along with
the Pydantic models used for structured LLM routing decisions.
"""

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

PlannerRoute = Literal["research", "answer_from_history", "conversational_or_clarify"]


class SourceRecord(TypedDict):
    """Normalized citation record persisted in graph state.

    Attributes:
        id: Sequential citation identifier assigned by ``tool_executor_node`` (e.g. ``S1``).
        title: Section title or webpage title describing the source.
        location: Canonical URL or relative knowledge-base section path.
        tool: Name of the tool that produced this record.
        snippet: Bounded text excerpt supporting attribution in the final synthesis.
    """

    id: str
    title: str
    location: str
    tool: str
    snippet: str


class ResearchPlan(BaseModel):
    """Structured decision schema produced by ``planner_node``.

    Attributes:
        route: Three-way routing classification determining whether the turn requires
            tool-backed research, can reuse previously verified thread facts, or is a
            conversational/clarification turn.
        sub_questions: Decomposed atomic queries to investigate when ``route`` is
            ``"research"``.
        reasoning: Brief factual justification for the routing decision.
    """

    route: PlannerRoute = Field(
        description=(
            "'research' whenever factual verification, domain explanations, external trends, "
            "or local knowledge-base lookup is required; "
            "'answer_from_history' ONLY when a prior AI message in the transcript already "
            "contains all required facts and the latest user turn solely reformats, summarizes, "
            "translates, or clarifies that earlier output; "
            "'conversational_or_clarify' ONLY for greetings, meta capability questions, "
            "acknowledgements, or underspecified prompts that need a clarifying question "
            "rather than factual claims."
        )
    )
    sub_questions: list[str] = Field(
        default_factory=list,
        description="One to four focused sub-questions to investigate when route is 'research'.",
    )
    reasoning: str = Field(
        default="",
        description="Concise technical justification for the selected route.",
    )


class ResearchState(TypedDict):
    """Shared state dictionary passed across all LangGraph nodes and persisted per thread.

    Reducer semantics:
        - ``messages`` uses ``add_messages`` to append conversation and tool turns.
        - ``sources`` uses ``operator.add`` to accumulate verified citations across turns.
        - ``error_log`` uses ``operator.add`` to preserve a thread-lifetime audit list of
          categorized errors; ``turn_error_start_idx`` marks where the active turn begins
          so ``responder_node`` discloses strictly current-turn errors.
        - All remaining keys use overwrite semantics and are reset per turn by ``planner_node``.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    sources: Annotated[list[SourceRecord], operator.add]
    error_log: Annotated[list[str], operator.add]

    research_plan: list[str]
    planner_reasoning: str
    route: PlannerRoute
    turn_error_start_idx: int
    step_count: int
    max_steps: int
