"""Typed state and structured-output schemas for the LangGraph research workflow.

Defines the persistent and per-turn fields stored in ``ResearchState`` along with
the Pydantic models used for structured LLM routing decisions.
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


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
        needs_research: Indicates whether external or local tool lookups are required
            for the current user turn.
        sub_questions: Decomposed atomic queries to investigate when ``needs_research``
            is ``True``.
        reasoning: Brief factual justification for the routing decision.
    """

    needs_research: bool = Field(
        description=(
            "True whenever new factual verification or tool retrieval is required. "
            "False only when a prior AI message already contains all required facts and "
            "the latest user turn solely reformats, summarizes, or clarifies earlier output."
        )
    )
    sub_questions: list[str] = Field(
        default_factory=list,
        description="One to four focused sub-questions to investigate when needs_research is True.",
    )
    reasoning: str = Field(
        default="",
        description="Concise technical justification for the needs_research decision.",
    )


class ResearchState(TypedDict):
    """Shared state dictionary passed across all LangGraph nodes and persisted per thread.

    Reducer semantics:
        - ``messages`` uses ``add_messages`` to append conversation and tool turns.
        - ``sources`` uses ``operator.add`` to accumulate verified citations across turns.
        - ``error_log`` uses ``operator.add`` to preserve a chronological list of categorized errors.
        - All remaining keys use overwrite semantics and are reset per turn by ``planner_node``.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    sources: Annotated[list[SourceRecord], operator.add]
    error_log: Annotated[list[str], operator.add]

    research_plan: list[str]
    planner_reasoning: str
    needs_research: bool
    step_count: int
    max_steps: int
