"""State models used by the deep research workflow."""

import operator
from dataclasses import dataclass, field
from typing import List, Optional

from typing_extensions import Annotated, TypedDict


class SourceEvidence(TypedDict):
    """A run-local citation identifier and the exact excerpt supplied to the summarizer."""

    id: str
    title: str
    url: str
    excerpt: str


class ResearchRound(TypedDict):
    """Record the retrieval workload and evidence decision for one task round."""

    round: int
    query: str
    queries: list[str]
    gap: str | None
    proposed_gap: str | None
    proposed_query: str | None
    new_sources: int
    retained_sources: int
    backend: str
    decision: str


@dataclass(kw_only=True)
class TodoItem:
    """Track the progress and evidence of one research task."""

    id: int
    title: str
    intent: str
    query: str
    status: str = field(default="pending")
    planned_queries: list[str] = field(default_factory=list)
    summary: Optional[str] = field(default=None)
    sources_summary: Optional[str] = field(default=None)
    sources: list[SourceEvidence] = field(default_factory=list)
    research_rounds: list[ResearchRound] = field(default_factory=list)
    stop_reason: Optional[str] = None
    notices: list[str] = field(default_factory=list)
    note_id: Optional[str] = field(default=None)
    note_path: Optional[str] = field(default=None)
    stream_token: Optional[str] = field(default=None)


@dataclass(kw_only=True)
class SummaryState:
    """Collect the state of one research run."""

    research_topic: str = field(default=None)  # Report topic
    search_query: str = field(default=None)  # Deprecated placeholder
    web_research_results: Annotated[list, operator.add] = field(default_factory=list)
    sources_gathered: Annotated[list, operator.add] = field(default_factory=list)
    research_loop_count: int = field(default=0)  # Research loop count
    running_summary: str = field(default=None)  # Legacy summary field
    todo_items: Annotated[list, operator.add] = field(default_factory=list)
    structured_report: Optional[str] = field(default=None)
    report_note_id: Optional[str] = field(default=None)
    report_note_path: Optional[str] = field(default=None)
    planning_fallback: bool = False
    report_fallback: Optional[str] = None
    preset_queries: dict[int, list[str]] = field(default_factory=dict)


@dataclass(kw_only=True)
class SummaryStateInput:
    """Accept a research topic."""

    research_topic: str = field(default=None)  # Report topic


@dataclass(kw_only=True)
class SummaryStateOutput:
    """Return the final report, per-task evidence and execution diagnostics."""

    running_summary: str = field(default=None)  # Backward-compatible文本
    report_markdown: Optional[str] = field(default=None)
    todo_items: List[TodoItem] = field(default_factory=list)
    telemetry: Optional[dict] = field(default=None)
    planning_fallback: bool = False
    report_fallback: Optional[str] = None
