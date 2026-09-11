"""Research telemetry: wall-clock timing, search/cache counters and token estimates.

Lightweight, thread-safe instrumentation used by the eval harness (P1) to quantify
before/after differences of the optimisations (P2 parallelism, P3 retrieval).

Token estimates are derived from ``len(chars) / 4`` (characters per token) and are
explicitly labelled *estimated* — they are consistent across runs so relative
comparisons are valid even if the absolute figure is approximate.
"""

from __future__ import annotations

import logging
import time
from threading import Lock
from typing import Any, Optional

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Rough token count for a text string (chars / 4)."""
    return max(1, int(len(text or "") / CHARS_PER_TOKEN))


class _TaskTiming:
    """Per-task accumulator."""

    __slots__ = (
        "id",
        "title",
        "queries_expanded",
        "search_real",
        "search_cache_hits",
        "results_before_rerank",
        "results_after_rerank",
        "search_seconds",
        "search_wall_seconds",
        "summarize_seconds",
        "summarize_in_chars",
        "summarize_out_chars",
    )

    def __init__(self, task_id: int, title: str) -> None:
        self.id = task_id
        self.title = title
        self.queries_expanded: list[str] = []
        self.search_real = 0
        self.search_cache_hits = 0
        self.results_before_rerank = 0
        self.results_after_rerank = 0
        self.search_seconds = 0.0
        self.search_wall_seconds = 0.0
        self.summarize_seconds = 0.0
        self.summarize_in_chars = 0
        self.summarize_out_chars = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.id,
            "title": self.title,
            "queries_expanded": self.queries_expanded,
            "search_real": self.search_real,
            "search_cache_hits": self.search_cache_hits,
            "results_before_rerank": self.results_before_rerank,
            "results_after_rerank": self.results_after_rerank,
            "search_seconds": round(self.search_seconds, 3),
            "search_wall_seconds": round(self.search_wall_seconds, 3),
            "summarize_seconds": round(self.summarize_seconds, 3),
            "summarize_in_chars": self.summarize_in_chars,
            "summarize_out_chars": self.summarize_out_chars,
        }


class ResearchTelemetry:
    """Collects timing/counter/token metrics for a single research run."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._tasks: dict[int, _TaskTiming] = {}
        self._topic: Optional[str] = None
        self._run_started: Optional[float] = None
        self._planning_seconds = 0.0
        self._report_seconds = 0.0
        self._report_in_chars = 0
        self._report_out_chars = 0
        self._finalized_total = 0.0

    def begin(self, topic: str) -> None:
        """Start a fresh run for the given topic."""
        with self._lock:
            self._topic = topic
            self._run_started = time.monotonic()
            self._tasks.clear()
            self._planning_seconds = 0.0
            self._report_seconds = 0.0
            self._report_in_chars = 0
            self._report_out_chars = 0
            self._finalized_total = 0.0

    def task_started(self, task_id: int, title: str) -> None:
        with self._lock:
            self._tasks.setdefault(task_id, _TaskTiming(task_id, title))

    def _task(self, task_id: int) -> _TaskTiming:
        with self._lock:
            timing = self._tasks.get(task_id)
            if timing is None:
                timing = _TaskTiming(task_id, "")
                self._tasks[task_id] = timing
            return timing

    # ------------------------------------------------------------------
    # Recording helpers
    # ------------------------------------------------------------------
    def record_expansion(self, task_id: int, queries: list[str]) -> None:
        """Note the expanded query list produced for a task."""
        timing = self._task(task_id)
        with self._lock:
            timing.queries_expanded = list(queries)

    def record_search(self, task_id: int, *, from_cache: bool, n_results: int, seconds: float) -> None:
        """Record one search dispatch (real API call or cache hit)."""
        timing = self._task(task_id)
        with self._lock:
            timing.search_seconds += seconds
            if from_cache:
                timing.search_cache_hits += 1
            else:
                timing.search_real += 1
                timing.results_before_rerank += n_results

    def record_search_wall(self, task_id: int, seconds: float) -> None:
        """Record the wall-clock of a task's whole search fan-out.

        Unlike ``search_seconds`` (the *sum* of per-query latencies, which does
        not shrink when queries run concurrently) this is the critical path, so
        it is the number that actually moves when sub-query parallelism is on.
        """
        timing = self._task(task_id)
        with self._lock:
            timing.search_wall_seconds = seconds

    def record_rerank(self, task_id: int, *, before: int, after: int) -> None:
        timing = self._task(task_id)
        with self._lock:
            timing.results_before_rerank = before
            timing.results_after_rerank = after

    def record_summarize(
        self, task_id: int, *, in_chars: int, out_chars: int, seconds: float
    ) -> None:
        timing = self._task(task_id)
        with self._lock:
            timing.summarize_seconds += seconds
            timing.summarize_in_chars += in_chars
            timing.summarize_out_chars += out_chars

    def record_planning(self, seconds: float) -> None:
        with self._lock:
            self._planning_seconds += seconds

    def record_report(self, *, in_chars: int, out_chars: int, seconds: float) -> None:
        with self._lock:
            self._report_seconds += seconds
            self._report_in_chars += in_chars
            self._report_out_chars += out_chars

    def finish(self) -> float:
        """Mark the run finished and return total wall-clock seconds."""
        if self._run_started is None:
            self._finalized_total = 0.0
            return 0.0
        self._finalized_total = max(0.0, time.monotonic() - self._run_started)
        return self._finalized_total

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        """Aggregate everything into a serialisable dict for the eval harness."""
        with self._lock:
            tasks = [t.as_dict() for t in sorted(self._tasks.values(), key=lambda t: t.id)]
            total_search_real = sum(t.search_real for t in self._tasks.values())
            total_cache_hits = sum(t.search_cache_hits for t in self._tasks.values())
            total_search_seconds = sum(t.search_seconds for t in self._tasks.values())
            total_summarize_in = sum(t.summarize_in_chars for t in self._tasks.values())
            total_summarize_out = sum(t.summarize_out_chars for t in self._tasks.values())
            total_summarize_seconds = sum(t.summarize_seconds for t in self._tasks.values())

            search_calls = total_search_real + total_cache_hits
            cache_hit_rate = (
                round(total_cache_hits / search_calls, 4) if search_calls else 0.0
            )
            llm_in_est = int(
                (total_summarize_in + self._report_in_chars) / CHARS_PER_TOKEN
            )
            llm_out_est = int(
                (total_summarize_out + self._report_out_chars) / CHARS_PER_TOKEN
            )

            return {
                "topic": self._topic,
                "planning_seconds": round(self._planning_seconds, 3),
                "report_seconds": round(self._report_seconds, 3),
                "task_execution_seconds": round(
                    self._finalized_total - self._planning_seconds - self._report_seconds, 3
                ),
                "total_seconds": round(self._finalized_total, 3),
                "search": {
                    "real_calls": total_search_real,
                    "cache_hits": total_cache_hits,
                    "cache_hit_rate": cache_hit_rate,
                    "search_seconds": round(total_search_seconds, 3),
                },
                "llm_estimated": {
                    "input_tokens": llm_in_est,
                    "output_tokens": llm_out_est,
                    "summarize_seconds": round(total_summarize_seconds, 3),
                },
                "tasks": tasks,
            }