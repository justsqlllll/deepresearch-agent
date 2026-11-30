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
from copy import deepcopy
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
        "search_rounds",
        "search_real",
        "search_failed",
        "search_cache_hits",
        "search_coalesced",
        "search_skipped",
        "results_after_rerank",
        "search_seconds",
        "summarize_seconds",
        "summarize_in_chars",
        "summarize_out_chars",
    )

    def __init__(self, task_id: int, title: str) -> None:
        self.id = task_id
        self.title = title
        self.search_rounds: list[dict[str, Any]] = []
        self.search_real = 0
        self.search_failed = 0
        self.search_cache_hits = 0
        self.search_coalesced = 0
        self.search_skipped = 0
        self.results_after_rerank = 0
        self.search_seconds = 0.0
        self.summarize_seconds = 0.0
        self.summarize_in_chars = 0
        self.summarize_out_chars = 0

    def as_dict(self) -> dict[str, Any]:
        rounds = deepcopy(self.search_rounds)
        wall = sum(row["search_wall_seconds"] for row in rounds)
        for row in rounds:
            row["search_wall_seconds"] = round(row["search_wall_seconds"], 3)
        return {
            "task_id": self.id,
            "title": self.title,
            "queries_expanded": [query for row in rounds for query in row["queries"]],
            "search_rounds": rounds,
            "search_real": self.search_real,
            "search_failed": self.search_failed,
            "search_cache_hits": self.search_cache_hits,
            "search_coalesced": self.search_coalesced,
            "search_skipped": self.search_skipped,
            "results_before_rerank": sum(row["candidates"] for row in rounds),
            "results_after_rerank": self.results_after_rerank,
            "search_seconds": round(self.search_seconds, 3),
            "search_wall_seconds": round(wall, 3),
            "summarize_seconds": round(self.summarize_seconds, 3),
            "summarize_in_chars": self.summarize_in_chars,
            "summarize_out_chars": self.summarize_out_chars,
        }


class ResearchTelemetry:
    """Collects timing/counter/token metrics for a single research run."""

    def __init__(self) -> None:
        """Initialize the counters for a research run."""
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
        """Register an independently scheduled research task."""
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
    def record_search_round(
        self,
        task_id: int,
        *,
        queries: list[str],
        candidates: int,
        kept: int,
        wall_seconds: float,
        search_seconds: float,
        cache_hits: int,
        failed_calls: int,
        coalesced: int = 0,
        skipped: int = 0,
    ) -> None:
        """Append a batch and its dispatch totals. Failures are a subset of live attempts."""
        timing = self._task(task_id)
        with self._lock:
            live_calls = len(queries) - cache_hits - coalesced - skipped
            timing.search_real += live_calls
            timing.search_failed += failed_calls
            timing.search_cache_hits += cache_hits
            timing.search_coalesced += coalesced
            timing.search_skipped += skipped
            timing.search_seconds += search_seconds
            timing.search_rounds.append(
                {
                    "round": len(timing.search_rounds) + 1,
                    "queries": list(queries),
                    "candidates": candidates,
                    "kept": kept,
                    "real_calls": live_calls,
                    "failed_calls": failed_calls,
                    "cache_hits": cache_hits,
                    "coalesced": coalesced,
                    "skipped": skipped,
                    "search_wall_seconds": wall_seconds,
                }
            )
            # Before cross-round selection, only single-batch retention is known.
            if len(timing.search_rounds) == 1:
                timing.results_after_rerank = kept

    def record_final_sources(self, task_id: int, count: int) -> None:
        """Record evidence retained after merging and selecting across all rounds."""
        timing = self._task(task_id)
        with self._lock:
            timing.results_after_rerank = count

    def record_summarize(
        self, task_id: int, *, in_chars: int, out_chars: int, seconds: float
    ) -> None:
        """Accumulate task summarization time and prompt/output characters."""
        timing = self._task(task_id)
        with self._lock:
            timing.summarize_seconds += seconds
            timing.summarize_in_chars += in_chars
            timing.summarize_out_chars += out_chars

    def record_planning(self, seconds: float) -> None:
        """Accumulate the planning stage duration."""
        with self._lock:
            self._planning_seconds += seconds

    def record_report(self, *, in_chars: int, out_chars: int, seconds: float) -> None:
        """Record report generation duration and its estimated text volume."""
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

            total_coalesced = sum(t.search_coalesced for t in self._tasks.values())
            search_calls = total_search_real + total_cache_hits + total_coalesced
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
                    "failed_calls": sum(t.search_failed for t in self._tasks.values()),
                    "cache_hits": total_cache_hits,
                    "coalesced": total_coalesced,
                    "skipped": sum(t.search_skipped for t in self._tasks.values()),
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
