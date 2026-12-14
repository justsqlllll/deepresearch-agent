"""Query expansion, bounded retrieval, cached replay and deterministic reranking."""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass, field, replace
from threading import BoundedSemaphore, Event, Lock
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from config import Configuration
from metrics import ResearchTelemetry
from services.cache import SearchCache, normalize_query
from services.evidence import evidence_excerpt
from services.expander import QueryExpander
from services.rerank import rerank_results
from services.search import dispatch_search
from utils import get_config_value

if TYPE_CHECKING:
    from runtime.llm import ResearchLLM

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """Orchestrates expansion, cached/live search and reranking for one task."""

    def __init__(
        self,
        config: Configuration,
        llm: ResearchLLM,
    ) -> None:
        """Share the outbound concurrency budget across every task in this run."""
        self._config = config
        self._search_slots = BoundedSemaphore(max(1, int(config.max_parallel_tasks)))
        self._pending: dict[tuple[str, str, int], Future[_SubQueryOutcome]] = {}
        self._pending_lock = Lock()
        self._expander = (
            QueryExpander(llm, config) if config.query_expansion else None
        )
        self._cache = (
            SearchCache(path=config.cache_path, ttl_hours=config.cache_ttl_hours)
            if config.semantic_cache
            else None
        )

    @property
    def cache(self) -> Optional[SearchCache]:
        """Return the configured cache, if enabled."""
        return self._cache

    def run(
        self,
        query: str,
        intent: str,
        task_id: int,
        loop_count: int,
        telemetry: Optional[ResearchTelemetry] = None,
        preset_queries: Optional[List[str]] = None,
        cancelled: Optional[Event] = None,
        *,
        defer_top_k: bool = False,
    ) -> Tuple[dict[str, Any] | None, List[str], Optional[str], str]:
        """Return ``(payload, notices, answer_text, backend_label)`` — same shape as ``dispatch_search``.

        ``preset_queries`` replays a fixed expansion (eval cache-warm run) and
        skips the expander, so cold-vs-warm cache comparisons share the identical
        retrieval workload.

        With ``defer_top_k``, forward all citable URL winners in retrieval order
        to the multi-round selector. Round telemetry counts the forwarded rows;
        final source counts are recorded after global ranking.
        """
        if preset_queries:
            queries = list(preset_queries)
        elif self._expander is not None and not (cancelled and cancelled.is_set()):
            queries, _ = self._expander.expand(query, intent)
        else:
            queries = [query]

        backend_label = get_config_value(self._config.search_api)
        # Pre-v2 entries did not identify the retrieval mode and could contain
        # synthesized Perplexity text attributed to the first citation.
        bucket = f"v2:{backend_label}:{'full' if self._config.fetch_full_page else 'snippet'}"

        fanout_started = time.monotonic()
        outcomes = self._resolve_queries(queries, bucket, loop_count, cancelled)
        fanout_seconds = time.monotonic() - fanout_started

        all_results: List[dict[str, Any]] = []
        answers: List[str] = []
        notices: List[str] = []
        backends: list[str] = []

        # Accumulate in query order (not completion order) so the merged result
        # list — and therefore the rerank input — stays deterministic.
        for outcome in outcomes:
            notices.extend(outcome.notices)
            rows = (outcome.payload or {}).get("results", [])
            if outcome.backend:
                backends.append(outcome.backend)
            if outcome.answer:
                answers.append(outcome.answer)
            all_results.extend(rows)

        top_k = (
            self._config.rerank_top_k
            if self._config.rerank_mode == "lexical" and not defer_top_k
            else 0
        )
        final_results = rerank_results(
            all_results,
            query,
            intent,
            top_k,
            excerpt=lambda row: evidence_excerpt(row, self._config.fetch_full_page),
            # Unranked direct searches may also serve clients listing links.
            allow_metadata=not top_k and not defer_top_k,
        )

        failed_calls = sum(outcome.failed and not outcome.shared for outcome in outcomes)
        cache_hits = sum(outcome.from_cache for outcome in outcomes)
        if telemetry is not None:
            telemetry.record_search_round(
                task_id,
                queries=queries,
                candidates=len(all_results),
                kept=len(final_results),
                wall_seconds=fanout_seconds,
                search_seconds=sum(outcome.elapsed for outcome in outcomes),
                cache_hits=cache_hits,
                failed_calls=failed_calls,
                coalesced=sum(outcome.shared for outcome in outcomes),
                skipped=sum(outcome.skipped for outcome in outcomes),
            )
        logger.info(
            "Pipeline: queries=%d failed=%d cache=%d merged=%d kept=%d",
            len(queries),
            failed_calls,
            cache_hits,
            len(all_results),
            len(final_results),
        )

        backend_label = ", ".join(dict.fromkeys(backends)) or backend_label
        payload = {
            "results": final_results,
            "queries": list(queries),
            "backend": backend_label,
            "answer": "\n".join(dict.fromkeys(a for a in answers if a)) or None,
            "notices": notices,
            "all_searches_failed": bool(outcomes) and all(outcome.failed for outcome in outcomes),
        }
        return payload, notices, payload["answer"], backend_label

    def _resolve_queries(
        self,
        queries: List[str],
        bucket: str,
        loop_count: int,
        cancelled: Optional[Event],
    ) -> List[_SubQueryOutcome]:
        """Resolve sub-queries concurrently and merge in query order."""
        if len(queries) <= 1 or not self._config.parallel_subqueries:
            return [self._resolve_one(q, bucket, loop_count, cancelled) for q in queries]

        workers = max(1, min(int(self._config.max_parallel_tasks), len(queries)))
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="subquery"
        ) as pool:
            return list(
                pool.map(lambda q: self._resolve_one(q, bucket, loop_count, cancelled), queries)
            )

    def _resolve_one(
        self,
        sub_query: str,
        bucket: str,
        loop_count: int,
        cancelled: Optional[Event],
    ) -> _SubQueryOutcome:
        """Serve one sub-query from cache or the live backend."""
        if cancelled and cancelled.is_set():
            return _SubQueryOutcome(query=sub_query, skipped=True)
        key = (bucket, normalize_query(sub_query), loop_count)
        with self._pending_lock:
            future = self._pending.get(key)
            owner = future is None
            if owner:
                cached = self._cache.get(sub_query, backend=bucket) if self._cache else None
                if cached is not None:
                    return _SubQueryOutcome(
                        query=sub_query, payload=cached, from_cache=True,
                        notices=list(cached.get("notices") or []),
                        answer=cached.get("answer"), backend=cached.get("backend"),
                    )
                self._pending[key] = future = Future()

        if not owner:
            # Waiters consume no provider slot. A failed owner wakes every waiter;
            # only active requests are shared, so a later call can retry normally.
            if cancelled:
                while not future.done():
                    if cancelled.is_set():
                        return _SubQueryOutcome(query=sub_query, skipped=True)
                    wait([future], timeout=0.1)
            outcome = deepcopy(future.result())
            return replace(outcome, query=sub_query, shared=not outcome.skipped, elapsed=0.0)

        try:
            outcome = self._dispatch_one(sub_query, loop_count, cancelled)
            if self._cache is not None and outcome.payload is not None:
                self._cache.put(sub_query, outcome.payload, backend=bucket)
            future.set_result(outcome)
            return outcome
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._pending_lock:
                self._pending.pop(key)

    def _dispatch_one(
        self, sub_query: str, loop_count: int, cancelled: Optional[Event]
    ) -> _SubQueryOutcome:
        while not self._search_slots.acquire(timeout=0.1):
            if cancelled and cancelled.is_set():
                return _SubQueryOutcome(query=sub_query, skipped=True)
        try:
            if cancelled and cancelled.is_set():
                return _SubQueryOutcome(query=sub_query, skipped=True)
            started = time.monotonic()
            try:
                payload, sub_notices, answer_text, resolved_backend = dispatch_search(
                    sub_query, self._config, loop_count
                )
            except Exception as exc:
                logger.warning("Sub-query search failed (%s)", type(exc).__name__)
                return _SubQueryOutcome(
                    query=sub_query,
                    notices=[f"子查询「{sub_query}」检索失败（{type(exc).__name__}）"],
                    elapsed=time.monotonic() - started,
                    failed=True,
                )
            elapsed = time.monotonic() - started

        finally:
            self._search_slots.release()

        return _SubQueryOutcome(
            query=sub_query,
            payload=payload,
            notices=list(sub_notices or []),
            answer=str(answer_text).strip() if answer_text else None,
            backend=resolved_backend,
            elapsed=elapsed,
        )


@dataclass
class _SubQueryOutcome:
    """How one sub-query resolved: cache hit, live search, or failure."""

    query: str
    payload: Optional[dict[str, Any]] = None
    notices: List[str] = field(default_factory=list)
    answer: Optional[str] = None
    backend: Optional[str] = None
    elapsed: float = 0.0
    from_cache: bool = False
    failed: bool = False
    shared: bool = False
    skipped: bool = False
