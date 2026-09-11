"""Retrieval pipeline: query expansion -> (cache | live search) -> rerank.

Replaces the single ``dispatch_search`` call per task with the P3-enhanced flow
while keeping the exact same return contract, so ``_execute_task`` only needs a
one-line swap. All counters/timings are reported into the shared telemetry.

Thread-safety: every mutable collaborator (cache, telemetry) owns its own lock;
the shared ``SearchTool`` is a stateless requests wrapper already exercised by
the parallel streaming path.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from config import Configuration
from metrics import ResearchTelemetry
from runtime.llm import ResearchLLM
from services.cache import SearchCache
from services.expander import QueryExpander
from services.rerank import rerank_results
from services.search import dispatch_search
from utils import get_config_value

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """Orchestrates expansion, cached/live search and reranking for one task."""

    def __init__(
        self,
        config: Configuration,
        llm: ResearchLLM,
    ) -> None:
        self._config = config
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
        return self._cache

    def run(
        self,
        query: str,
        intent: str,
        task_id: int,
        loop_count: int,
        telemetry: Optional[ResearchTelemetry] = None,
        preset_queries: Optional[List[str]] = None,
    ) -> Tuple[dict[str, Any] | None, List[str], Optional[str], str]:
        """Return ``(payload, notices, answer_text, backend_label)`` — same shape as ``dispatch_search``.

        ``preset_queries`` replays a fixed expansion (eval cache-warm run) and
        skips the expander, so cold-vs-warm cache comparisons share the identical
        retrieval workload.
        """
        if preset_queries:
            queries = list(preset_queries)
        elif self._expander is not None:
            queries, _ = self._expander.expand(query, intent)
        else:
            queries = [query]

        if telemetry is not None:
            telemetry.record_expansion(task_id, queries)

        bucket = get_config_value(self._config.search_api)
        backend_label = get_config_value(self._config.search_api)

        fanout_started = time.monotonic()
        outcomes = self._resolve_queries(queries, bucket, loop_count)
        if telemetry is not None:
            telemetry.record_search_wall(task_id, time.monotonic() - fanout_started)

        all_results: List[dict[str, Any]] = []
        answers: List[str] = []
        notices: List[str] = []
        real_calls = 0

        # Accumulate in query order (not completion order) so the merged result
        # list — and therefore the rerank input — stays deterministic.
        for outcome in outcomes:
            if outcome.backend:
                backend_label = outcome.backend
            notices.extend(outcome.notices)
            if outcome.failed:
                continue
            if outcome.answer:
                answers.append(outcome.answer)
            if not outcome.from_cache:
                real_calls += 1
            if telemetry is not None:
                telemetry.record_search(
                    task_id,
                    from_cache=outcome.from_cache,
                    n_results=len((outcome.payload or {}).get("results", [])),
                    seconds=outcome.elapsed,
                )
            all_results.extend((outcome.payload or {}).get("results", []))

        # URL-level de-duplication + relevance reranking
        merged_before = _dedupe_by_url(all_results)
        top_k = int(self._config.rerank_top_k or 0)
        if top_k <= 0 or self._config.rerank_mode != "lexical":
            final_results = merged_before
            reranked_after = len(final_results)
        else:
            final_results = rerank_results(merged_before, query, intent, top_k)
            reranked_after = len(final_results)

        if telemetry is not None:
            telemetry.record_rerank(
                task_id,
                before=len(all_results),
                after=reranked_after,
            )

        logger.info(
            "Pipeline: queries=%d real=%d cache=%d merged=%d kept=%d",
            len(queries),
            real_calls,
            len(queries) - real_calls,
            len(all_results),
            reranked_after,
        )

        payload = {
            "results": final_results,
            "backend": backend_label,
            "answer": "\n".join(dict.fromkeys(a for a in answers if a)) or None,
            "notices": notices,
        }
        return payload, notices, payload["answer"], backend_label

    def _resolve_queries(
        self,
        queries: List[str],
        bucket: str,
        loop_count: int,
    ) -> List[_SubQueryOutcome]:
        """Resolve every sub-query, preserving query order.

        The task-level pool caps how many *tasks* run at once; on its own that
        still leaves a task's own sub-queries executing one after another, so
        the retrieval stage runs well below the parallelism the controlled
        probe measures. Fanning the sub-queries out here closes that gap. Every
        collaborator touched (cache, search tool) is already thread-safe — the
        task-level pool has been calling them concurrently all along.
        """
        if len(queries) <= 1 or not self._config.parallel_subqueries:
            return [self._resolve_one(q, bucket, loop_count) for q in queries]

        workers = max(1, min(int(self._config.max_parallel_tasks), len(queries)))
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="subquery"
        ) as pool:
            # map() preserves input order and re-raises worker exceptions;
            # _resolve_one swallows its own, so nothing escapes.
            return list(
                pool.map(lambda q: self._resolve_one(q, bucket, loop_count), queries)
            )

    def _resolve_one(
        self,
        sub_query: str,
        bucket: str,
        loop_count: int,
    ) -> _SubQueryOutcome:
        """Serve one sub-query from cache or the live backend."""
        if self._cache is not None:
            cached_payload = self._cache.get(sub_query, backend=bucket)
            if cached_payload is not None:
                logger.info("Search cache HIT: %s", sub_query)
                return _SubQueryOutcome(
                    query=sub_query, payload=cached_payload, from_cache=True
                )

        started = time.monotonic()
        try:
            payload, sub_notices, answer_text, resolved_backend = dispatch_search(
                sub_query,
                self._config,
                loop_count,
            )
        except Exception as exc:  # a failing sub-query must not kill the task
            logger.warning("Sub-query search failed (%s): %s", sub_query, exc)
            return _SubQueryOutcome(
                query=sub_query,
                notices=[f"子查询「{sub_query}」检索失败：{exc}"],
                elapsed=time.monotonic() - started,
                failed=True,
            )

        elapsed = time.monotonic() - started
        if self._cache is not None and payload is not None:
            self._cache.put(sub_query, payload, backend=bucket)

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


def _dedupe_by_url(results: List[dict[str, Any]]) -> List[dict[str, Any]]:
    """Drop duplicate URLs, keeping the first occurrence (kept order stable)."""
    seen: set[str] = set()
    deduped: List[dict[str, Any]] = []
    for item in results:
        url = str(item.get("url") or "")
        if not url or url in seen:
            continue
        seen.add(url)
        deduped.append(item)
    return deduped