"""Tests for retrieval-pipeline sub-query fan-out (no network / LLM).

``dispatch_search`` is monkeypatched with a stub that sleeps, so the tests
observe real concurrency without touching Tavily.
"""

from __future__ import annotations

import sys
import time

from config import Configuration
from metrics import ResearchTelemetry
from services import pipeline as pipeline_module
from services.pipeline import RetrievalPipeline

SLEEP = 0.2


def _stub_dispatch(calls, *, fail_on=None):
    """Build a dispatch_search stand-in recording call order."""

    def _dispatch(query, config, loop_count):
        calls.append(query)
        if fail_on is not None and query == fail_on:
            raise RuntimeError("boom")
        time.sleep(SLEEP)
        return (
            {
                "results": [{"url": f"https://{abs(hash(query))}.io", "title": query, "content": query}],
                "backend": "stub",
                "answer": f"answer:{query}",
                "notices": [],
            },
            [],
            f"answer:{query}",
            "stub",
        )

    return _dispatch


def _cfg(**overrides):
    base = {
        "query_expansion": False,
        "expansion_queries": 1,
        "rerank_top_k": 0,
        "semantic_cache": False,
    }
    base.update(overrides)
    return Configuration.from_env(overrides=base)


def _queries(n=3):
    return [f"query-{i}" for i in range(n)]


def test_subqueries_run_concurrently():
    """Three 0.2s searches (incl. the serial expander step) must beat serial."""
    calls = []
    original = pipeline_module.dispatch_search
    pipeline_module.dispatch_search = _stub_dispatch(calls)
    try:
        pipe = RetrievalPipeline(_cfg(parallel_subqueries=True), llm=None)
        started = time.monotonic()
        payload, _notices, _answer, _backend = pipe.run(
            "query-0", "intent", 1, 1, preset_queries=_queries(3)
        )
        elapsed = time.monotonic() - started
    finally:
        pipeline_module.dispatch_search = original

    assert len(payload["results"]) == 3
    # serial would be >= 3 * SLEEP (0.6s); concurrent should land near 1 * SLEEP
    assert elapsed < 3 * SLEEP * 0.75, f"sub-queries did not overlap ({elapsed:.2f}s)"


def test_serial_mode_still_works():
    calls = []
    original = pipeline_module.dispatch_search
    pipeline_module.dispatch_search = _stub_dispatch(calls)
    try:
        pipe = RetrievalPipeline(_cfg(parallel_subqueries=False), llm=None)
        payload, _notices, _answer, _backend = pipe.run(
            "query-0", "intent", 1, 1, preset_queries=_queries(3)
        )
    finally:
        pipeline_module.dispatch_search = original

    assert len(payload["results"]) == 3


def test_result_order_follows_query_order_not_completion_order():
    """A slow first query must not get spliced to the end of the merged list."""

    def _dispatch(query, config, loop_count):
        # later queries finish first, so completion order != query order
        time.sleep(SLEEP * (3 - int(query.split("-")[1])))
        return (
            {
                "results": [{"url": f"https://{query}.io", "title": query, "content": query}],
                "backend": "stub",
                "answer": None,
                "notices": [],
            },
            [],
            None,
            "stub",
        )

    original = pipeline_module.dispatch_search
    pipeline_module.dispatch_search = _dispatch
    try:
        pipe = RetrievalPipeline(_cfg(parallel_subqueries=True), llm=None)
        payload, _notices, _answer, _backend = pipe.run(
            "query-0", "intent", 1, 1, preset_queries=_queries(3)
        )
    finally:
        pipeline_module.dispatch_search = original

    assert [r["title"] for r in payload["results"]] == ["query-0", "query-1", "query-2"]


def test_failing_subquery_is_reported_and_others_survive():
    calls = []
    original = pipeline_module.dispatch_search
    pipeline_module.dispatch_search = _stub_dispatch(calls, fail_on="query-1")
    try:
        pipe = RetrievalPipeline(_cfg(parallel_subqueries=True), llm=None)
        payload, notices, _answer, _backend = pipe.run(
            "query-0", "intent", 1, 1, preset_queries=_queries(3)
        )
    finally:
        pipeline_module.dispatch_search = original

    assert len(payload["results"]) == 2, "the two healthy sub-queries must still merge"
    assert any("query-1" in n for n in notices), notices


def test_search_wall_metric_is_recorded_and_tracks_the_critical_path():
    calls = []
    original = pipeline_module.dispatch_search
    pipeline_module.dispatch_search = _stub_dispatch(calls)
    try:
        telemetry = ResearchTelemetry()
        telemetry.begin("t")
        telemetry.task_started(1, "task")
        pipe = RetrievalPipeline(_cfg(parallel_subqueries=True), llm=None)
        pipe.run("query-0", "intent", 1, 1, telemetry=telemetry, preset_queries=_queries(3))
        summary = telemetry.summary()["tasks"][0]
    finally:
        pipeline_module.dispatch_search = original

    # sum of per-query latencies stays ~3x a single query...
    assert summary["search_seconds"] >= 3 * SLEEP * 0.9
    # ...while the wall-clock is the critical path
    assert summary["search_wall_seconds"] < 3 * SLEEP * 0.75
    assert summary["search_wall_seconds"] < summary["search_seconds"]


def test_single_query_skips_the_pool():
    calls = []
    original = pipeline_module.dispatch_search
    pipeline_module.dispatch_search = _stub_dispatch(calls)
    try:
        pipe = RetrievalPipeline(_cfg(parallel_subqueries=True), llm=None)
        payload, _notices, _answer, _backend = pipe.run(
            "only", "intent", 1, 1, preset_queries=["only"]
        )
    finally:
        pipeline_module.dispatch_search = original

    assert len(payload["results"]) == 1


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} pipeline-parallel tests passed")
