"""Tests for retrieval-pipeline sub-query fan-out (no network / LLM).

``dispatch_search`` is monkeypatched with a stub that sleeps, so the tests
observe real concurrency without touching Tavily.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from unittest.mock import patch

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


def test_mixed_outcomes_count_attempts_and_failure():
    def dispatch(query, config, loop):
        if query == "fail":
            raise RuntimeError("sensitive-provider-details")
        return {"results": [], "notices": []}, [], None, "stub"

    pipe = RetrievalPipeline(_cfg(), llm=None)
    telemetry = ResearchTelemetry()
    with patch.object(pipeline_module, "dispatch_search", dispatch):
        result, notices, *_ = pipe.run("q", "", 1, 0, telemetry, preset_queries=["fail", "empty"])
        assert result["all_searches_failed"] is False
        assert "sensitive-provider-details" not in str(notices)
        assert pipe.run("fail", "", 2, 0, telemetry)[0]["all_searches_failed"]
    search = telemetry.summary()["search"]
    assert (search["real_calls"], search["failed_calls"], search["cache_hits"]) == (3, 2, 0)


def test_cached_and_live_payloads_match_and_modes_stay_separate():
    payload = {"results": [{"url": "https://source.test", "content": "excerpt"}],
               "backend": "stub", "answer": "answer", "notices": ["notice"]}
    with TemporaryDirectory() as tmp, patch.object(
        pipeline_module, "dispatch_search", return_value=(payload, ["notice"], "answer", "stub")
    ) as dispatch:
        common = {"semantic_cache": True, "cache_path": str(Path(tmp) / "c.json")}
        first = RetrievalPipeline(_cfg(**common, fetch_full_page=True), llm=None)
        short = RetrievalPipeline(_cfg(**common, fetch_full_page=False), llm=None)
        cold = first.run("query", "", 1, 0)
        assert first.run("query", "", 1, 0) == cold
        assert dispatch.call_count == 1
        short.run("query", "", 1, 0)
        assert dispatch.call_count == 2


def test_nested_fanout_respects_run_budget():
    lock = Lock()
    two_active = Event()
    active = peak = 0

    def dispatch(query, config, loop):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active >= 2:
                two_active.set()
        try:
            assert two_active.wait(timeout=3)
            time.sleep(0.025)
            return {"results": [{"url": f"https://e.test/{query}", "content": query}]}, [], None, "stub"
        finally:
            with lock:
                active -= 1

    pipe = RetrievalPipeline(_cfg(max_parallel_tasks=2, parallel_subqueries=True), llm=None)
    with patch.object(pipeline_module, "dispatch_search", dispatch), ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(pipe.run, "q", "", i, 0, None, _queries(4)) for i in range(3)]
        assert all(len(f.result()[0]["results"]) == 4 for f in futures)
    assert peak == 2


def test_overlapping_queries_share_one_failure_then_retry():
    started, release, waiting = Event(), Event(), Event()
    calls = []

    class ObservedFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout=timeout)

    def dispatch(query, config, loop):
        calls.append(query)
        if len(calls) == 1:
            started.set()
            assert release.wait(timeout=3)
            raise RuntimeError("provider failed")
        return {"results": [{"title": "result", "url": "https://example.org"}]}, [], None, "stub"

    pipe = RetrievalPipeline(_cfg(), llm=None)
    metrics = ResearchTelemetry()
    with (
        patch.object(pipeline_module, "Future", ObservedFuture),
        patch.object(pipeline_module, "dispatch_search", dispatch),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(pipe.run, "Topic one", "", 1, 0, metrics)
        assert started.wait(3)
        second = pool.submit(pipe.run, "topic  ONE", "", 2, 0, metrics)
        try:
            assert waiting.wait(3)
        finally:
            release.set()
        assert first.result()[0]["all_searches_failed"]
        assert second.result()[0]["all_searches_failed"]
        assert pipe.run("Topic one", "", 3, 0, metrics)[0]["results"]
    search = metrics.summary()["search"]
    assert calls == ["Topic one", "Topic one"]
    assert (search["real_calls"], search["failed_calls"], search["coalesced"]) == (2, 1, 1)


def test_cancelled_query_waiting_for_slot_never_dispatches():
    occupied, release, cancelled = Event(), Event(), Event()

    def dispatch(query, config, loop):
        assert query == "first"
        occupied.set()
        assert release.wait(3)
        return {"results": []}, [], None, "stub"

    pipe = RetrievalPipeline(_cfg(max_parallel_tasks=1), llm=None)
    metrics = ResearchTelemetry()
    with patch.object(pipeline_module, "dispatch_search", dispatch), ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(pipe.run, "first", "", 1, 0, metrics)
        assert occupied.wait(3)
        try:
            second = pool.submit(pipe.run, "second", "", 2, 0, metrics, cancelled=cancelled)
            cancelled.set()
            assert not second.result(timeout=2)[0]["results"]
        finally:
            release.set()
        first.result()
    search = metrics.summary()["search"]
    assert (search["real_calls"], search["skipped"], search["failed_calls"]) == (1, 1, 0)


def test_multiround_telemetry_keeps_batches_and_counts_final_sources_once():
    def dispatch(query, config, loop):
        if query == "failed":
            raise RuntimeError("provider unavailable")
        rows = [
            {"url": f"https://e.test/{n}", "title": "query", "content": "evidence"}
            for n in ([1, 2, 3] if query == "original" else [2, 4])
        ]
        return {"results": rows, "backend": "stub"}, [], None, "stub"

    with TemporaryDirectory() as tmp, patch.object(pipeline_module, "dispatch_search", dispatch):
        pipe = RetrievalPipeline(
            _cfg(semantic_cache=True, cache_path=str(Path(tmp) / "cache.json"), rerank_top_k=2),
            llm=None,
        )
        telemetry = ResearchTelemetry()
        first, *_ = pipe.run("original", "", 1, 0, telemetry)
        second, *_ = pipe.run("followup", "", 1, 1, telemetry, ["original", "followup", "failed"])
        assert first["queries"] == ["original"]
        assert second["queries"] == ["original", "followup", "failed"]
        telemetry.record_final_sources(1, 2)
        snapshot = telemetry.summary()
        task = snapshot["tasks"][0]
        rounds = task["search_rounds"]
        assert [r["queries"] for r in rounds] == [first["queries"], second["queries"]]
        assert [r["round"] for r in rounds] == [1, 2]
        assert [r["candidates"] for r in rounds] == [3, 5]
        assert [r["kept"] for r in rounds] == [2, 2]
        assert task["results_before_rerank"] == 8
        assert task["results_after_rerank"] == 2
        assert task["queries_expanded"] == first["queries"] + second["queries"]
        assert abs(task["search_wall_seconds"] - sum(r["search_wall_seconds"] for r in rounds)) < 0.0011
        assert (rounds[1]["real_calls"], rounds[1]["cache_hits"], rounds[1]["failed_calls"]) == (2, 1, 1)
        totals = snapshot["search"]
        assert (totals["real_calls"], totals["cache_hits"], totals["failed_calls"]) == (3, 1, 1)


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} pipeline-parallel tests passed")
