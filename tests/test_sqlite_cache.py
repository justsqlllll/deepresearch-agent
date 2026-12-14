"""Parity, persistence and concurrency checks for the opt-in search cache."""

from __future__ import annotations

import multiprocessing
import sqlite3
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from unittest.mock import patch

import pytest

from services.cache import SearchCache


def _payload(text):
    return {
        "results": [{"content": text, "url": "https://example.org/source"}],
        "backend": "tavily",
        "notices": ["notice"],
        "answer": text,
    }


@pytest.mark.parametrize("suffix", [".db", ".sqlite", ".SQLite3"])
def test_round_trip_and_overwrite(tmp_path, suffix):
    path = tmp_path / "new folder" / f"检索{suffix}"
    cache = SearchCache(path)
    assert cache.get("q") is None and cache.size == 0
    assert not path.exists()
    bucket = "v2:tavily:snippet"
    source = _payload("原文")
    cache.put(" Q  二 ", {**source, "extra": "ignore"}, bucket)
    source["results"].clear()
    hit = SearchCache(path).get("q 二", bucket)
    assert hit == {**_payload("原文"), "_from_cache": True}
    hit["results"].clear()
    assert cache.get("q 二", bucket)["results"]
    assert cache.get("q 二", "v2:tavily:full") is None
    cache.put("q 二", _payload("updated"), bucket)
    cache.put("q 二", {"results": []}, bucket)
    cache.put("q 二", {"results": [object()]}, bucket)
    cache.put("  ", _payload("skip"), bucket)
    assert cache.size == 1 and cache.get("q 二", bucket)["answer"] == "updated"
    assert path.read_bytes().startswith(b"SQLite format 3")
    SearchCache(path).clear()
    assert cache.size == 0 and cache.get("q 二", bucket) is None


def test_fuzzy_is_opt_in_and_backend_scoped(tmp_path):
    path = tmp_path / "cache.sqlite"
    exact = SearchCache(path)
    exact.put("agent 框架 对比", _payload("first"))
    exact.put("ai 框架 对比", _payload("second"))
    query = "ai agent 框架 对比"
    assert exact.get(query) is None
    fuzzy = SearchCache(path, allow_similar=True)
    assert fuzzy.get(query)["answer"] == "first"
    assert fuzzy.get(query, "duckduckgo") is None
    exact.put(query, _payload("exact"))
    assert fuzzy.get(query)["answer"] == "exact"


def test_ttl_boundaries_and_cleanup(tmp_path):
    path = tmp_path / "cache.sqlite"
    cache = SearchCache(path, ttl_hours=1, allow_similar=True)
    with patch("services.cache.time") as clock:
        clock.time.return_value = 10000
        cache.put("one two three", _payload("old"))
        clock.time.return_value = 9999
        assert cache.size == 0 and cache.get("one two three") is None
        clock.time.return_value = 13599
        assert cache.size == 1 and cache.get("one two three more")
        assert SearchCache(path, ttl_hours=0).get("one two three") is None
        clock.time.return_value = 13600
        assert cache.size == 0 and cache.get("one two three more") is None
        cache.put("fresh", _payload("new"))
        assert cache.size == 1
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT query FROM search_cache").fetchall() == [("fresh",)]


def test_invalid_database_is_a_miss_and_never_replaced(tmp_path):
    path = tmp_path / "legacy.db"
    path.write_bytes(b"invalid database")
    cache = SearchCache(path)
    cache.put("q", _payload("new"))
    assert cache.get("q") is None and cache.size == 0
    assert path.read_bytes() == b"invalid database"


def test_pipeline_replays_persisted_backend_payload(tmp_path):
    from config import Configuration
    from metrics import ResearchTelemetry
    from services.pipeline import RetrievalPipeline

    config = Configuration(
        cache_path=str(tmp_path / "search.sqlite"), query_expansion=False
    )
    data = _payload("saved")
    response = (data, data["notices"], data["answer"], data["backend"])
    telemetry = ResearchTelemetry()
    with patch("services.pipeline.dispatch_search", return_value=response) as dispatch:
        cold = RetrievalPipeline(config, llm=None).run("q", "", 1, 0)
        warm = RetrievalPipeline(config, llm=None).run("q", "", 1, 0, telemetry)
    dispatch.assert_called_once()
    assert warm == cold
    assert telemetry.summary()["search"]["cache_hits"] == 1


def _write_batch(path, worker):
    cache = SearchCache(path)
    for i in range(10):
        key = f"{worker}-{i}"
        cache.put(key, _payload(key))


def test_threads_and_processes_share_db(tmp_path):
    path = tmp_path / "cache.sqlite"
    cache = SearchCache(path)
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(_write_batch, path, worker) for worker in range(3)]
        for future in futures:
            future.result(timeout=30)
    assert cache.size == 30
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: cache.put(f"3-{i}", _payload(f"3-{i}")), range(10)))
    assert cache.size == 40
    for worker in range(4):
        for i in range(10):
            key = f"{worker}-{i}"
            assert cache.get(key)["answer"] == key
