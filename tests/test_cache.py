"""Pure-logic tests for the semantic search cache (no network / LLM)."""

from __future__ import annotations

import json
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from services.cache import SearchCache, jaccard, normalize_query


def test_normalize_query_preserves_meaningful_punctuation():
    assert normalize_query("  OpenAI API, 延迟 优化! ") == "openai api, 延迟 优化!"
    assert normalize_query("C++") != normalize_query("C#")


def test_exact_hit_returns_cached_payload():
    with tempfile.TemporaryDirectory() as tmp:
        cache = SearchCache(path=str(Path(tmp) / "c.json"), ttl_hours=24)
        cache.put("llm agent 框架对比", {"results": [{"url": "a", "title": "t"}]}, backend="tavily")
        hit = cache.get("llm agent 框架对比", backend="tavily")
        assert hit is not None and hit["_from_cache"] is True
        assert hit["results"][0]["url"] == "a"
        assert cache.size == 1


def test_similar_hit_via_jaccard():
    with tempfile.TemporaryDirectory() as tmp:
        cache = SearchCache(path=str(Path(tmp) / "c.json"), ttl_hours=24, allow_similar=True)
        cache.put("agent 框架 对比", {"results": [{"url": "b"}]}, backend="tavily")
        # 3/4 token overlap => 0.75 >= 0.60, should hit
        hit = cache.get("AI agent 框架 对比", backend="tavily")
        assert hit is not None and hit["_from_cache"] is True


def test_unrelated_query_misses():
    with tempfile.TemporaryDirectory() as tmp:
        cache = SearchCache(path=str(Path(tmp) / "c.json"), ttl_hours=24)
        cache.put("python 网络编程", {"results": [{"url": "b"}]}, backend="tavily")
        assert cache.get("量子计算 产业化", backend="tavily") is None


def test_ttl_expiry():
    with tempfile.TemporaryDirectory() as tmp:
        cache = SearchCache(path=str(Path(tmp) / "c.json"), ttl_hours=1)
        cache.put("过期查询", {"results": [{"url": "x"}]}, backend="tavily")
        # manually age the entry beyond the TTL
        cache._data["tavily"][normalize_query("过期查询")]["ts"] = time.time() - 7200
        assert cache.get("过期查询", backend="tavily") is None


def test_clear_wipes_all():
    with tempfile.TemporaryDirectory() as tmp:
        cache = SearchCache(path=str(Path(tmp) / "c.json"), ttl_hours=24)
        cache.put("a查询", {"results": [{"url": "a"}]}, backend="tavily")
        cache.put("b查询", {"results": [{"url": "b"}]}, backend="advanced")
        assert cache.size == 2
        cache.clear()
        assert cache.size == 0


def test_persistence_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.json"
        c1 = SearchCache(path=str(path), ttl_hours=24)
        c1.put("跨轮查询", {"results": [{"url": "z", "title": "持久化"}]}, backend="tavily")
        c2 = SearchCache(path=str(path), ttl_hours=24)  # new instance, same file
        hit = c2.get("跨轮查询", backend="tavily")
        assert hit is not None and hit["results"][0]["title"] == "持久化"


def test_jaccard_basics():
    assert jaccard(["a", "b"], ["a", "b", "c"]) == 2 / 3
    assert jaccard([], []) == 0.0
    assert jaccard(["a"], ["b"]) == 0.0


def test_cache_payload_is_detached_and_empty_failures_are_ignored():
    with tempfile.TemporaryDirectory() as tmp:
        cache = SearchCache(str(Path(tmp) / "c.json"))
        payload = {"results": [{"url": "a"}], "backend": "stub", "answer": "answer", "notices": ["ok"]}
        cache.put("q", payload)
        cache.put("q", {"results": [], "notices": ["failed"]})
        hit = cache.get("Q")
        assert hit == {**payload, "_from_cache": True}
        hit["results"].clear()
        assert cache.get("q")["results"] == [{"url": "a"}]


def test_default_exact_queries_stay_separate():
    with tempfile.TemporaryDirectory() as tmp:
        cache = SearchCache(str(Path(tmp) / "c.json"))
        cache.put("2023 healthcare market global index report", {"results": [{"url": "a"}]})
        assert cache.get("2024 healthcare market global index report") is None


def test_independent_instances_merge_writes_and_see_clear():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.json"
        a, b = SearchCache(str(path)), SearchCache(str(path))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: (a if i % 2 else b).put(str(i), {"results": [{"url": str(i)}]}), range(16)))
        assert a.size == b.size == SearchCache(str(path)).size == 16
        b.clear()
        assert a.size == 0


def test_legacy_snapshot_ignores_malformed_entries():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.json"
        path.write_text(json.dumps({"tavily": {"q": {"ts": time.time(), "results": [{"url": "a"}]}, "bad": []}, "broken": 1}), encoding="utf-8")
        cache = SearchCache(str(path))
        assert cache.get("q")["results"] == [{"url": "a"}]
        assert cache.get("bad") is None


def _write_from_worker(path, worker):
    cache = SearchCache(path)
    for i in range(5):
        key = f"{worker}-{i}"
        cache.put(key, {"results": [{"url": key}]})


def test_processes_keep_each_others_entries():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "c.json")
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_write_from_worker, path, i) for i in range(2)]
            for future in futures:
                future.result(timeout=30)
        assert SearchCache(path).size == 10


def test_windows_reader_temporarily_blocks_replace():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.json"
        cache = SearchCache(path)
        cache.put("old", {"results": [{"url": "a"}]})
        busy = PermissionError("sharing violation")
        busy.winerror = 32
        replace = os.replace
        attempts = []

        def blocked_once(src, dst):
            attempts.append(src)
            if len(attempts) == 1:
                raise busy
            replace(src, dst)

        with patch("services.cache.os.replace", blocked_once):
            cache.put("new", {"results": [{"url": "b"}]})
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert SearchCache(path).size == 2
        with patch("services.cache.os.replace", side_effect=busy) as blocked:
            cache.put("blocked", {"results": [{"url": "c"}]})
        assert blocked.call_count == 5
        assert SearchCache(path).size == 2
        assert not Path(blocked.call_args.args[0]).exists()


def test_unreadable_cache_cannot_be_overwritten_by_a_partial_snapshot():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.json"
        SearchCache(path).put("old", {"results": [{"url": "a"}]})
        original = path.read_bytes()
        with patch.object(Path, "read_text", side_effect=PermissionError):
            SearchCache(path).put("new", {"results": [{"url": "b"}]})
        assert path.read_bytes() == original


if __name__ == "__main__":
    import sys

    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} cache tests passed")
