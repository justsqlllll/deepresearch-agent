"""Pure-logic tests for the semantic search cache (no network / LLM)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from services.cache import SearchCache, jaccard, normalize_query


def test_normalize_query_strips_punctuation_and_case():
    assert normalize_query("  OpenAI API, 延迟 优化! ") == "openai api 延迟 优化"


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
        cache = SearchCache(path=str(Path(tmp) / "c.json"), ttl_hours=24)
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
        cache.put("a查询", {"results": []}, backend="tavily")
        cache.put("b查询", {"results": []}, backend="advanced")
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


if __name__ == "__main__":
    import sys

    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} cache tests passed")