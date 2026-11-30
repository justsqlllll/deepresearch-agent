"""Pure-logic tests for lexical reranking (no network / LLM)."""

from __future__ import annotations

import sys

from services.rerank import rerank_results, score_source


def _src(url, title="", content=""):
    return {"url": url, "title": title, "content": content}


def test_dedupe_by_url_keeps_richest():
    results = [
        _src("https://a.io/page", title="t1", content="short"),
        _src("https://a.io/page", title="t2", content="a much longer content body"),
        _src("https://b.io/page", title="tb", content="bdy"),
    ]
    out = rerank_results(results, "query", "intent", top_k=0)
    assert len(out) == 2
    by_url = {s["url"]: s for s in out}
    assert by_url["https://a.io/page"]["content"] == "a much longer content body"


def test_relevant_source_ranks_first():
    query, intent = "Transformer 架构 注意力机制", "对比自注意力与线性注意力"
    relevant = _src(
        "https://x.io/tf", title="Transformer 架构与自注意力机制详解", content="注意力机制 transformer 架构"
    )
    noisy = _src(
        "https://y.io/cooking", title="家常菜谱二十例", content="醋溜土豆丝 红烧肉 做法"
    )
    out = rerank_results([noisy, relevant], query, intent, top_k=2)
    assert out[0]["url"] == "https://x.io/tf"


def test_top_k_truncation():
    results = [_src(f"https://s{i}.io", title=f"项 {i}", content="共同词条 检索 系统") for i in range(8)]
    out = rerank_results(results, "检索 系统 共同词条", "检索系统评测", top_k=3)
    assert len(out) == 3


def test_score_source_is_bounded_and_deterministic():
    s = _src("https://x.io", title="测试标题 A", content="")
    assert 0.0 <= score_source(s, "测试 检索", "测试标题") < 100.0
    assert score_source(s, "测试 检索", "测试标题") == score_source(s, "测试 检索", "测试标题")


def test_top_k_zero_keeps_all():
    results = [_src(f"https://s{i}.io", title=f"项 {i}") for i in range(5)]
    assert len(rerank_results(results, "q", "i", top_k=0)) == 5


def test_unsegmented_chinese_query_matches_long_chinese_title():
    rows = [_src("https://x.io", "红烧茄子"), _src("https://y.io", "数据中心的液冷技术发展现状")]
    assert rerank_results(rows, "液冷技术有哪些瓶颈", "", top_k=1) == [rows[1]]


def test_url_normalization_preserves_distinct_parameters_and_best_variant():
    rows = [
        _src("https://EXAMPLE.org:443/doc?v=1&utm_campaign=a#chapter", "short", "short"),
        _src("https://example.org/doc?v=1", "full", "more evidence"),
        _src("https://example.org/doc?v=2", "another edition", "v2"),
        _src("javascript:foo", "invalid scheme"),
        _src("https://example.org:bad", "invalid port"),
    ]
    assert rerank_results(rows, "doc", "", top_k=0) == [rows[1], rows[2]]


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} rerank tests passed")
