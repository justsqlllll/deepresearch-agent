"""Pure-logic tests for the fragile-JSON extraction helpers."""

from __future__ import annotations

import sys
from types import SimpleNamespace

from services.expander import QueryExpander
from services.text_processing import extract_json_payload, extract_string_list


def test_extract_array_from_noisy_text():
    raw = "好的，结果如下：[\"查询A\", \"查询B\", \"查询C\"] 再见。"
    assert extract_string_list(raw) == ["查询A", "查询B", "查询C"]


def test_extract_queries_from_object():
    raw = '{"queries": ["q1", "q2"], "rank": 3}'
    assert extract_string_list(raw) == ["q1", "q2"]


def test_extract_object():
    assert extract_json_payload('前文 {"a": 1, "b": [2]} 后文') == {"a": 1, "b": [2]}


def test_extract_unparseable_returns_none():
    assert extract_json_payload("没有大括号，什么 JSON 也没有") is None
    assert extract_string_list("全是散文") == []


def test_extract_filters_empty_strings():
    assert extract_string_list('["a", "", "b", " "]') == ["a", "b"]


def test_outer_array_and_malformed_expansion_entries():
    assert extract_json_payload('prefix [invalid] [{"angle": 3}] suffix') == [{"angle": 3}]
    assert extract_string_list('[null, 5, {"angle": 3}, "real"]') == ["real"]


def test_expansion_preserves_original_and_counts_distinct_queries():
    class FakeLLM:
        def invoke(self, messages, temperature):
            return '["Q", "", "angle   two", "ANGLE TWO", null, "angle three"]'

    expander = QueryExpander(FakeLLM(), SimpleNamespace(expansion_queries=3))
    assert expander.expand("q", "intent")[0] == ["q", "angle   two", "angle three"]


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} extract tests passed")
