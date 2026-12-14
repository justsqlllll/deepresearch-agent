"""Regression cases for selection before citation IDs are assigned."""

from __future__ import annotations

import pytest

from config import Configuration
from metrics import ResearchTelemetry
from services import pipeline
from tests.test_adaptive_research import ENOUGH, FIRST, _doc, _workflow, follow_up


@pytest.mark.parametrize("top_k", [0, 1])
def test_unusable_duplicates_cannot_displace_citable_snippets(monkeypatch, top_k):
    good = _doc("paper", "Original", "useful data")
    rows = [
        _doc("paper?utm_campaign=ad", "q1 intent", " " * 100),
        {**good, "content": None, "raw_content": "q1 " * 100},
        {**good, "content": ["q1"] * 100},
        {**good, "content": "tiny", "raw_content": "q1 " * 100},
        good,
    ]
    agent, _ = _workflow(
        monkeypatch,
        [],
        {"q1": rows},
        adaptive_research=False,
        fetch_full_page=False,
        rerank_top_k=top_k,
    )
    result = agent.run("test")
    assert [s["excerpt"] for s in result.todo_items[0].sources] == ["useful data"]
    metrics = result.telemetry["tasks"][0]
    assert metrics["results_before_rerank"] == len(rows)
    assert metrics["results_after_rerank"] == 1


@pytest.mark.parametrize("full_page", [True, False])
def test_top_k_applies_only_to_visible_evidence(monkeypatch, full_page):
    raw = {**_doc("raw", "q1", "   "), "raw_content": "original document"}
    rows = [
        {"url": "javascript:skip", "title": "q1 intent", "content": "q1"},
        _doc("empty", "q1 intent", "  "),
        raw,
        FIRST,
    ]
    monkeypatch.setattr(
        pipeline,
        "dispatch_search",
        lambda *_: ({"results": rows}, [], None, "stub"),
    )
    telemetry = ResearchTelemetry()
    config = Configuration(
        fetch_full_page=full_page,
        query_expansion=False,
        semantic_cache=False,
        rerank_top_k=1,
    )
    pipe = pipeline.RetrievalPipeline(config, llm=None)
    payload, *_ = pipe.run("q1", "intent", 1, 0, telemetry)
    assert payload["results"] == [raw if full_page else FIRST]
    batch = telemetry.summary()["tasks"][0]["search_rounds"][0]
    assert (batch["candidates"], batch["kept"]) == (4, 1)


def test_adaptive_selection_competes_across_all_queries_by_original_goal(monkeypatch):
    better = _doc("best", "q1", "q1 data")
    rows = {
        "q1": [FIRST, _doc("other", "other", "observation")],
        # A per-round Top-1 would retain the follow-up wording and lose 'better'.
        "follow": [_doc("tangent", "follow", "follow"), better],
    }
    agent, calls = _workflow(
        monkeypatch,
        [follow_up("follow")],
        rows,
        rerank_top_k=1,
        max_web_research_loops=2,
    )
    result = agent.run("test")
    task = result.todo_items[0]
    assert calls == [("q1", 0), ("follow", 1)]
    assert [(s["id"], s["url"]) for s in task.sources] == [("T1-S1", better["url"])]
    assert [r["new_sources"] for r in task.research_rounds] == [2, 2]
    assert [r["retained_sources"] for r in task.research_rounds] == [1, 1]
    metrics = result.telemetry["tasks"][0]
    assert [r["kept"] for r in metrics["search_rounds"]] == [2, 2]
    assert metrics["results_before_rerank"] == 4
    assert metrics["results_after_rerank"] == 1


def test_richer_copy_can_fill_a_gap_without_adding_another_url(monkeypatch):
    richer = _doc("paper#details", "Original", "first observation with data")
    agent, _ = _workflow(
        monkeypatch,
        [follow_up("details"), ENOUGH],
        {"q1": [FIRST], "details": [richer]},
    )
    task = agent.run("test").todo_items[0]
    assert task.research_rounds[-1]["new_sources"] == 0
    assert task.stop_reason == "enough"
    assert [s["excerpt"] for s in task.sources] == [richer["content"]]
