"""Exercise evidence-driven retrieval through the sync and streaming entry points."""

from __future__ import annotations

import json
from threading import Event

import pytest

from agent import DeepResearchAgent
from config import Configuration
from services import pipeline
from tests.test_research_workflow import _plan, _report
from tests.test_runtime_agent import _llm


def follow_up(query):
    return json.dumps(
        {
            "decision": "continue",
            "gap": "Need an independent measurement",
            "query": query,
        }
    )


ENOUGH = '{"decision":"enough"}'


def _workflow(monkeypatch, decisions, rows, **overrides):
    llm = _llm(_plan(1), *decisions, "observed [T1-S1]", _report("T1-S1"))
    monkeypatch.setattr(DeepResearchAgent, "_init_llm", lambda self: llm)
    calls = []

    def search(query, config, loop_count):
        calls.append((query, loop_count))
        result = rows[query]
        if isinstance(result, Exception):
            raise result
        return {"results": result, "backend": "stub"}, [], None, "stub"

    monkeypatch.setattr(pipeline, "dispatch_search", search)
    settings = dict(
        enable_notes=False,
        semantic_cache=False,
        query_expansion=False,
        adaptive_research=True,
        max_web_research_loops=3,
        rerank_top_k=2,
    )
    return DeepResearchAgent(Configuration(**(settings | overrides))), calls


def _doc(url, title, content):
    return {"url": f"https://paper.test/{url}", "title": title, "content": content}


FIRST = _doc("paper", "Original", "first observation")
NEW = _doc("data", "q1 intent", "new measurements q1")


@pytest.mark.parametrize("stream", [False, True])
def test_follow_up_merges_then_assigns_stable_citations(monkeypatch, stream):
    rows = {
        "q1": [FIRST],
        "measurement": [
            NEW,
            _doc("paper?utm_medium=a#notes", "Original", "longer first observation"),
        ],
    }
    agent, calls = _workflow(monkeypatch, [follow_up("measurement"), ENOUGH], rows)
    if stream:
        events = list(agent.run_stream("test"))
        rounds = [e for e in events if e["type"] == "research_round"]
        sources = next(e["sources"] for e in events if e["type"] == "sources")
        assert (
            events[-1]["type"] == "done"
            and "https://paper.test/data" in events[-2]["report"]
        )
    else:
        result = agent.run("test")
        task = result.todo_items[0]
        rounds, sources = task.research_rounds, task.sources
        assert task.stop_reason == "enough" and result.report_fallback is None
        metrics = result.telemetry["tasks"][0]
        assert metrics["queries_expanded"] == ["q1", "measurement"]
        assert (
            metrics["results_before_rerank"] == 3
            and metrics["results_after_rerank"] == 2
        )
    assert calls == [("q1", 0), ("measurement", 1)]
    assert [r["decision"] for r in rounds] == ["continue", "enough"]
    assert [r["new_sources"] for r in rounds] == [1, 1] and rounds[1]["gap"]
    assert [s["id"] for s in sources] == ["T1-S1", "T1-S2"]
    assert (
        sources[0]["url"] == NEW["url"]
        and sources[1]["excerpt"] == "longer first observation"
    )


@pytest.mark.parametrize(
    "decisions,follow,reason,limit",
    [
        ([ENOUGH], None, "enough", 3),
        (["not JSON"], None, "invalid_review", 3),
        ([follow_up(" Q1  ")], None, "duplicate_query", 3),
        ([follow_up("follow")], [NEW], "round_limit", 2),
        (
            [follow_up("follow")],
            [_doc("paper#section", "Other", "first observation")],
            "no_new_evidence",
            3,
        ),
        (
            [follow_up("follow")],
            RuntimeError("provider unavailable"),
            "search_failed",
            3,
        ),
        ([], None, "round_limit", 1),
    ],
)
def test_bounds_and_early_stops(monkeypatch, decisions, follow, reason, limit):
    rows = {"q1": [FIRST]}
    if follow is not None:
        rows["follow"] = follow
    agent, calls = _workflow(monkeypatch, decisions, rows, max_web_research_loops=limit)
    result = agent.run("bounded")
    task = result.todo_items[0]
    assert task.stop_reason == reason and task.status == "completed"
    assert len(calls) == (2 if follow is not None else 1)
    assert len(task.research_rounds) == len(calls)
    if reason == "search_failed":
        assert (
            "补充检索失败" in result.report_markdown
            and FIRST["url"] in result.report_markdown
        )


def test_review_cannot_repeat_an_expanded_first_round_query(monkeypatch):
    rows = {"q1": [FIRST], "extra": [NEW]}
    agent, calls = _workflow(
        monkeypatch,
        ['["q1", "extra"]', follow_up(" ExTrA ")],
        rows,
        query_expansion=True,
        expansion_queries=2,
        parallel_subqueries=False,
    )
    result = agent.run("test")
    task = result.todo_items[0]
    assert task.stop_reason == "duplicate_query" and calls == [("q1", 0), ("extra", 0)]
    assert task.research_rounds[0]["proposed_query"] == "ExTrA"
    assert "追问与已执行查询重复" in result.report_markdown


def test_new_candidate_ranked_out_does_not_trigger_another_review(monkeypatch):
    rows = {"q1": [NEW], "follow": [FIRST]}
    agent, calls = _workflow(monkeypatch, [follow_up("follow")], rows, rerank_top_k=1)
    task = agent.run("test").todo_items[0]
    assert task.stop_reason == "no_new_evidence" and len(calls) == 2
    assert (
        task.research_rounds[-1]["new_sources"] == 1
        and task.sources[0]["url"] == NEW["url"]
    )


def test_review_failure_preserves_observed_sources(monkeypatch):
    agent, calls = _workflow(monkeypatch, [], {"q1": [FIRST]})

    def outage(messages):
        raise TimeoutError("review provider timed out")

    monkeypatch.setattr(agent.llm, "invoke", outage)
    task = agent.run("test").todo_items[0]
    assert task.status == "completed" and task.stop_reason == "review_error"
    assert task.sources[0]["url"] == FIRST["url"] and len(calls) == 1


def test_cancel_during_review_prevents_next_lookup(monkeypatch):
    agent, calls = _workflow(monkeypatch, [], {"q1": [FIRST]})
    started, release, cancelled = Event(), Event(), Event()

    def delayed_review(messages):
        started.set()
        assert release.wait(5)
        return follow_up("unused")

    monkeypatch.setattr(agent.llm, "invoke", delayed_review)
    stream = agent.run_stream("test", cancel_event=cancelled)
    assert next(stream)["type"] == "status"
    assert next(stream)["type"] == "todo_list"
    assert next(stream)["type"] == "task_status"
    try:
        assert started.wait(5)
        cancelled.set()
    finally:
        release.set()
    assert list(stream) == [] and calls == [("q1", 0)]
