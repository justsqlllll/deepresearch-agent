"""Verify model call savings at the public entry point using a fixed search workload."""

import json

import pytest

from agent import DeepResearchAgent
from config import Configuration
from services import pipeline
from services.summarizer import _batch_chunks
from tests.test_research_workflow import _report, _task
from tests.test_runtime_agent import _llm


@pytest.mark.parametrize("bundled", [False, True])
def test_four_task_plan_uses_same_queries_with_four_fewer_model_calls(monkeypatch, bundled):
    tasks = [_task(i) for i in range(1, 5)]
    searches = []
    responses = []
    expected = []
    for task in tasks:
        query = task["query"]
        queries = [query, f"{query} data", f"{query} comparison"]
        expected.extend(queries)
        if bundled:
            task["queries"] = queries
        else:
            responses.append(json.dumps(queries))
        responses.append("Supported summary")
    llm = _llm(json.dumps({"tasks": tasks}), *responses, _report("T1-S1"))
    monkeypatch.setattr(DeepResearchAgent, "_init_llm", lambda self: llm)

    def search(query, config, loop_count):
        searches.append(query)
        source = {"url": "https://example.org/", "title": query, "content": "evidence"}
        return {"results": [source]}, [], None, "stub"

    monkeypatch.setattr(pipeline, "dispatch_search", search)
    agent = DeepResearchAgent(Configuration(
        enable_notes=False, semantic_cache=False, parallel_tasks=False,
        parallel_subqueries=False,
    ))
    result = agent.run("research topic")
    assert searches == expected
    assert result.telemetry["llm_usage"]["completed_calls"] == (6 if bundled else 10)
    assert not result.report_fallback


def test_incomplete_or_disabled_planner_batch_preserves_old_behavior():
    from services.planner import _validated_queries

    assert not _validated_queries("a", ["a", " A ", 1, "x" * 301, "b"], 3)
    assert not _validated_queries("a", ["a", "b", "c"], 1)
    assert _validated_queries("a", ["b", "B", "c", "d"], 3) == ["a", "b", "c"]


def test_summary_batch_flushes_first_tail_and_partial_failure(monkeypatch):
    timestamps = iter([0, 0.01, 0.1, 0.11])
    monkeypatch.setattr("services.summarizer.time.monotonic", lambda: next(timestamps))

    def upstream():
        yield from "abcd"
        raise TimeoutError()

    chunks = _batch_chunks(upstream())
    assert [next(chunks), next(chunks), next(chunks)] == ["a", "bc", "d"]
    with pytest.raises(TimeoutError):
        next(chunks)
