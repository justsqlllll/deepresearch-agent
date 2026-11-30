"""Offline regressions for both public research entry points."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Barrier, Event, Lock

import pytest

from agent import DeepResearchAgent
from config import Configuration
from models import SummaryState, TodoItem
from services.evidence import MAX_EXCERPT_CHARS, collect_evidence
from services.planner import PlanningService
from services.summarizer import _visible_chunks
from tests.test_runtime_agent import _llm


def _task(index):
    return {"title": f"Task {index}", "intent": f"Intent {index}", "query": f"q{index}"}


def _plan(*indices):
    return json.dumps({"tasks": [_task(i) for i in indices]})


def _report(*ids):
    return json.dumps(
        {
            key: [{"text": f"A supported {key} statement.", "source_ids": list(ids)}]
            for key in ("background", "insights", "evidence", "risks")
        }
    )


def _agent(
    monkeypatch,
    responses,
    *,
    notes=False,
    workspace="./notes",
    workers=1,
    parallel=True,
):
    monkeypatch.setattr(DeepResearchAgent, "_init_llm", lambda self: _llm(*responses))
    config = Configuration(
        enable_notes=notes,
        notes_workspace=str(workspace),
        semantic_cache=False,
        query_expansion=False,
        parallel_tasks=parallel,
        max_parallel_tasks=workers,
    )
    agent = DeepResearchAgent(config)
    monkeypatch.setattr(agent._pipeline, "run", _search)
    return agent


def _search(query, intent, task_id, loop_count, **kwargs):
    assert loop_count == 0
    if query == "q2":
        raise RuntimeError("simulated task error")
    if query == "q3":
        return {"results": [], "all_searches_failed": False}, [], None, "stub"
    if query == "q4":
        return {"results": [], "all_searches_failed": True}, ["检索失败"], None, "stub"
    return (
        {
            "results": [
                {
                    "title": "Test",
                    "url": f"https://example.org/{task_id}",
                    "content": "short excerpt",
                }
            ]
        },
        [],
        None,
        "stub",
    )


@pytest.mark.parametrize("stream", [False, True])
def test_public_entrypoints_preserve_partial_results(monkeypatch, stream):
    agent = _agent(
        monkeypatch, [_plan(1, 2, 3, 4), "summary [T1-S1]", _report("T1-S1")]
    )
    if stream:
        events = list(agent.run_stream("topic"))
        assert events[-1] == {"type": "done"}
        statuses = [
            e["status"]
            for e in events
            if e["type"] == "task_status" and e["status"] != "in_progress"
        ]
        assert [e["content"] for e in events if e["type"] == "task_summary_chunk"]
        source = next(e["sources"][0] for e in events if e["type"] == "sources")
        report = events[-2]["report"]
    else:
        result = agent.run("topic")
        statuses = [t.status for t in result.todo_items]
        source = result.todo_items[0].sources[0]
        report = result.report_markdown
    assert statuses == ["completed", "failed", "skipped", "failed"]
    assert source == {
        "id": "T1-S1",
        "title": "Test",
        "url": "https://example.org/1",
        "excerpt": "short excerpt",
    }
    assert "[T1-S1]" in report and "https://example.org/1" in report
    assert "执行失败" in report and "无可用检索证据" in report


def test_actual_tool_calls_and_notes_are_scoped_per_run(monkeypatch, tmp_path):
    note_call = '[TOOL_CALL:note:{"action":"create","task_id":1,"title":"任务 1","content":"plan"}]'
    plan = _plan(1)
    agent = _agent(
        monkeypatch,
        [
            note_call,
            plan,
            "first [T1-S1]",
            _report("T1-S1"),
            plan,
            "second [T1-S1]",
            _report("T1-S1"),
        ],
        notes=True,
        workspace=tmp_path,
    )
    first = list(agent.run_stream("topic A"))
    second = list(agent.run_stream("topic B"))
    first_tools = [e for e in first if e["type"] == "tool_call"]
    assert [e["parameters"]["action"] for e in first_tools] == [
        "create",
        "update",
        "create",
    ]
    first_task = Path(
        next(
            e["note_path"]
            for e in first
            if e["type"] == "task_status" and e["status"] == "completed"
        )
    )
    first_report = Path(
        next(e["note_path"] for e in first if e["type"] == "report_note")
    )
    second_report = Path(
        next(e["note_path"] for e in second if e["type"] == "report_note")
    )
    assert "first [T1-S1]" in first_task.read_text(encoding="utf-8")
    assert first_report.parent == first_task.parent != second_report.parent
    assert "topic A" in first_report.read_text(encoding="utf-8")
    assert [e["event_id"] for e in second if e["type"] == "tool_call"] == [1, 2]


@pytest.mark.parametrize("parallel,expected", [(True, 2), (False, 1)])
def test_stream_obeys_configured_task_limit(monkeypatch, parallel, expected):
    agent = _agent(monkeypatch, [_plan(1, 2, 3, 4)], workers=2, parallel=parallel)
    lock = Lock()
    barrier = Barrier(expected)
    active = peak = 0

    def observe(*args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        # Synchronize waves without requiring a machine-specific latency threshold.
        barrier.wait(timeout=5)
        with lock:
            active -= 1
        return {"results": []}, [], None, "stub"

    monkeypatch.setattr(agent._pipeline, "run", observe)
    events = list(agent.run_stream("cap"))
    assert peak == expected
    assert all(
        e["status"] == "skipped"
        for e in events
        if e["type"] == "task_status" and e["status"] != "in_progress"
    )


def test_cancellation_and_reentry(monkeypatch):
    agent = _agent(monkeypatch, [_plan(1, 2)])
    cancelled = Event()
    stream = agent.run_stream("topic A", cancel_event=cancelled)
    assert next(stream)["type"] == "status"
    with pytest.raises(RuntimeError):
        agent.run("topic B")
    assert next(stream)["type"] == "todo_list"
    cancelled.set()
    assert list(stream) == []
    assert (
        agent.run("topic C", preplanned=[TodoItem(id=4, **_task(4))]).report_fallback
        == "no_evidence"
    )


def test_replay_uses_clean_task_state(monkeypatch):
    original = TodoItem(
        id=3, **_task(3), status="completed", summary="old", note_id="old-id"
    )
    agent = _agent(monkeypatch, [])
    output = agent.run("replay", preplanned=[original]).todo_items[0]
    assert (output.status, output.summary, output.note_id) == ("skipped", None, None)
    assert (original.status, original.summary, original.note_id) == (
        "completed",
        "old",
        "old-id",
    )


def test_query_replay_is_scoped_to_one_run(monkeypatch):
    task = TodoItem(id=3, **_task(3))
    agent = _agent(monkeypatch, [])
    seen = []

    def observe(*args, preset_queries, **kwargs):
        seen.append(preset_queries)
        return {"results": []}, [], None, "stub"

    monkeypatch.setattr(agent._pipeline, "run", observe)
    agent.run("warm", preplanned=[task], preset_queries={3: ["q3", "specific query"]})
    agent.run("normal", preplanned=[task])
    assert seen == [["q3", "specific query"], None]


def test_empty_plan_and_invalid_report_are_disclosed(monkeypatch):
    agent = _agent(monkeypatch, ["{}", "summary [T1-S1]", _report("T7-S9")])
    result = agent.run("fallback")
    assert result.planning_fallback and result.report_fallback == "invalid_report"
    assert (
        "原文摘录" in result.report_markdown
        and "short excerpt" in result.report_markdown
    )
    assert "T7-S9" not in result.report_markdown


def test_rejects_invalid_citations_and_model_links(monkeypatch):
    draft = {
        "insights": [
            {"text": "keep only this", "source_ids": ["T1-S1"]},
            {"text": "invented", "source_ids": ["T1-S1", "T1-S99"]},
            {"text": "link https://bad.test", "source_ids": ["T1-S1"]},
            {"text": "missing source", "source_ids": []},
        ]
    }
    agent = _agent(monkeypatch, [_plan(1), "task summary", json.dumps(draft)])
    result = agent.run("topic")
    assert (
        result.report_fallback == "partial_report" and "3 条" in result.report_markdown
    )
    assert "keep only this" in result.report_markdown
    assert all(
        s not in result.report_markdown
        for s in ("invented", "missing source", "bad.test", "T1-S99")
    )


def test_report_model_outage_retains_task_evidence(monkeypatch):
    agent = _agent(monkeypatch, [_plan(1), "finished task"])

    def outage(prompt):
        raise TimeoutError("simulated upstream outage")

    monkeypatch.setattr(agent.report_agent, "run", outage)
    result = agent.run("topic")
    assert result.report_fallback == "report_timeout"
    assert (
        "模型调用超时" in result.report_markdown and "[T1-S1]" in result.report_markdown
    )
    assert result.todo_items[0].summary == "finished task"


def test_fenced_single_task_array_is_not_mistaken_for_a_single_object(monkeypatch):
    text = "```json\n" + json.dumps([_task(1)]) + "\n```"
    agent = _agent(monkeypatch, [text, "summary", _report("T1-S1")])
    result = agent.run("topic")
    assert result.todo_items[0].query == "q1" and not result.planning_fallback
    assert result.report_fallback is None


def test_evidence_requires_text_and_web_url():
    text = "x" * 10000
    results = [
        {"url": "file:///C:/b", "content": "content"},
        {"url": "https://u:p@example.org", "content": "content"},
        {"url": "https://empty.org", "title": "only a title"},
        {"url": "https://example.org", "content": "snippet", "raw_content": text},
        {"url": "https://example.org", "content": "duplicate"},
    ]
    docs = collect_evidence(results, 4, True)
    assert len(docs) == 1 and docs[0]["id"] == "T4-S1"
    assert len(docs[0]["excerpt"]) == MAX_EXCERPT_CHARS
    assert collect_evidence(results, 4, False)[0]["excerpt"] == "snippet"


def test_stream_hides_split_markers_and_unclosed_thinking():
    text = 'A<think>private</think>B[TOOL_CALL:note:{"tags":["a"]}]C<think>tail'
    assert "".join(_visible_chunks(text, True)) == "ABC"


def test_planner_limits_tasks_and_preserves_original_note_ids():
    class Plan:
        def run(self, prompt):
            candidate = [
                _task(1),
                {"title": "no query"},
                _task(1),
                *[_task(i) for i in range(4, 10)],
            ]
            return json.dumps({"tasks": candidate})

        def clear_history(self):
            pass

    tasks = PlanningService(Plan(), Configuration()).plan_todo_list(
        SummaryState(research_topic="test")
    )
    assert [t.id for t in tasks] == [1, 4, 5, 6, 7]
