"""Exercise the paid experiment runner with local provider doubles only."""

import hashlib
import json
import logging
import sys

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from config import Configuration
from eval import online_pair as runner
from eval.judge import DIMENSIONS, RUBRICS
from runtime.llm import ResearchLLM
from services import pipeline
from tests.test_research_workflow import _report, _task

QUERIES = {i: [f"q{i}", f"data{i}", f"compare{i}"] for i in (1, 2, 3)}
TOPIC = "topic-01-easy"
EXCERPT = "body " * 240 + "end-of-snapshot"


def _usage(tokens):
    return {"input_tokens": tokens, "output_tokens": 2, "total_tokens": tokens + 2}


@pytest.fixture
def providers(monkeypatch, tmp_path):
    """Keep the production graph, usage counters, concurrency and checkpoint I/O."""
    events = []

    class Client:
        fail_next_judge = False

        def stream(self, messages):
            system = messages[0].content
            if "研究规划" in system:
                events.append("plan")
                tasks = [{**_task(i), "queries": q} for i, q in QUERIES.items()]
                text, tokens = json.dumps({"tasks": tasks}), 11
            elif "任务总结专家" in system:
                events.append("summary")
                text, tokens = "Summary", 20
            else:
                assert "报告撰写" in system
                events.append("report")
                text, tokens = _report("T1-S1"), 30
            yield AIMessageChunk(content=text, usage_metadata=_usage(tokens))

        def invoke(self, messages):
            prompt = messages[-1].content
            events.append(("judge", prompt.count(EXCERPT)))
            if self.fail_next_judge:
                self.fail_next_judge = False
                raise TimeoutError("simulated interruption")
            scores = dict.fromkeys(DIMENSIONS, 4)
            review = {"scores": scores, "rationale": dict.fromkeys(scores, "OK")}
            return AIMessage(content=json.dumps(review), usage_metadata=_usage(70))

    def search(query, config, loop_count):
        assert loop_count == 0 and not config.semantic_cache
        events.append((config.report_evidence_mode, query))
        source = {"url": f"https://example.test/{query}", "content": EXCERPT}
        return {"results": [source]}, [], None, "tavily"

    client = Client()
    monkeypatch.setattr(ResearchLLM, "_build_client", lambda *_: client)
    monkeypatch.setattr(pipeline, "dispatch_search", search)
    monkeypatch.setattr(
        Configuration, "from_env", lambda overrides: Configuration(**overrides)
    )
    monkeypatch.setenv("TAVILY_API_KEY", "offline-placeholder")
    monkeypatch.setattr(logging, "disable", lambda *_: None)
    monkeypatch.setattr(runner.bench, "_code_digest", lambda: "test-code")
    monkeypatch.setattr(
        sys, "argv", ["runner", "--out", str(tmp_path), "--topics", "1"]
    )
    return client, events


def test_fixed_queries_separate_usage_and_full_judging(providers, tmp_path):
    _, events = providers
    runner.main()
    design = runner.bench._read(tmp_path / "design.json")
    assert design["judge_rubric"] == RUBRICS["full"]
    assert events[0] == "plan" and events.count("plan") == 1
    # Judge in reverse order, after research. Even the end of each long
    # source must be visible, including those absent from the report.
    assert events[-2:] == [("judge", 9), ("judge", 3)]
    plan_path = tmp_path / f"{TOPIC}.plan.json"
    plan = runner.bench._read(plan_path)
    assert plan["usage"]["input_tokens"] == 11
    assert plan["usage"]["complete"] and plan["usage"]["covered_calls"] == 1
    for arm, mode, n in [("before", "prefix", 1), ("after", "focused", 3)]:
        record = runner.bench._read(tmp_path / f"{TOPIC}.{arm}.json")
        assert (
            record["plan_sha256"] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
        )
        assert record["seconds_with_plan"] == round(
            record["e2e_seconds"] + plan["seconds"], 3
        )
        metrics = record["metrics"]
        assert metrics["report_evidence_mode"] == mode
        assert metrics["search"]["real_calls"] == 3 * n
        assert [t["queries_expanded"] for t in metrics["tasks"]] == [
            queries[:n] for queries in QUERIES.values()
        ]
        for q in QUERIES.values():
            assert all(events.count((mode, query)) == 1 for query in q[:n])
        usage = metrics["llm_usage"]
        assert usage["complete"] and usage["covered_calls"] == 4
        assert usage["input_tokens"] == 3 * 20 + 30
        assert record["judge_usage"]["input_tokens"] == 70
        assert record["judge_usage"]["covered_calls"] == 1


def test_resume_retries_only_the_failed_judge_and_guards_design(providers, tmp_path):
    client, events = providers
    client.fail_next_judge = True
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 1
    path = tmp_path / f"{TOPIC}.after.json"
    assert runner.bench._read(path)["judge_error"] == "TimeoutError"
    events.clear()
    runner.main()
    assert events == [("judge", 9)]
    assert "judge_error" not in runner.bench._read(path)
    events.clear()
    runner.main()
    assert not events
    sys.argv.extend(["--workers", "2"])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2 and not events


def test_invalid_plan_blocks_both_arms(providers, tmp_path):
    _, events = providers
    path = tmp_path / f"{TOPIC}.plan.json"
    runner.bench._save(path, {"fallback": True, "tasks": []})
    with pytest.raises(ValueError, match="no valid shared plan"):
        runner._pair(tmp_path, {"id": TOPIC}, list(runner.ARMS), {})
    assert not events


def test_paired_summary_counts_shared_plan_once_and_separates_judges(
    providers, tmp_path
):
    from eval.online_summary import summarize

    runner.main()
    rows, summary = summarize(tmp_path)
    assert summary["included"] == summary["metered"] == summary["scored"] == [TOPIC]
    assert summary["plan_tokens"] == 13
    assert summary["run_tokens"] == 2 * (3 * 22 + 32)
    assert summary["judge_tokens"] == 2 * 72
    assert summary["before"]["tokens"] == summary["after"]["tokens"] == 111
    assert summary["before"]["score"] == summary["after"]["score"] == 4
    assert [r["search_calls"] for r in rows] == [3, 9]
    for r in rows:
        assert r["e2e_seconds"] == round(r["plan_seconds"] + r["run_seconds"], 3)


def test_summary_excludes_unmetered_or_unscored_pairs_without_changing_timings(
    providers, tmp_path
):
    from eval.online_summary import summarize

    runner.main()
    path = tmp_path / f"{TOPIC}.after.json"
    row = runner.bench._read(path)
    row["metrics"]["llm_usage"]["complete"] = False
    row["judge"] = None
    runner.bench._save(path, row)
    _, summary = summarize(tmp_path)
    assert summary["included"] == [TOPIC]
    assert not summary["scored"] and not summary["metered"]
    assert summary["run_tokens"] is None
    assert "tokens" not in summary["before"] and "score" not in summary["after"]
    row["metrics"]["tasks"][0]["queries_expanded"] = ["wrong"]
    runner.bench._save(path, row)
    assert not summarize(tmp_path)[1]["included"]
    row["plan_sha256"] = "modified"
    runner.bench._save(path, row)
    with pytest.raises(ValueError, match="plan mismatch"):
        summarize(tmp_path)


def test_supplement_does_not_replace_the_original_or_promote_a_partial(
    providers, tmp_path
):
    from eval.online_summary import summarize

    _, events = providers
    runner.main()
    path = tmp_path / f"{TOPIC}.before.json"
    row = runner.bench._read(path)
    row.update(research_status="partial", report_fallback="partial_report", judge=None)
    row.pop("judge_usage")
    runner.bench._save(path, row)
    original = path.read_bytes()
    events.clear()
    sys.argv.append("--review-partials")
    runner.main()
    runner.main()
    assert events == [("judge", 3)]
    assert path.read_bytes() == original
    assert summarize(tmp_path)[1]["included"] == []
    rows, summary = summarize(tmp_path, include_partial=True)
    assert not rows[0]["research_ok"] and rows[0]["delivered"]
    assert summary["scored"] == [TOPIC] and summary["judge_calls"] == 2
    row["report"] = "modified"
    runner.bench._save(path, row)
    with pytest.raises(ValueError, match="mismatched supplemental review"):
        summarize(tmp_path)
