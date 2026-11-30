"""Offline regressions for benchmark pairing, evidence, failure handling and replay."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval import compare, parallel_probe, run_bench
from eval.judge import DIMENSIONS, JudgeService, evidence_text, valid_scores


def row(topic_id, seconds=10, score=3):
    return {
        "topic_id": topic_id,
        "topic": f"topic {topic_id}",
        "research_status": "ok",
        "report": "A report with evidence [T1-S1].",
        "e2e_seconds": seconds,
        "todo_items": [
            {
                "id": 1,
                "title": "goal",
                "intent": "why",
                "query": "query",
                "status": "completed",
                "sources": [
                    {
                        "id": "T1-S1",
                        "title": "source",
                        "url": "https://example.org",
                        "excerpt": "evidence text",
                    }
                ],
            }
        ],
        "metrics": {
            "tasks": [{"task_id": 1, "queries_expanded": ["query", "query 2"]}]
        },
        "judge": {"scores": {dimension: score for dimension in DIMENSIONS}},
    }


def doc(phase, *rows):
    return {
        "phase": phase,
        "judge_model": "judge",
        "research_model": "research",
        "rubric_version": "v1",
        "judge_endpoint_id": "local",
        "schema_version": 2,
        "topics": list(rows),
    }


@patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"})
class EvalTests(unittest.TestCase):
    def test_invalid_scores_retry_or_raise(self):
        responses = iter(
            [
                {"scores": {}, "rationale": {}},
                {
                    "scores": {k: 5 for k in DIMENSIONS},
                    "rationale": {k: "reason" for k in DIMENSIONS},
                },
            ]
        )

        class LLM:
            def invoke(self, messages, temperature):
                return json.dumps(next(responses))

        result = JudgeService(LLM()).judge("topic", "report", "excerpt")
        self.assertEqual(result["scores"]["depth"], 5)
        for bad in (True, 5.5, "2", 0, -1, 6):
            self.assertFalse(valid_scores({k: bad for k in DIMENSIONS}))
        responses = iter(["bad"] * 2)
        with self.assertRaises(ValueError):
            JudgeService(LLM()).judge("topic", "report", "excerpt")

    def test_evidence_retains_every_task(self):
        tasks = [
            {
                "sources": [
                    {
                        "id": str(i),
                        "url": "https://example.org",
                        "title": "T",
                        "excerpt": "x" * 9000,
                    }
                ]
            }
            for i in range(30)
        ]
        rendered = json.loads(evidence_text(tasks))
        self.assertEqual(len(rendered), 30)
        self.assertEqual(rendered[-1]["id"], "29")
        self.assertEqual(sum(len(s["excerpt"]) for s in rendered), 18000)
        with self.assertRaises(ValueError):
            evidence_text([{"sources_summary": "title and link only"}])

    def test_failed_and_partial_reports(self):
        r = row("one")
        self.assertEqual(run_bench.assess_research(r)[0], "ok")
        for changes, expected in [
            ({"planning_fallback": True}, "partial"),
            ({"metrics": {"search": {"failed_calls": 1}}}, "partial"),
            ({"expected_queries_per_task": 3}, "partial"),
            ({"report_fallback": "invalid_report"}, "partial"),
            ({"report": "报告生成失败，请检查输入。"}, "failed"),
            ({"todo_items": [{"status": "failed"}]}, "failed"),
            ({"todo_items": [{"status": "completed", "sources": []}]}, "partial"),
        ]:
            with self.subTest(changes=changes):
                self.assertEqual(
                    run_bench.assess_research({**r, **changes})[0], expected
                )

    def test_comparison_matches_topics_and_excludes_bad_scores(self):
        b = doc("before", row("1", 10, 2), row("2", 20), row("3", 1000))
        a = doc("after_nocache", row("2", 40), row("1", 30, 4))
        a["topics"][0]["judge"]["scores"]["fidelity"] = 6
        a["topics"].append(
            {"topic_id": "3", "topic": "topic 3", "research_status": "partial"}
        )
        a["requested_topics"] = ["1", "2", "3", "4"]
        text = compare.compare(b, a)
        self.assertIn("4 个主题，其中 2 对有效研究结果进入运行指标，1 对进入评分", text)
        self.assertIn("| 平均端到端耗时（秒） | 15.00 | 35.00 |", text)
        self.assertIn("| 五维均分 | 2.00 | 4.00 | +2.00 |", text)
        self.assertIn("| 4 | 未运行 | 未运行 | 否 |", text)
        a["judge_model"] = "different"
        self.assertNotIn("五维均分", compare.compare(b, a))
        a["research_model"] = "different"
        with self.assertRaises(ValueError):
            compare.compare(b, a)

    def test_workload_replay_requires_exact_source(self):
        source = doc("after", row("one"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cold.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            topics = [{"id": "one", "topic": "topic one"}]
            plans = run_bench._load_plans(path, topics, exact=True)
            self.assertEqual(plans["one"][1], {1: ["query", "query 2"]})
            self.assertFalse(run_bench._load_plans(path, topics, exact=False)["one"][1])
            with self.assertRaises(ValueError):
                run_bench._load_plans(
                    path, [{"id": "missing", "topic": "topic"}], exact=True
                )
        warm = copy.deepcopy(source)
        warm.update(phase="after_warm", source_sha256="abc")
        self.assertIn("有效配对 1", compare.warm_comparison(source, warm, "abc"))
        warm["topics"][0]["metrics"]["tasks"][0]["queries_expanded"] = ["other"]
        with self.assertRaises(ValueError):
            compare.warm_comparison(source, warm, "abc")

    def test_usage_totals_require_complete_measurements_in_both_arms(self):
        left = doc("before", row("a"), row("b"))
        right = doc("after_nocache", row("a"), row("b"))
        for record in left["topics"] + right["topics"]:
            record["metrics"]["llm_usage"] = {
                "started_calls": 2,
                "completed_calls": 2,
                "covered_calls": 2,
                "failed_calls": 0,
                "input_tokens": 103,
                "output_tokens": 21,
                "complete": True,
            }
        right_usage = right["topics"][1]["metrics"]["llm_usage"]
        right_usage["output_tokens"] = 0
        text = compare.compare(left, right)
        self.assertIn("实际输入 token | 206 | 206 |", text)
        self.assertIn("实际输出 token | 42 | 21 |", text)
        self.assertIn("总调用） | 4/4 | 4/4 |", text)
        right_usage.update(
            covered_calls=1, completed_calls=1, failed_calls=1, complete=False
        )
        text = compare.compare(left, right)
        self.assertIn("总调用） | 4/4 | 3/4 |", text)
        self.assertIn("实际输入 token | 缺失 | 缺失 |", text)
        self.assertIn("实际输出 token | 缺失 | 缺失 |", text)
        right["topics"][1]["metrics"].pop("llm_usage")
        self.assertIn("总调用） | 4/4 | 缺失 |", compare.compare(left, right))

    def test_no_speedup_when_a_probe_fails(self):
        def search(q, config, loops):
            if q == "error":
                raise RuntimeError("unavailable")
            return {"results": [{}] if q == "good" else []}, [], None, "tavily"

        serial = parallel_probe.measure(["good", "empty", "error"], None, 1, search)
        self.assertEqual(serial["failed_query_indices"], [1, 2])
        self.assertIsNone(
            parallel_probe.summarize([{"serial": serial, "parallel": serial}], "tavily")
        )
        ok = {
            "failed_query_indices": [],
            "resolved_backends": ["tavily"],
            "wall_seconds": 4,
        }
        pair = {"serial": ok, "parallel": {**ok, "wall_seconds": 2}}
        self.assertEqual(
            parallel_probe.summarize([pair], "tavily")["median_paired_speedup"], 2
        )
        self.assertIsNone(parallel_probe.summarize([pair], "duckduckgo"))

    def test_runner_replays_through_production_agent(self):
        from agent import DeepResearchAgent
        from config import Configuration
        from tests.test_runtime_agent import _llm

        config = Configuration(
            enable_notes=False,
            semantic_cache=False,
            expansion_queries=2,
            parallel_tasks=False,
            parallel_subqueries=False,
        )
        draft = {
            section: [{"text": "Observed fact.", "source_ids": ["T1-S1"]}]
            for section in ("background", "insights", "evidence", "risks")
        }
        llm = _llm("summary [T1-S1]", json.dumps(draft))
        source = {
            "url": "https://example.org",
            "title": "source",
            "content": "observed excerpt",
        }
        tasks = row("id")["todo_items"]
        with (
            patch.object(DeepResearchAgent, "_init_llm", return_value=llm),
            patch(
                "services.pipeline.dispatch_search",
                return_value=({"results": [source]}, [], None, "test"),
            ) as search,
        ):
            record = run_bench.run_topic(
                {"id": "id", "topic": "test", "level": "easy"},
                config,
                plan=(tasks, {1: ["query", "extra query"]}),
            )
        self.assertEqual(search.call_count, 2)
        self.assertEqual(record["research_status"], "ok")
        usage = record["metrics"]["llm_usage"]
        self.assertEqual((usage["started_calls"], usage["covered_calls"]), (2, 0))
        self.assertIsNone(usage["input_tokens"])
        self.assertEqual(
            record["metrics"]["tasks"][0]["queries_expanded"], ["query", "extra query"]
        )
        self.assertIn("observed excerpt", evidence_text(record["todo_items"]))

    def test_runner_checkpoints_failures_without_network(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "before.json"
            args = [
                "bench",
                "--phase",
                "before",
                "--topics",
                "1",
                "--skip-judge",
                "--out",
                str(out),
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(run_bench, "run_topic", side_effect=TimeoutError),
            ):
                with self.assertRaises(SystemExit) as err:
                    run_bench.main()
            self.assertEqual(err.exception.code, 1)
            snapshot = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(snapshot["settings"]["query_expansion"])
            self.assertFalse(snapshot["settings"]["adaptive_research"])
            self.assertEqual(snapshot["settings"]["max_web_research_loops"], 1)
            self.assertIsNone(snapshot["judge_model"])
            self.assertEqual(snapshot["topics"][0]["research_status"], "failed")
            self.assertEqual(snapshot["topics"][0]["status_reason"], "TimeoutError")
            self.assertNotIn("llm_api_key", snapshot["settings"])

    def test_complete_cold_and_warm_cli_roundtrip(self):
        topic_id = "topic-01-easy"

        def stub(topic, config, *, plan):
            self.assertEqual(config.research_mode, "standard")
            record = row(topic_id)
            record.update(topic=topic["topic"], level=topic["level"], judge=None)
            if config.semantic_cache and plan is not None:
                if not plan[1]:
                    Path(config.cache_path).write_text("{}", encoding="utf-8")
                else:
                    self.assertEqual(plan[1][1], ["query", "query 2"])
            return record

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before, cold, warm, report = (
                root / name for name in ("b.json", "c.json", "w.json", "out.md")
            )
            for phase, out, extra in [
                ("before", before, []),
                ("after", cold, ["--plan-from", str(before)]),
                ("after_warm", warm, ["--replay", str(cold)]),
            ]:
                args = [
                    "bench",
                    "--phase",
                    phase,
                    "--topics",
                    "1",
                    "--skip-judge",
                    "--out",
                    str(out),
                    *extra,
                ]
                with (
                    patch.dict(os.environ, {"RESEARCH_MODE": "brief"}),
                    patch.object(sys, "argv", args),
                    patch.object(run_bench, "run_topic", side_effect=stub),
                ):
                    run_bench.main()
            args = [
                "compare",
                "--before",
                str(before),
                "--after",
                str(cold),
                "--after-warm",
                str(warm),
                "--out",
                str(report),
            ]
            with patch.object(sys, "argv", args):
                compare.main()
            self.assertIn("有效配对 1", report.read_text(encoding="utf-8"))

            cold.with_suffix(".cache.json").write_text("changed", encoding="utf-8")
            args = [
                "bench",
                "--phase",
                "after_warm",
                "--skip-judge",
                "--replay",
                str(cold),
                "--out",
                str(root / "retry.json"),
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(run_bench, "run_topic") as research,
            ):
                with self.assertRaises(SystemExit):
                    run_bench.main()
                research.assert_not_called()


if __name__ == "__main__":
    unittest.main()
