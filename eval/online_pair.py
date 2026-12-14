"""Run one paid, paired Tavily experiment using one fresh shared plan per topic."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from agent import DeepResearchAgent
from config import Configuration
from eval import run_bench as bench
from eval.judge import RUBRICS, evidence_text

ARMS = {
    "before": {**bench.BASELINE, "report_evidence_mode": "prefix"},
    "after": {
        **bench.PHASE_OVERRIDES["after_nocache"],
        "report_evidence_mode": "focused",
    },
}
FIELDS = ("id", "title", "intent", "query")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(*args) -> None:
    sys.stdout.write(" ".join(map(str, [_now(), *args])) + "\n")
    sys.stdout.flush()


def make_plan(topic: dict, config: Configuration) -> dict:
    """Run the production planner once, saving timing and observed usage separately."""
    agent = DeepResearchAgent(config)
    start = time.perf_counter()
    with agent._run_scope(topic["topic"]) as state:
        agent._plan(state)
        elapsed = time.perf_counter() - start
        tasks = [
            {k: getattr(t, k) for k in (*FIELDS, "planned_queries")}
            for t in state.todo_items
        ]
    return {
        "topic": topic["topic"],
        "tasks": tasks,
        "fallback": state.planning_fallback,
        "seconds": round(elapsed, 3),
        "usage": agent.llm.usage_summary(),
        "finished": _now(),
    }


def _arm(topic, plan, config):
    queries = (
        {task["id"]: task["planned_queries"] for task in plan["tasks"]}
        if config.query_expansion
        else {}
    )
    started = _now()
    row = bench.run_topic(topic, config, plan=(plan["tasks"], queries))
    row["started"] = started
    row["finished"] = _now()
    row["seconds_with_plan"] = round(row["e2e_seconds"] + plan["seconds"], 3)
    return row


def _pair(folder: Path, topic: dict, order: list[str], configs: dict) -> None:
    key = topic["id"]
    path = folder / f"{key}.plan.json"
    if not path.exists():
        _log(key, "planning")
        plan = make_plan(topic, configs["after"])
        bench._save(path, plan)
    plan = bench._read(path)
    if (
        plan["fallback"]
        or not 3 <= len(plan["tasks"]) <= 5
        or plan["topic"] != topic["topic"]
        or any(
            len(t["planned_queries"]) != 3 or t["planned_queries"][0] != t["query"]
            for t in plan["tasks"]
        )
    ):
        raise ValueError("no valid shared plan")
    _log(key, "planned", len(plan["tasks"]), plan["seconds"], plan["usage"]["complete"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for arm in order:
        target = folder / f"{key}.{arm}.json"
        if not target.exists():
            _log(key, arm, "research")
            row = _arm(topic, plan, configs[arm])
            row["plan_sha256"] = digest
            bench._save(target, row)
        row = bench._read(target)
        if row["plan_sha256"] != digest:
            raise ValueError("plan changed")
        _log(
            key,
            arm,
            row["research_status"],
            row["seconds_with_plan"],
            row["metrics"]["search"]["real_calls"],
            row["metrics"]["llm_usage"]["complete"],
        )
        if (
            row["metrics"]["search"]["real_calls"]
            == row["metrics"]["search"]["failed_calls"]
        ):
            raise RuntimeError("search service unavailable")


def _judge_pair(folder: Path, topic: dict, order: list[str], configs: dict) -> None:
    # All research has finished before judging. No arm labels enter the prompt.
    key = topic["id"]
    for arm in reversed(order):
        target = folder / f"{key}.{arm}.json"
        if not target.exists():
            continue
        row = bench._read(target)
        if row["research_status"] != "ok" or row.get("judge"):
            continue
        _log(key, arm, "judging")
        _, judge = bench._init_judge(configs[arm])
        start = time.perf_counter()
        bench._score(row, judge, "full")
        row["judge_seconds"] = round(time.perf_counter() - start, 3)
        row["judge_usage"] = judge._llm.usage_summary()
        bench._save(target, row)
        _log(key, arm, row.get("judge_error") or row["judge"]["scores"])


def review_partials(folder: Path, config: Configuration) -> None:
    """Score delivered partial drafts separately, without changing their status."""
    design = bench._read(folder / "design.json")
    model, _ = bench._init_judge(config)
    if (
        design["judge_rubric"] != RUBRICS["full"]
        or design["judge_model"] != model
        or design["endpoint_id"] != bench._endpoint_id(config)
    ):
        raise ValueError("judge configuration changed")
    for topic in design["topics"]:
        key = topic["id"]
        for arm in ARMS:
            path = folder / f"{key}.{arm}.json"
            target = folder / f"{key}.{arm}.review.json"
            row = bench._read(path)
            if (
                target.exists()
                or row.get("judge")
                or row.get("report_fallback") != "partial_report"
                or row.get("research_status") != "partial"
                or not row.get("report")
                or any(t["status"] != "completed" for t in row["todo_items"])
            ):
                continue
            _log(key, arm, "judging delivered partial")
            _, judge = bench._init_judge(config)
            started = time.perf_counter()
            result = judge.judge(
                row["topic"],
                row["report"],
                evidence_text(row["todo_items"], row["report"], mode="full"),
            )
            bench._save(
                target,
                {
                    "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "judge_model": model,
                    "judge_rubric": RUBRICS["full"],
                    "judge": result,
                    "judge_usage": judge._llm.usage_summary(),
                    "judge_seconds": round(time.perf_counter() - started, 3),
                    "finished": _now(),
                },
            )
            _log(key, arm, result["scores"])


def main() -> None:
    """Checkpoint each plan and arm. Refuse to reuse a different experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--topics", default="all")
    parser.add_argument(
        "--review-partials",
        action="store_true",
        help="Only judge previously delivered partial drafts",
    )
    parser.add_argument("--workers", default=1, type=int, choices=range(1, 5))
    args = parser.parse_args()
    logging.disable(logging.ERROR)
    base = Configuration.from_env(
        overrides={
            "enable_notes": False,
            "llm_stream_usage": True,
            "search_api": "tavily",
            "max_parallel_tasks": 4,
            # Historical before/after protocol. New factors are isolated in eval.ablation.
            "compact_summary": False,
            "summary_table_headers": False,
            "grounded_report": False,
            "protect_writer_numbers": False,
        }
    )
    if args.review_partials:
        review_partials(args.out, base)
        return
    if not os.environ.get("TAVILY_API_KEY"):
        parser.error("missing Tavily credentials")
    configs = {k: base.model_copy(update=v) for k, v in ARMS.items()}
    topics = bench.select_topics(
        bench._read(bench.EVAL_ROOT / "topics.json")["topics"], args.topics, 0
    )
    orders = {
        t["id"]: list(ARMS)[:: (1 if i % 2 == 0 else -1)] for i, t in enumerate(topics)
    }
    design = {
        "topics": topics,
        "orders": orders,
        "arms": ARMS,
        "topic_workers": args.workers,
        "research_model": base.resolved_model(),
        "judge_model": bench._init_judge(base)[0],
        "judge_rubric": RUBRICS["full"],
        "endpoint_id": bench._endpoint_id(base),
        "backend": base.search_api.value,
        "fetch_full_page": base.fetch_full_page,
        "max_parallel_tasks": base.max_parallel_tasks,
        "llm_stream_usage": base.llm_stream_usage,
        "enable_notes": base.enable_notes,
        "code_sha256": bench._code_digest(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "design.json"
    if path.exists():
        if bench._read(path) != design:
            parser.error("settings or code changed, choose a fresh output directory")
    elif any(args.out.iterdir()):
        parser.error("choose an empty output directory")
    else:
        bench._save(path, design)
    failed = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            (t, pool.submit(_pair, args.out, t, orders[t["id"]], configs))
            for t in topics
        ]
        for topic, job in jobs:
            if job.exception() is not None:
                err = job.exception()
                _log(
                    topic["id"],
                    "error",
                    type(err).__name__,
                    getattr(err, "status_code", ""),
                )
                failed = True
        list(
            pool.map(
                lambda t: _judge_pair(args.out, t, orders[t["id"]], configs), topics
            )
        )
    if failed or any(
        not bench._read(args.out / f"{t['id']}.{arm}.json").get("judge")
        for t in topics
        for arm in ARMS
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
