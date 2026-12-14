"""Run a benchmark phase with a fixed model and checkpoint one record per topic."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_ROOT.parent / "src"))

from eval.judge import (  # noqa: E402
    DIMENSIONS,
    RUBRICS,
    JudgeService,
    evidence_text,
)

logger = logging.getLogger(__name__)
RUBRIC_VERSION = RUBRICS["focused"]  # Compatibility with archived runner scripts.
RESULTS_DIR = EVAL_ROOT / "results"
BASELINE = {
    "research_mode": "standard",
    "adaptive_research": False,
    "max_web_research_loops": 1,
    "parallel_tasks": False,
    "parallel_subqueries": False,
    "query_expansion": False,
    "expansion_queries": 1,
    "rerank_top_k": 0,
    "rerank_mode": "none",
    "semantic_cache": False,
}
OPTIMIZED = {
    "research_mode": "standard",
    "adaptive_research": False,
    "max_web_research_loops": 1,
    "parallel_tasks": True,
    "parallel_subqueries": True,
    "query_expansion": True,
    "expansion_queries": 3,
    "rerank_top_k": 6,
    "rerank_mode": "lexical",
    "semantic_cache": True,
}
PHASE_OVERRIDES = {
    "before": BASELINE,
    "after": OPTIMIZED,
    "after_nocache": {**OPTIMIZED, "semantic_cache": False},
    "after_warm": OPTIMIZED,
}


def _save(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def select_topics(topics: list[dict], selection: str, cap: int) -> list[dict]:
    """Select IDs or inclusive numbered ranges once, in dataset order."""
    if cap < 0:
        raise ValueError("--max-topics must be nonnegative")
    if selection != "all":
        wanted = set()
        for spec in selection.split(","):
            bounds = [int(v) for v in spec.strip().split("-")]
            if len(bounds) > 2 or min(bounds) < 1 or bounds[-1] < bounds[0]:
                raise ValueError(f"invalid topic range {spec!r}")
            wanted.update(range(bounds[0], bounds[-1] + 1))
        indices = {int(t["id"].split("-")[1]) for t in topics}
        if wanted - indices:
            raise ValueError(f"unknown topic numbers {sorted(wanted - indices)}")
        topics = [t for t in topics if int(t["id"].split("-")[1]) in wanted]
    return topics[:cap] if cap else topics


def _init_judge(config):
    from runtime.llm import ResearchLLM

    model = os.getenv("JUDGE_MODEL_ID", "").strip() or config.resolved_model()
    base_url, api_key = config.llm_base_url, config.llm_api_key
    provider = config.llm_provider.strip().lower()
    if provider == "ollama":
        base_url = config.sanitized_ollama_url()
        api_key = api_key or "ollama"
    elif provider == "lmstudio":
        base_url = config.lmstudio_base_url
        api_key = api_key or "lm-studio"
    llm = ResearchLLM(temperature=0, model=model, base_url=base_url, api_key=api_key)
    return model, JudgeService(llm)


def _endpoint_id(config) -> str:
    base_url = (
        config.llm_base_url
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("OPENAI_BASE_URL")
        or "default"
    )
    provider = config.llm_provider.strip().lower()
    if provider == "ollama":
        base_url = config.sanitized_ollama_url()
    elif provider == "lmstudio":
        base_url = config.lmstudio_base_url
    return hashlib.sha256(base_url.rstrip("/").encode()).hexdigest()


def _code_digest() -> str:
    digest = hashlib.sha256()
    for folder in (EVAL_ROOT.parent / "src", EVAL_ROOT):
        for path in sorted(folder.rglob("*.py")):
            digest.update(path.relative_to(EVAL_ROOT.parent).as_posix().encode())
            digest.update(path.read_text(encoding="utf-8-sig").encode())
    return digest.hexdigest()


def assess_research(record: dict) -> tuple[str, str]:
    """Separate unusable reports and degraded workflows from complete runs."""
    report = (record.get("report") or "").strip()
    tasks = record.get("todo_items") or []
    if not report or report.startswith("报告生成失败") or not tasks:
        return "failed", "empty report, error placeholder, or missing plan"
    if not any(t.get("status") == "completed" for t in tasks):
        return "failed", "no completed task"
    if record.get("report_fallback"):
        return "partial", f"report fallback: {record['report_fallback']}"
    if record.get("planning_fallback"):
        return "partial", "planner used its fallback"
    if any(t.get("status") != "completed" for t in tasks):
        return "partial", "one or more tasks did not complete"
    metrics = record.get("metrics") or {}
    if (metrics.get("search") or {}).get("failed_calls", 0):
        return "partial", "one or more search dispatches failed"
    expected = record.get("expected_queries_per_task")
    if expected and any(
        len(t.get("queries_expanded", [])) < expected for t in metrics.get("tasks", [])
    ):
        return "partial", "one or more tasks issued fewer queries than configured"
    if any(
        not any(s.get("url") and s.get("excerpt") for s in t.get("sources", []))
        for t in tasks
    ):
        return "partial", "one or more tasks have no retained source excerpt"
    return "ok", ""


def _score(record: dict, judge: JudgeService, mode: str = "focused") -> None:
    record["judge"] = None
    record.pop("judge_error", None)
    if record.get("research_status") != "ok":
        return
    try:
        record["judge"] = judge.judge(
            record["topic"],
            record["report"],
            evidence_text(record["todo_items"], record["report"], mode=mode),
        )
    except Exception as exc:
        # The paid research result stays usable for rejudging after a judge outage.
        record["judge_error"] = type(exc).__name__
        logger.warning(
            "Judge unavailable for %s (%s)", record["topic_id"], type(exc).__name__
        )


def _load_plans(path: Path, topics: list[dict], *, exact: bool) -> dict:
    doc = _read(path)
    if exact and doc.get("phase") != "after":
        raise ValueError("warm replay requires a cold 'after' phase JSON")
    source = {t["topic_id"]: t for t in doc["topics"]}
    plans = {}
    for t in topics:
        prior = source.get(t["id"])
        if (
            not prior
            or prior.get("topic") != t["topic"]
            or prior.get("research_status") != "ok"
        ):
            raise ValueError(
                f"{t['id']} has no matching complete source record in {path}"
            )
        tasks = prior["todo_items"]
        expansions = {
            row["task_id"]: row["queries_expanded"] for row in prior["metrics"]["tasks"]
        }
        if exact and (
            set(expansions) != {item["id"] for item in tasks}
            or not all(expansions.values())
        ):
            raise ValueError(f"{t['id']} has incomplete query replay data")
        plans[t["id"]] = (tasks, expansions if exact else {})
    return plans


def run_topic(topic: dict, config, *, plan=None) -> dict:
    """Run the production synchronous entry point and retain its evidence."""
    from agent import DeepResearchAgent
    from models import TodoItem

    agent = DeepResearchAgent(config=config)
    tasks = None
    expansions = None
    if plan is not None:
        items, expansions = plan
        tasks = [
            TodoItem(**{k: item[k] for k in ("id", "title", "query", "intent")})
            for item in items
        ]
    start = time.monotonic()
    result = agent.run(topic["topic"], preplanned=tasks, preset_queries=expansions)
    elapsed = time.monotonic() - start
    record = {
        "topic_id": topic["id"],
        "topic": topic["topic"],
        "level": topic["level"],
        "report": result.report_markdown,
        "planning_fallback": result.planning_fallback,
        "report_fallback": result.report_fallback,
        "expected_queries_per_task": config.expansion_queries
        if config.query_expansion
        else 1,
        "todo_items": [
            {
                k: getattr(task, k)
                for k in (
                    "id",
                    "title",
                    "intent",
                    "query",
                    "status",
                    "summary",
                    "notices",
                    "sources_summary",
                    "sources",
                )
            }
            for task in result.todo_items
        ],
        "metrics": result.telemetry,
        "e2e_seconds": round(elapsed, 3),
        "judge": None,
    }
    record["research_status"], record["status_reason"] = assess_research(record)
    return record


def _rejudge(path: Path, out: Path, config, mode: str = "focused") -> None:
    doc = _read(path)
    if doc.get("schema_version") != 2:
        raise ValueError(
            "rejudging needs v2 source excerpts and run status; rerun legacy reports"
        )
    model, judge = _init_judge(config)
    doc.update(
        judge_model=model,
        judge_endpoint_id=_endpoint_id(config),
        rubric_version=RUBRICS[mode],
        judge_evidence=mode,
        rejudged_at=datetime.now(timezone.utc).isoformat(),
    )
    for record in doc["topics"]:
        _score(record, judge, mode)
    _save(out, doc)
    if any(t.get("judge_error") for t in doc["topics"]):
        raise SystemExit(1)


def main() -> None:
    """Write a phase JSON, keeping failures visible and preserving prior artifacts."""
    from config import Configuration

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--phase", choices=PHASE_OVERRIDES)
    mode.add_argument("--rejudge", type=Path)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument(
        "--replay", type=Path, help="exact cold phase query workload for after_warm"
    )
    replay.add_argument(
        "--plan-from",
        type=Path,
        help="fix tasks from a prior phase, run phase-specific expansion",
    )
    parser.add_argument("--topics", default="all", help="1-2,4 or all")
    parser.add_argument("--max-topics", type=int, default=0)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--judge-evidence", choices=RUBRICS, default="focused")
    parser.add_argument(
        "--cache-clear",
        action="store_true",
        help="reset the selected cold experiment cache",
    )
    parser.add_argument("--cache-file", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s %(message)s"
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.out or (RESULTS_DIR / f"{args.phase or 'rejudged'}_{stamp}.json")
    if out.exists():
        parser.error(f"output already exists; select a new path: {out}")
    if args.rejudge:
        _rejudge(args.rejudge, out, Configuration.from_env(), args.judge_evidence)
        return

    if bool(args.replay) != (args.phase == "after_warm"):
        parser.error("--replay is required for after_warm and reserved for that phase")
    if args.cache_clear and args.phase != "after":
        parser.error("--cache-clear only applies to a cold after run")
    cache_file = args.cache_file or (args.replay or out).with_suffix(".cache.json")
    if cache_file.resolve() in {
        p.resolve() for p in [out, args.replay, args.plan_from] if p
    }:
        parser.error("the experiment cache must have its own file")
    if args.phase == "after" and cache_file.exists() and not args.cache_clear:
        parser.error(
            "cold phase requires an empty cache; use a new --cache-file or --cache-clear"
        )
    if args.replay and not cache_file.is_file():
        parser.error("could not find the cold experiment cache; specify --cache-file")
    if args.replay and hashlib.sha256(cache_file.read_bytes()).hexdigest() != _read(
        args.replay
    ).get("cache_sha256"):
        parser.error(
            "warm replay requires the unchanged cache snapshot from the cold run"
        )

    topics = select_topics(
        _read(EVAL_ROOT / "topics.json")["topics"], args.topics, args.max_topics
    )
    source = args.replay or args.plan_from
    plans = _load_plans(source, topics, exact=bool(args.replay)) if source else {}
    config = Configuration.from_env(
        overrides={
            **PHASE_OVERRIDES[args.phase],
            "cache_path": str(cache_file),
            "enable_notes": False,
        }
    )
    if args.cache_clear:
        cache_file.unlink(missing_ok=True)
    judge_model, judge = (None, None) if args.skip_judge else _init_judge(config)
    doc: dict[str, Any] = {
        "schema_version": 2,
        "phase": args.phase,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "code_sha256": _code_digest(),
        "research_model": config.resolved_model(),
        "judge_model": judge_model,
        "llm_provider": config.llm_provider,
        "research_endpoint_id": _endpoint_id(config),
        "judge_endpoint_id": _endpoint_id(config) if judge else None,
        "rubric_version": RUBRICS[args.judge_evidence],
        "judge_evidence": args.judge_evidence,
        "dimensions": list(DIMENSIONS),
        "search_backend": config.search_api.value,
        "requested_topics": [t["id"] for t in topics],
        "settings": {
            k: v
            for k, v in config.model_dump().items()
            if k
            in {
                *BASELINE,
                "max_parallel_tasks",
                "max_parallel_searches",
                "fetch_full_page",
                "enable_notes",
                "cache_ttl_hours",
                "strip_thinking_tokens",
                "llm_stream_usage",
                "report_evidence_mode",
                "compact_summary",
                "summary_table_headers",
                "grounded_report",
                "protect_writer_numbers",
            }
        },
        "plan_mode": "exact_queries"
        if args.replay
        else "fixed_tasks"
        if args.plan_from
        else "generated",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()
        if source
        else None,
        "topics": [],
    }
    for topic in topics:
        try:
            record = run_topic(topic, config, plan=plans.get(topic["id"]))
        except Exception as exc:
            logger.warning(
                "Research failed for %s (%s)", topic["id"], type(exc).__name__
            )
            record = {
                "topic_id": topic["id"],
                "topic": topic["topic"],
                "level": topic["level"],
                "research_status": "failed",
                "status_reason": type(exc).__name__,
                "judge": None,
            }
        if judge is not None:
            _score(record, judge, args.judge_evidence)
        doc["topics"].append(record)
        if args.phase == "after" and cache_file.is_file():
            doc["cache_sha256"] = hashlib.sha256(cache_file.read_bytes()).hexdigest()
        _save(out, doc)
        logger.warning("%s %s -> %s", topic["id"], record["research_status"], out)
    if any(t["research_status"] != "ok" or t.get("judge_error") for t in doc["topics"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
