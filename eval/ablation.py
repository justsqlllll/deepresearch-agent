"""Live 2x2 ablation. One fresh Tavily snapshot per topic and one summary per task/level."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Event

from agent import DeepResearchAgent
from config import Configuration
from eval import run_bench as bench
from eval.judge import RUBRICS, evidence_text
from eval.online_pair import ARMS, FIELDS, _log, _now
from eval.online_summary import _usage
from models import SummaryState, TodoItem

# Each summary batch feeds both writers. Across four topics, every writer
# condition occurs in every ordinal position once.
FACTORS = {
    "control": (False, False),
    "compact": (True, False),
    "grounded": (False, True),
    "both": (True, True),
}
ORDERS = (
    ("control", "grounded", "compact", "both"),
    ("both", "compact", "grounded", "control"),
    ("grounded", "control", "both", "compact"),
    ("compact", "both", "control", "grounded"),
)


def digest(data: bytes) -> str:
    """Return the binary plan identity used by the original experiment."""
    return hashlib.sha256(data).hexdigest()


def fingerprint(doc: dict) -> str:
    """Hash a checkpoint with stable key ordering."""
    return digest(json.dumps(doc, ensure_ascii=False, sort_keys=True).encode())


def checkpoint(file: Path, parent: str, fn):
    """Bind each paid artifact to its immutable inputs and keep failures visible."""
    if not file.exists():
        _log(file.stem, "starting")
        start = time.perf_counter()
        doc = fn()
        doc.update(
            seconds=round(time.perf_counter() - start, 3),
            finished=_now(),
            parent=parent,
        )
        bench._save(file, doc)
    doc = bench._read(file)
    if doc["parent"] != parent:
        raise ValueError(f"changed inputs for {file.name}")
    if "usage" in doc and not _usage(doc["usage"]):
        raise ValueError(f"incomplete usage for {file.name}")
    _log(file.stem, doc["seconds"], doc.get("fallback") or "", doc.get("scores", ""))
    return doc


def retrieve(plan, config):
    """Run the same per-task search service as production on all fixed queries."""
    agent = DeepResearchAgent(config)
    tasks = [TodoItem(**t) for t in plan["tasks"]]

    def fetch(t):
        agent._telemetry.task_started(t.id, t.title)
        for _ in agent._research.search(t, t.planned_queries, Event()):
            pass
        return asdict(t)

    with agent._run_scope(plan["topic"]):
        with ThreadPoolExecutor(max_workers=config.max_parallel_tasks) as pool:
            items = list(pool.map(fetch, tasks))
        metrics = agent._telemetry.summary()
    return {
        "topic": plan["topic"],
        "tasks": items,
        "search": metrics["search"],
        "timings": metrics["tasks"],
    }


def validate_retrieval(plan, snapshot):
    """Fail before spending model tokens on mixed or incomplete search results."""
    expected = {t["id"]: t["planned_queries"] for t in plan["tasks"]}
    actual = {t["task_id"]: t["queries_expanded"] for t in snapshot["timings"]}
    stats = snapshot["search"]
    if (
        snapshot["topic"] != plan["topic"]
        or [[t[k] for k in FIELDS] for t in snapshot["tasks"]]
        != [[t[k] for k in FIELDS] for t in plan["tasks"]]
        or expected != actual
        or any(stats[k] for k in ("cache_hits", "failed_calls", "skipped"))
        or stats["real_calls"] + stats["coalesced"] != sum(map(len, expected.values()))
        or any(
            not t["sources"]
            or len(t["research_rounds"]) != 1
            or t["research_rounds"][0]["backend"] != "tavily"
            for t in snapshot["tasks"]
        )
    ):
        raise ValueError("incomplete or inconsistent Tavily snapshot")


def summaries(snapshot, config):
    """Run the five production summarizers with a shared concurrency limit."""
    agent = DeepResearchAgent(config)
    state = SummaryState(research_topic=snapshot["topic"])

    def summarize(item):
        task = TodoItem(**item)
        text = agent.summarizer.summarize_task(
            state, task, json.dumps(task.sources, ensure_ascii=False)
        )
        if not text:
            raise ValueError("empty summary")
        return {"id": task.id, "summary": text}

    with ThreadPoolExecutor(max_workers=config.max_parallel_tasks) as pool:
        texts = list(pool.map(summarize, snapshot["tasks"]))
    return {
        "compact": config.compact_summary,
        "items": texts,
        "usage": agent.llm.usage_summary(),
    }


def write_report(snapshot, batch, config):
    """Render one report without rerunning retrieval or summarization."""
    agent = DeepResearchAgent(config)
    state = SummaryState(research_topic=snapshot["topic"])
    for item, result in zip(snapshot["tasks"], batch["items"], strict=True):
        if item["id"] != result["id"]:
            raise ValueError("unmatched summary")
        task = TodoItem(**item)
        task.status, task.summary = "completed", result["summary"]
        state.todo_items.append(task)
    report = agent.reporting.generate_report(state)
    return {
        "report": report,
        "fallback": state.report_fallback,
        "compact": config.compact_summary,
        "grounded": config.grounded_report,
        "audit": agent.reporting.citation_audit,
        "usage": agent.llm.usage_summary(),
    }


def score(snapshot, draft, config):
    """Submit only the common evidence and the delivered report to the judge."""
    _, judge = bench._init_judge(config)
    result = judge.judge(
        snapshot["topic"],
        draft["report"],
        evidence_text(snapshot["tasks"], mode="full"),
    )
    return {**result, "usage": judge._llm.usage_summary()}


def prepare(source: Path, out: Path, config, workers: int):
    """Pin a validated prior plan and the paid stages before dispatch."""
    packaged = source.is_file()
    prior = bench._read(source if packaged else source / "design.json")
    shared = {
        "research_model": config.resolved_model(),
        "judge_model": bench._init_judge(config)[0],
        "judge_rubric": RUBRICS["full"],
        "endpoint_id": bench._endpoint_id(config),
        "backend": config.search_api.value,
        "max_parallel_tasks": config.max_parallel_tasks,
        "fetch_full_page": config.fetch_full_page,
    }
    if (
        any(prior[k] != v for k, v in shared.items())
        or prior["arms"]["after"] != ARMS["after"]
    ):
        raise ValueError(
            "source experiment model, endpoint, rubric or treatment mismatch"
        )
    topics = prior["topics"]
    if not topics or len({t["id"] for t in topics}) != len(topics):
        raise ValueError("expected unique topics")
    plans, hashes = {}, {}
    for t in topics:
        key = t["id"]
        if t not in bench._read(bench.EVAL_ROOT / "topics.json")["topics"]:
            raise ValueError("unknown topic")
        if packaged:
            plan = prior["plans"][key]
            expected_sha = prior["plan_sha256"][key]
            # Restore the source bytes, including the originating platform's line endings.
            data = json.dumps(plan, ensure_ascii=False, indent=2).encode()
            if digest(data) != expected_sha:
                data = data.replace(b"\n", b"\r\n")
        else:
            data = (source / f"{key}.plan.json").read_bytes()
            plan = json.loads(data)
            expected_sha = bench._read(source / f"{key}.after.json")["plan_sha256"]
        sha = digest(data)
        if (
            plan["topic"] != t["topic"]
            or plan["fallback"]
            or not _usage(plan["usage"])
            or not 3 <= len(plan["tasks"]) <= 5
            or len({i["id"] for i in plan["tasks"]}) != len(plan["tasks"])
            or any(
                len(set(i["planned_queries"])) != 3
                or len(i["planned_queries"]) != 3
                or i["query"] != i["planned_queries"][0]
                for i in plan["tasks"]
            )
            or expected_sha != sha
        ):
            raise ValueError(f"invalid or changed plan for {key}")
        plans[key], hashes[key] = data, sha
    design = {
        **shared,
        "topic_workers": workers,
        "topics": topics,
        "plans": hashes,
        "orders": {t["id"]: list(ORDERS[i % 4]) for i, t in enumerate(topics)},
        "settings": ARMS["after"],
        "factors": {k: list(v) for k, v in FACTORS.items()},
        "judge_sha256": digest((bench.EVAL_ROOT / "judge.py").read_bytes()),
        # Exclude downstream analysis, which does not affect paid prompts.
        "code_sha256": fingerprint(
            {
                p.relative_to(bench.EVAL_ROOT.parent).as_posix(): digest(p.read_bytes())
                for p in [
                    *(bench.EVAL_ROOT.parent / "src").rglob("*.py"),
                    *(
                        bench.EVAL_ROOT / name
                        for name in (
                            "ablation.py",
                            "online_pair.py",
                            "online_summary.py",
                            "run_bench.py",
                            "judge.py",
                        )
                    ),
                ]
            }
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "design.json"
    if path.exists():
        if bench._read(path) != design:
            raise ValueError("different code or settings, refuse checkpoint reuse")
    elif any(out.iterdir()):
        raise ValueError("nonempty output directory")
    else:
        bench._save(path, design)
    for key, data in plans.items():
        path = out / f"{key}.plan.json"
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError("local plan changed")
    return design


def main():
    """Execute the factorial experiment, resuming only matching checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    parser.add_argument(
        "--check", action="store_true", help="validate only, no paid calls"
    )
    args = parser.parse_args()
    logging.disable(logging.ERROR)
    base = Configuration.from_env(
        overrides={
            **ARMS["after"],
            "enable_notes": False,
            "llm_stream_usage": True,
            "search_api": "tavily",
            "max_parallel_tasks": 4,
            "compact_summary": False,
            "summary_table_headers": False,
            "protect_writer_numbers": False,
            "grounded_report": False,
        }
    )
    if not os.getenv("TAVILY_API_KEY"):
        parser.error("missing Tavily credentials")
    out = args.out
    design = prepare(args.source, out, base, args.workers)
    _log("plans verified", design["plans"])
    if args.check:
        return

    def run_topic(key, *, judging=False):
        plan = bench._read(out / f"{key}.plan.json")
        snapshot = checkpoint(
            out / f"{key}.search.json",
            design["plans"][key],
            lambda: retrieve(plan, base),
        )
        validate_retrieval(plan, snapshot)
        order = design["orders"][key]
        for arm in reversed(order) if judging else order:
            compact, grounded = FACTORS[arm]
            config = base.model_copy(
                update={"compact_summary": compact, "grounded_report": grounded}
            )
            level = "short" if compact else "long"
            batch = checkpoint(
                out / f"{key}.{level}.json",
                fingerprint(snapshot),
                lambda: summaries(snapshot, config),
            )
            draft = checkpoint(
                out / f"{key}.{arm}.json",
                fingerprint(batch),
                lambda: write_report(snapshot, batch, config),
            )
            if not draft["report"] or draft["fallback"] not in (None, "partial_report"):
                raise ValueError(f"undeliverable draft {key} {arm}")
            if judging:
                checkpoint(
                    out / f"{key}.{arm}.judge.json",
                    fingerprint(draft),
                    lambda: score(snapshot, draft, base),
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for judging in (False, True):
            jobs = {
                k: pool.submit(run_topic, k, judging=judging) for k in design["plans"]
            }
            failed = False
            for key, job in jobs.items():
                exc = job.exception()
                if exc is not None:
                    _log(
                        key,
                        "error",
                        type(exc).__name__,
                        getattr(exc, "status_code", ""),
                    )
                    failed = True
            if failed:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
