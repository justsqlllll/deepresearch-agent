"""Benchmark runner: execute the research agent over eval/topics.json.

Runs the *same code* in two regimes via Configuration overrides:

* ``before``   — every P2/P3 optimisation disabled (serial, single-query,
                 no-cache, no-rerank) → old behaviour, honest baseline
* ``after``    — optimisations enabled (parallel, expanded queries, rerank,
                 persistent cache) with a cold cache
* ``after_warm``— same as ``after``, but run a second time so the JSON-persisted
                 semantic cache is warm → isolates the cache-only benefit

Usage:
    JUDGE_MODEL_ID=qwen3.8-flash python -m eval.run_bench --phase before
    JUDGE_MODEL_ID=qwen3.8-flash python -m eval.run_bench --phase after
    JUDGE_MODEL_ID=qwen3.8-flash python -m eval.run_bench --phase after_warm \\
        --replay eval/results/after_X.json   # same query workload, warm cache
    python -m eval.run_bench --rejudge eval/results/before_X.json   # re-score with a better judge
    python -m eval.compare --before eval/results/before_*.json --after eval/results/after_*.json

Model fallback chain (DashScope per-model free quota can be exhausted mid-run):
    LLM_MODEL_ID → qwen3.7-flash-2026-07-15 → qwen3.8-flash  (override via LLM_MODEL_FALLBACK_CHAIN)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

EVAL_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_ROOT.parent / "src"))

from agent import DeepResearchAgent  # noqa: E402
from config import Configuration  # noqa: E402
from eval.judge import DIMENSIONS, JudgeService  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("eval.run_bench")

RESULTS_DIR = EVAL_ROOT / "results"
CACHE_FILE = RESULTS_DIR / "search_cache.json"

PHASE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "before": {
        "parallel_tasks": False,
        "parallel_subqueries": False,
        "query_expansion": False,
        "expansion_queries": 1,
        "rerank_top_k": 0,
        "semantic_cache": False,
    },
    "after": {},
    # Same as "after" with the semantic cache pinned off: isolates the retrieval
    # optimisations (parallelism + expansion + rerank) from caching, so the
    # comparison is not credited to a warm cache.
    "after_nocache": {"semantic_cache": False},
    "after_warm": {},
}


def load_topics(topics_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(topics_path.read_text(encoding="utf-8"))
    return data["topics"]


def _init_llm(config: Configuration):
    from runtime.llm import ResearchLLM

    return ResearchLLM(
        temperature=0.0,
        model=config.resolved_model(),
        base_url=config.llm_base_url,
        api_key=config.llm_api_key,
    )


def _next_fallback_model(current: str) -> Optional[str]:
    """Next untried model in the fallback chain (comma-separated env).

    Default chain (all same key, per-model free quotas)::
        qwen3.7-flash-2026-07-15, qwen3.8-flash
    Returns None when the chain is exhausted or current isn't in it.
    """
    chain = [
        m.strip()
        for m in os.getenv(
            "LLM_MODEL_FALLBACK_CHAIN", "qwen3.7-flash-2026-07-15,qwen3.8-flash"
        ).split(",")
        if m.strip()
    ]
    try:
        idx = chain.index(current)
    except ValueError:
        return chain[0] if chain else None
    if idx + 1 < len(chain):
        return chain[idx + 1]
    return None


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "AllocationQuota" in msg or "Free quota exhausted" in msg or msg.startswith("Error code: 403")


def _maybe_rotate_model(exc: Exception) -> None:
    """Quota exhaustion can hit *mid*-topic (startup probe passed, then the
    free tier ran dry). If the exception is an AllocationQuota 403, advance
    LLM_MODEL_ID along the fallback chain for the retry.
    """
    if not _is_quota_error(exc):
        return
    current = os.getenv("LLM_MODEL_ID", "").strip()
    _ = current  # env may not hold it when .env file provides the model; resolved below
    from config import Configuration  # noqa: PLC0415

    resolved = Configuration.from_env().resolved_model() if not current else current
    nxt = _next_fallback_model(resolved)
    if nxt:
        os.environ["LLM_MODEL_ID"] = nxt
        logger.warning("Quota exhausted mid-run -> switched research model to %s", nxt)


def _probe_fallback_research_model() -> None:
    """Probe the configured research model with a trivial 1-token call.

    DashScope free-tier quota lives per model (403 AllocationQuota.FreeTierOnly
    when exhausted). The probe walks the fallback chain (``LLM_MODEL_FALLBACK_CHAIN``,
    default ``qwen3.7-flash-2026-07-15,qwen3.8-flash``) and points LLM_MODEL_ID at
    the first model that answers. Non-quota failures raise and stop early.
    """
    config = Configuration.from_env(overrides={"cache_path": str(CACHE_FILE)})

    tried: set[str] = set()
    while True:
        model = config.resolved_model()
        if model in tried:
            break
        tried.add(model)
        try:
            llm = _init_llm(config)
            llm.invoke([{"role": "user", "content": "pq"}], temperature=0.0)
            if os.getenv("LLM_MODEL_ID", "").strip() != model:
                os.environ["LLM_MODEL_ID"] = model  # persist the working choice
            logger.info("Model probe OK: %s", model)
            return
        except Exception as exc:
            if not _is_quota_error(exc):
                raise
            nxt = _next_fallback_model(model)
            if not nxt:
                raise RuntimeError(f"All research models on the fallback chain are quota-blocked: {model}") from exc
            logger.warning(
                "Research model %s quota-blocked (%s) -> trying %s", model, exc, nxt
            )
            os.environ["LLM_MODEL_ID"] = nxt


def _init_judge_llm():
    """Judge uses its own (stronger) model when ``JUDGE_MODEL_ID`` is set.

    The judge model must stay *identical across phases* for honest A/B scoring;
    set JUDGE_MODEL_ID once (e.g. a bigger model on the same key) so every phase
    is scored by the same judge.
    """
    import os

    judge_model = os.getenv("JUDGE_MODEL_ID", "").strip()
    overrides = {"llm_model_id": judge_model} if judge_model else {}
    return _init_llm(Configuration.from_env(overrides=overrides))


class _ReplayTask:
    """One replayed task from a prior phase: identical id/title/query/intent
    plus the exact expanded query list the retrieval pipeline must re-search.
    """

    __slots__ = ("task_id", "title", "query", "intent", "queries")

    def __init__(self, task_id: int, title: str, query: str, intent: str,
                 queries: List[str]) -> None:
        self.task_id = task_id
        self.title = title
        self.query = query
        self.intent = intent
        self.queries = queries


def _load_replay_spec(replay_json: str) -> Dict[str, List[_ReplayTask]]:
    """Reconstruct the exact research workload of a phase JSON.

    ``topics[].todo_items`` holds title/intent per task; the metric
    ``tasks[].queries_expanded`` holds precisely what the pipeline searched.
    Merging them yields identical tasks re-run on a warm cache, isolating the
    cache's effect (same queries: cold vs warm).
    """
    doc = json.loads(Path(replay_json).read_text(encoding="utf-8"))
    spec: Dict[str, List[_ReplayTask]] = {}
    for topic in doc.get("topics", []):
        by_id: Dict[int, Dict[str, str]] = {}
        for item in topic.get("todo_items", []):
            by_id[int(item.get("id", 0))] = {
                "title": item.get("title") or "",
                "intent": item.get("intent") or "",
            }
        tasks: List[_ReplayTask] = []
        for task in (topic.get("metrics") or {}).get("tasks", []):
            queries = [str(q) for q in (task.get("queries_expanded") or [])]
            if not queries:
                continue
            tid = int(task.get("task_id", 0))
            meta = by_id.get(tid, {"title": f"任务 {tid}", "intent": ""})
            tasks.append(
                _ReplayTask(
                    task_id=tid,
                    title=meta["title"],
                    query=queries[0],
                    intent=meta["intent"],
                    queries=queries,
                )
            )
        if tasks:
            spec[topic.get("topic_id", "")] = tasks
    return spec


def run_topic(
    topic: Dict[str, Any],
    *,
    phase: str,
    overrides: Dict[str, Any],
    judge: Optional[JudgeService],
    replay: Optional[List[_ReplayTask]] = None,
) -> Dict[str, Any]:
    topic_text = topic["topic"]
    logger.info(">> %s | %s", phase, topic_text)

    config = Configuration.from_env(
        overrides={
            **overrides,
            "cache_path": str(CACHE_FILE),
        }
    )
    agent = DeepResearchAgent(config=config)

    started = time.monotonic()
    if replay:
        from models import TodoItem  # noqa: PLC0415

        preplanned = [
            TodoItem(
                id=r.task_id,
                title=r.title,
                intent=r.intent,
                query=r.query,
                status="pending",
            )
            for r in replay
        ]
        agent._preset_queries = {r.task_id: r.queries for r in replay}
        logger.info("  replaying %d task(s) from prior phase", len(preplanned))
        result = agent.run(topic_text, preplanned=preplanned)
    else:
        result = agent.run(topic_text)
    elapsed = time.monotonic() - started

    telemetry = result.telemetry or {}
    if not telemetry:
        telemetry = {"total_seconds": round(elapsed, 2)}

    sources_text = "\n".join(
        f"* 任务 {t.id}《{t.title}》来源：\n{(t.sources_summary or '')}"
        for t in result.todo_items
    )

    scores = None
    if judge:
        try:
            scores = judge.judge(topic_text, result.report_markdown or "", sources_text)
        except Exception as exc:
            # research results are the expensive part; a judge outage must not
            # waste them — leave judge None and re-score later with --rejudge
            logger.error("Judge call failed for %s: %s", topic.get("id"), exc)

    return {
        "topic_id": topic.get("id"),
        "level": topic.get("level"),
        "topic": topic_text,
        "report": result.report_markdown,
        "todo_items": [
            {
                "id": t.id,
                "title": t.title,
                "intent": t.intent,
                "status": t.status,
                "summary": t.summary,
                "sources_summary": t.sources_summary,
            }
            for t in result.todo_items
        ],
        "metrics": telemetry,
        "e2e_seconds": round(elapsed, 2),
        "judge": scores,
    }


def _rejudge(path: str, out: str) -> None:
    """Re-score the reports of an existing phase JSON with the current judge model.

    The research is the expensive part and is untouched; only the ``judge`` field
    is recomputed. Useful when the judge model is swapped (e.g. before/after must
    be scored by the same, stronger judge).
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    judge = JudgeService(_init_judge_llm())

    updated_topics = []
    for topic in doc.get("topics", []):
        sources_text = "\n".join(
            f"* 任务 {t['id']}《{t['title']}》来源：\n{(t.get('sources_summary') or '')}"
            for t in topic.get("todo_items", [])
        )
        topic["judge"] = judge.judge(
            topic.get("topic", ""),
            topic.get("report") or "",
            sources_text,
        )
        updated_topics.append(topic)

    doc["topics"] = updated_topics
    doc["rejudged_at"] = datetime.now().isoformat(timespec="seconds")
    out_path = out or os.path.splitext(path)[0] + "_rejudged.json"
    Path(out_path).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Re-judged %d topics (%s) -> %s", len(updated_topics), doc.get("phase"), out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the research benchmark for a phase")
    parser.add_argument("--phase", choices=["before", "after", "after_nocache", "after_warm"])
    parser.add_argument("--rejudge", type=str, default="", help="re-score an existing phase JSON")
    parser.add_argument("--topics", type=str, default="all", help="e.g. 1-2,4 or 'all'")
    parser.add_argument("--max-topics", type=int, default=0, help="cap the number of topics")
    parser.add_argument("--skip-judge", action="store_true", help="skip LLM-as-Judge scoring")
    parser.add_argument("--out", type=str, default="", help="output JSON path")
    parser.add_argument("--cache-clear", action="store_true", help="wipe the shared cache before running")
    parser.add_argument(
        "--replay",
        type=str,
        default="",
        help="replay a phase JSON's exact expanded queries per task (cache-warm isolation)",
    )
    args = parser.parse_args()

    if args.rejudge:
        _rejudge(args.rejudge, args.out)
        return

    # 框架自身的 INFO 日志（httpx/openai 请求明细）会淹没基准输出
    for noisy in ("httpx", "httpcore", "openai", "langchain", "langchain_openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    topics = load_topics(EVAL_ROOT / "topics.json")

    selected: List[Dict[str, Any]] = []
    if args.topics == "all":
        selected = topics
    else:
        for part in args.topics.split(","):
            if "-" in part:
                lo, hi = map(int, part.split("-"))
                selected.extend(t for t in topics if lo <= int(t["id"].split("-")[1]) <= hi)
            else:
                wanted = int(part)
                selected.extend(t for t in topics if int(t["id"].split("-")[1]) == wanted)
    if args.max_topics and len(selected) > args.max_topics:
        selected = selected[: args.max_topics]

    if args.cache_clear and CACHE_FILE.exists():
        CACHE_FILE.unlink()
        logger.info("Cleared shared cache: %s", CACHE_FILE)

    # LLM calls can hit slow spikes (we observed a planner timeout at 300s);
    # give the benchmark a more generous ceiling so flaky calls don't nuke a phase.
    os.environ["LLM_TIMEOUT"] = "600"

    # DashScope free-tier quota is per-model: if the configured research model is
    # currently quota-blocked (403 AllocationQuota.FreeTierOnly), fall back to the
    # reset model so the phase still runs. Only the model id changes.
    _probe_fallback_research_model()

    overrides = PHASE_OVERRIDES[args.phase]
    judge = None
    if not args.skip_judge:
        judge = JudgeService(_init_judge_llm())

    replays = _load_replay_spec(args.replay) if args.replay else {}
    if args.replay:
        logger.info("Replaying research workload from %s for %d topic(s)", args.replay, len(replays))

    out_path = args.out or str(
        RESULTS_DIR / f"{args.phase}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    # Per-topic isolation: a transient LLM/Tavily failure must not abort the phase.
    # Each topic is retried once, then recorded as failed and skipped.
    records: List[Dict[str, Any]] = []
    for topic in selected:
        record: Dict[str, Any] | None = None
        for attempt in (1, 2):
            try:
                record = run_topic(
                    topic,
                    phase=args.phase,
                    overrides=overrides,
                    judge=judge,
                    replay=replays.get(topic.get("id")),
                )
                break
            except Exception as exc:  # transient LLM timeout / API hiccup
                logger.error(
                    "Topic %s attempt %d failed: %s. retrying...",
                    topic.get("id"),
                    attempt,
                    exc,
                )
                _maybe_rotate_model(exc)
                time.sleep(20)
        if record is None:
            record = {
                "topic_id": topic.get("id"),
                "level": topic.get("level"),
                "topic": topic.get("topic"),
                "failed": True,
                "metrics": {},
                "judge": None,
            }
            logger.error("Topic %s failed after retries — recorded as failed", topic.get("id"))
        records.append(record)
        # checkpoint after each topic so a later crash keeps earlier results
        _save_doc(
            {
                "phase": args.phase,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "dimensions": list(DIMENSIONS),
                "optimizations_enabled": overrides,
                # Recorded so the comparison report states which model actually
                # produced each phase — quota fallback can rotate it mid-run.
                "research_model": os.getenv("LLM_MODEL_ID", "").strip() or None,
                "judge_model": os.getenv("JUDGE_MODEL_ID", "").strip() or None,
                "topics": records,
            },
            out_path,
        )

    logger.info("Finished phase %s: %d/%d topics OK", args.phase,
                sum(1 for r in records if not r.get("failed")), len(records))


def _save_doc(doc: Dict[str, Any], out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved %d topic records -> %s", len(doc["topics"]), out_path)


if __name__ == "__main__":
    main()