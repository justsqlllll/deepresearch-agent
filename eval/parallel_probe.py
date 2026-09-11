"""Controlled parallelism probe: same search workload, serial vs ThreadPool.

The before/after e2e numbers in the main benchmark are dominated by vendor-side
single-LLM-call latency (identical tasks swung 167s -> 1504s across runs), which
swamps any wall-clock measure of the parallelisation. This probe removes the LLM
entirely: it replays the after phase's 27 real expanded queries against Tavily,
first serially then with ``max_parallel_tasks`` workers, and reports pure
retrieval wall-clock.

Usage:
    python -m eval.parallel_probe --replay eval/results/after_*.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("eval.parallel_probe")

EVAL_ROOT = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(EVAL_ROOT.parent / "src"))

from config import Configuration  # noqa: E402
from services.search import dispatch_search  # noqa: E402


def _collect_queries(replay_json: str) -> List[str]:
    doc = json.loads(Path(replay_json).read_text(encoding="utf-8"))
    queries: List[str] = []
    for topic in doc.get("topics", []):
        for task in (topic.get("metrics") or {}).get("tasks", []):
            queries.extend(str(q) for q in (task.get("queries_expanded") or []))
    # dedupe, keep order
    seen: set[str] = set()
    out = [q for q in queries if not (q in seen or seen.add(q))]
    return out


def _run(queries: List[str], config: Configuration, workers: int) -> Dict[str, Any]:
    started = time.monotonic()
    successes = 0
    n_results = 0
    if workers <= 1:
        for q in queries:
            try:
                payload, _n, _a, _b = dispatch_search(q, config, loop_count=1)
                if payload:
                    successes += 1
                    n_results += len(payload.get("results", []))
            except Exception:
                pass
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(dispatch_search, q, config, 1) for q in queries]
            for fut in as_completed(futures):
                try:
                    payload, _n, _a, _b = fut.result()
                    if payload:
                        successes += 1
                        n_results += len(payload.get("results", []))
                except Exception:
                    pass
    elapsed = time.monotonic() - started
    return {
        "workers": workers,
        "queries": len(queries),
        "successes": successes,
        "results": n_results,
        "wall_seconds": round(elapsed, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Serial vs parallel search latency probe")
    parser.add_argument("--replay", type=str, required=True, help="phase JSON whose queries to replay")
    parser.add_argument("--workers", type=int, default=4, help="parallel worker count")
    parser.add_argument("--runs", type=int, default=2, help="repetitions per mode (min of wall_seconds)")
    args = parser.parse_args()

    queries = _collect_queries(args.replay)
    if not queries:
        logger.error("no queries found in %s", args.replay)
        raise SystemExit(1)
    logger.info("collected %d unique queries from %s", len(queries), args.replay)

    # cache off so every query is a real Tavily call in both modes
    config = Configuration.from_env(
        overrides={"semantic_cache": False, "query_expansion": False}
    )

    serial_best = float("inf")
    parallel_best = float("inf")
    for _ in range(max(1, args.runs)):
        serial_best = min(serial_best, _run(queries, config, 1)["wall_seconds"])
        parallel_best = min(parallel_best, _run(queries, config, args.workers)["wall_seconds"])

    print(f"queries={len(queries)} serial_best={serial_best:.3f}s "
          f"parallel({args.workers})_best={parallel_best:.3f}s "
          f"speedup={serial_best / parallel_best:.2f}x")
    if serial_best <= 0 or parallel_best <= 0:
        return
    print(f"P2 parallelism: {serial_best:.1f}s -> {parallel_best:.1f}s "
          f"(-{(1 - parallel_best / serial_best) * 100:.1f}%)")


if __name__ == "__main__":
    main()