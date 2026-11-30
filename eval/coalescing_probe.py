"""Compare dispatching every query with sharing identical in-flight searches offline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Barrier, Lock
from unittest.mock import patch

from config import Configuration
from metrics import ResearchTelemetry
from services.pipeline import RetrievalPipeline


class _IndependentQueries(RetrievalPipeline):
    """Use the same semaphore and result path but dispatch each logical request."""

    def _resolve_one(self, sub_query, bucket, loop_count, cancelled):
        return self._dispatch_one(sub_query, loop_count, cancelled)


def _measure(share: bool, delay: float):
    pipeline = (RetrievalPipeline if share else _IndependentQueries)(
        Configuration(semantic_cache=False, max_parallel_tasks=4, query_expansion=False), llm=None
    )
    telemetry = ResearchTelemetry()
    calls = 0
    lock = Lock()
    barrier = Barrier(4)

    def dispatch(query, config, loop_count):
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(delay)
        result = {"title": query, "url": f"https://example.org/{query}", "content": query}
        return {"results": [result]}, [], None, "synthetic"

    def research(task):
        queries = ["common-a", "common-b", f"specific-{task}"]
        barrier.wait(timeout=5)
        payload, *_ = pipeline.run(queries[0], "", task, 0, telemetry, queries)
        return payload["results"]

    with patch("services.pipeline.dispatch_search", dispatch), ThreadPoolExecutor(max_workers=4) as pool:
        start = time.perf_counter()
        results = list(pool.map(research, range(4)))
        elapsed = time.perf_counter() - start
    counters = telemetry.summary()["search"]
    assert calls == counters["real_calls"] and calls + counters["coalesced"] == 12
    return {"dispatches": calls, "coalesced": counters["coalesced"], "wall_seconds": elapsed}, results


def main() -> None:
    """Print alternating paired trials; costs and latency are synthetic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    trials = []
    for i in range(args.runs):
        pair, evidence = {}, []
        for share in ((False, True) if i % 2 == 0 else (True, False)):
            record, rows = _measure(share, delay=0.1)
            pair["shared" if share else "independent"] = record
            evidence.append(rows)
        if evidence[0] != evidence[1]:
            raise RuntimeError("Evidence or ordering changed between paired trials")
        trials.append(pair)
    medians = {
        mode: median(trial[mode]["wall_seconds"] for trial in trials)
        for mode in ("independent", "shared")
    }
    result = {
        "fixture": "4 concurrent tasks x (2 common queries + 1 distinct); 4 slots; 100 ms stub; no cache or LLM",
        "trials": trials,
        "median_seconds": medians,
        "median_reduction_pct": 100 * (1 - medians["shared"] / medians["independent"]),
    }
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
