"""Measure query-batch wall time for the same uncached searches in two modes."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def collect_queries(doc: dict) -> list[str]:
    """Preserve the first occurrence of each query from complete topics."""
    return list(
        dict.fromkeys(
            query
            for t in doc["topics"]
            if t.get("research_status") == "ok"
            for task in t["metrics"]["tasks"]
            for query in task["queries_expanded"]
            if query.strip()
        )
    )


def measure(queries: list[str], config, workers: int, search) -> dict:
    """Measure one batch and count a query only when hits were returned."""

    def fetch(query):
        try:
            payload, _, _, backend = search(query, config, 0)
            return len((payload or {}).get("results") or []), backend
        except Exception:
            return 0, None

    start = time.monotonic()
    if workers == 1:
        outcomes = list(map(fetch, queries))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(fetch, queries))
    elapsed = time.monotonic() - start
    return {
        "workers": workers,
        "wall_seconds": round(elapsed, 6),
        "query_count": len(queries),
        "failed_query_indices": [i for i, (hits, _) in enumerate(outcomes) if not hits],
        "result_count": sum(hits for hits, _ in outcomes),
        "resolved_backends": sorted({backend for _, backend in outcomes if backend}),
    }


def summarize(rounds: list[dict], backend: str) -> dict | None:
    """Require successful batches on the selected backend in every paired round."""
    if not rounds or any(
        batch["failed_query_indices"]
        or batch["wall_seconds"] <= 0
        or batch["resolved_backends"] != [backend]
        for pair in rounds
        for batch in (pair["serial"], pair["parallel"])
    ):
        return None
    ratios = [
        p["serial"]["wall_seconds"] / p["parallel"]["wall_seconds"] for p in rounds
    ]
    return {
        "median_serial_seconds": statistics.median(
            p["serial"]["wall_seconds"] for p in rounds
        ),
        "median_parallel_seconds": statistics.median(
            p["parallel"]["wall_seconds"] for p in rounds
        ),
        "median_paired_speedup": statistics.median(ratios),
    }


def main() -> None:
    """Alternate execution order across repeats and retain all observations."""
    from config import Configuration
    from services.search import dispatch_search

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--runs", type=int, default=2, help="paired repetitions, alternating order"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.workers < 2 or args.runs < 1:
        parser.error("use at least two parallel workers and one paired repetition")
    if args.out and args.out.exists():
        parser.error("choose a new output path")
    config = Configuration.from_env(
        overrides={"semantic_cache": False, "query_expansion": False}
    )
    data = args.replay.read_bytes()
    source = json.loads(data)
    queries = collect_queries(source)
    if not queries:
        parser.error("no queries found in complete v2 research records")
    backend = config.search_api.value
    if backend != source.get("search_backend") or (
        config.fetch_full_page != source.get("settings", {}).get("fetch_full_page")
    ):
        parser.error(
            "probe backend and full-page setting must match the replay artifact"
        )
    rounds = []
    for index in range(args.runs):
        order = ["serial", "parallel"] if index % 2 == 0 else ["parallel", "serial"]
        pair = {"order": order}
        for mode in order:
            pair[mode] = measure(
                queries,
                config,
                1 if mode == "serial" else args.workers,
                dispatch_search,
            )
        rounds.append(pair)
    summary = summarize(rounds, backend)
    report = {
        "replay_sha256": hashlib.sha256(data).hexdigest(),
        "backend": backend,
        "workers": args.workers,
        "query_count": len(queries),
        "rounds": rounds,
        "summary": summary,
    }
    body = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body, encoding="utf-8")
    sys.stdout.write(body + "\n")
    if summary is None:
        raise SystemExit("incomplete batches or backend changed; no speedup calculated")


if __name__ == "__main__":
    main()
