"""Measure offline JSON vs SQLite batches using fresh copies of a fixed cache."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from services.cache import SearchCache

_BACKENDS = ("json", "sqlite")
_BATCH = 12
_METRICS = ("first_read_ms", "repeat_read_ms", "update_ms")


def _payload(index: int, version: int) -> dict:
    text = (
        f"Article {index} revision {version}. "
        + (
            "A synthetic search result with historical data and methodological notes. "
            "此段仅用于模拟检索文本的存储开销。 "
        )
        * 24
    )
    return {
        "backend": "synthetic",
        "results": [
            {
                "url": f"https://example.org/{index}/{rank}",
                "title": f"Source {index}-{rank}",
                "content": text[:320],
                "raw_content": text[:2000],
            }
            for rank in range(5)
        ],
    }


def _trial(seed: Path, initial: dict, updates: dict) -> dict:
    # Copy outside the timer. "First" means a fresh SearchCache, not a cold OS cache.
    path = shutil.copyfile(seed, seed.with_stem("trial"))
    cache = SearchCache(path)
    times = {}
    expected = [{**initial[key], "_from_cache": True} for key in updates]
    for metric in _METRICS[:2]:
        start = perf_counter()
        rows = [cache.get(key) for key in updates]
        times[metric] = (perf_counter() - start) * 1000
        if rows != expected:
            raise RuntimeError(f"{seed.suffix} read mismatch")
    start = perf_counter()
    for key, payload in updates.items():
        cache.put(key, payload)
    times["update_ms"] = (perf_counter() - start) * 1000

    # Validate all persisted entries, including the untouched ones, after reopening.
    reopened = SearchCache(path)
    if reopened.size != len(initial) or any(
        reopened.get(key) != {**payload, "_from_cache": True}
        for key, payload in (initial | updates).items()
    ):
        raise RuntimeError(f"{seed.suffix} persistence mismatch")
    return {metric: round(value, 4) for metric, value in times.items()}


def _measure(folder: Path, size: int, runs: int) -> list[dict]:
    initial = {str(i): _payload(i, 0) for i in range(size)}
    indices = [i * size // _BATCH for i in range(_BATCH)]
    updates = {str(i): _payload(i, 1) for i in indices}
    seeds = {name: folder / f"seed-{size}.{name}" for name in _BACKENDS}
    for seed in seeds.values():
        cache = SearchCache(seed)
        for key, payload in initial.items():
            cache.put(key, payload)
        if cache.size != size:
            raise RuntimeError("Incomplete seed cache")

    records = []
    for pair in range(runs):
        order = _BACKENDS if pair % 2 == 0 else _BACKENDS[::-1]
        for position, name in enumerate(order, 1):
            seed = seeds[name]
            records.append(
                {
                    "os": f"{platform.system()} {platform.release()} {platform.machine()}",
                    "python": platform.python_version(),
                    "sqlite": sqlite3.sqlite_version,
                    "entries": size,
                    "batch": len(updates),
                    "pair": pair + 1,
                    "position": position,
                    "backend": name,
                    "seed_bytes": seed.stat().st_size,
                    **_trial(seed, initial, updates),
                    "verified_entries": size,
                }
            )
    return records


def main() -> None:
    """Report paired medians and optionally save each validated batch to a new CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 256])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (
        args.runs < 1
        or min(args.sizes) < _BATCH
        or len(set(args.sizes)) != len(args.sizes)
    ):
        parser.error(f"Use positive runs and distinct sizes >= {_BATCH}")
    if args.out and args.out.exists():
        parser.error("Choose a new output path")
    records, summary = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for size in args.sizes:
            rows = _measure(Path(tmp), size, args.runs)
            records.extend(rows)
            summary[size] = {
                name: {
                    metric: round(
                        median(r[metric] for r in rows if r["backend"] == name), 4
                    )
                    for metric in _METRICS
                }
                for name in _BACKENDS
            }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(records[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(records)
    sys.stdout.write(json.dumps({"batch": _BATCH, "medians": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
