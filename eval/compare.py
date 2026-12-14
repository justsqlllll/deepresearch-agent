"""Compare paired benchmark records and report exclusions alongside the metrics."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval.judge import DIMENSIONS, valid_scores  # noqa: E402
from services.citations import audit_citations, cited_statements  # noqa: E402
from services.rerank import canonical_url  # noqa: E402


def _load(pattern: str) -> tuple[dict, str]:
    paths = glob.glob(pattern)
    if len(paths) != 1:
        raise ValueError(f"expected one result for {pattern!r}, matched {len(paths)}")
    data = Path(paths[0]).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _index(doc: dict) -> dict:
    rows = {t["topic_id"]: t for t in doc["topics"]}
    if len(rows) != len(doc["topics"]):
        raise ValueError("duplicate topic IDs")
    return rows


def _status(row: dict) -> str:
    if not row:
        return "未运行"
    if row.get("research_status"):
        return row["research_status"]
    # Read historical JSON for operational metrics only. Its rubric lacked excerpts.
    if (
        row.get("failed")
        or not row.get("report")
        or row["report"].startswith("报告生成失败")
    ):
        return "failed"
    tasks = row.get("todo_items") or []
    if not tasks or any(t.get("status") != "completed" for t in tasks):
        return "partial"
    return "legacy"


def _paired_docs(before: dict, after: dict) -> tuple[list, list]:
    for field in (
        "schema_version",
        "research_model",
        "llm_provider",
        "research_endpoint_id",
        "search_backend",
        "code_sha256",
    ):
        if before.get(field) != after.get(field):
            raise ValueError(f"benchmark metadata differs: {field}")
    b, a = _index(before), _index(after)
    ids = list(
        dict.fromkeys(
            [
                *before.get("requested_topics", []),
                *after.get("requested_topics", []),
                *b,
                *a,
            ]
        )
    )
    rows = [(key, b.get(key, {}), a.get(key, {})) for key in ids]
    for key, left, right in rows:
        if left and right and left.get("topic") != right.get("topic"):
            raise ValueError(f"topic text changed for {key}")
    complete = [
        (left, right)
        for _, left, right in rows
        if _status(left) in {"ok", "legacy"} and _status(right) in {"ok", "legacy"}
    ]
    return rows, complete


def _scores(row: dict) -> dict:
    return (row.get("judge") or {}).get("scores") or {}


def _success_count(doc: dict) -> str:
    records = doc["topics"]
    requested = len(doc.get("requested_topics", records))
    completed = sum(_status(row) in {"ok", "legacy"} for row in records)
    return f"{completed}/{requested}"


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {}
    # Omit unavailable metrics; an absent counter isn't a measured zero.
    found = {}
    if all(isinstance(t.get("e2e_seconds"), (float, int)) for t in rows):
        found["平均端到端耗时（秒）"] = statistics.mean(t["e2e_seconds"] for t in rows)
    for label, section, key in (
        ("检索派发次数（未命中缓存）", "search", "real_calls"),
        ("检索派发失败次数", "search", "failed_calls"),
        ("缓存命中次数", "search", "cache_hits"),
        ("总结与报告输入 token 估计", "llm_estimated", "input_tokens"),
        ("总结与报告输出 token 估计", "llm_estimated", "output_tokens"),
    ):
        values = [(t.get("metrics") or {}).get(section, {}).get(key) for t in rows]
        if all(isinstance(v, (float, int)) for v in values):
            found[label] = sum(values)
    if all((t.get("metrics") or {}).get("tasks") for t in rows):
        tasks = [task for t in rows for task in t["metrics"]["tasks"]]
        found["任务数"] = len(tasks)
        if all("queries_expanded" in task for task in tasks):
            found["实际查询总数"] = sum(len(task["queries_expanded"]) for task in tasks)
        for label, key in (
            ("重排前候选条数", "results_before_rerank"),
            ("最终保留条数", "results_after_rerank"),
        ):
            if all(key in task for task in tasks):
                found[label] = sum(task[key] for task in tasks)
    return found


def _usage_summary(rows: list[dict]) -> tuple[str, dict | None]:
    usage = [(row.get("metrics") or {}).get("llm_usage") for row in rows]
    if not usage or not all(
        isinstance(item, dict)
        and all(type(item.get(k)) is int for k in ("covered_calls", "started_calls"))
        and 0 <= item["covered_calls"] <= item["started_calls"]
        for item in usage
    ):
        return "缺失", None
    covered = sum(item["covered_calls"] for item in usage)
    started = sum(item["started_calls"] for item in usage)
    coverage = f"{covered}/{started}"
    if not all(
        item.get("complete") is True
        and item.get("failed_calls") == 0
        and item["started_calls"]
        == item.get("completed_calls")
        == item["covered_calls"]
        > 0
        and all(
            type(item.get(k)) is int and item[k] >= 0
            for k in ("input_tokens", "output_tokens")
        )
        for item in usage
    ):
        return coverage, None
    return coverage, {
        key: sum(item[key] for item in usage)
        for key in ("input_tokens", "output_tokens")
    }


def _citation_summary(rows: list[dict]) -> tuple[int, int, int] | None:
    """Aggregate across reports while resolving IDs within each report only."""
    urls = set()
    matched = checked = 0
    for row in rows:
        sources = [
            s for t in row.get("todo_items", []) for s in t.get("sources", [])
        ]
        catalog = {s.get("id"): s for s in sources}
        report = row.get("report") or ""
        used = {key for c in cited_statements(report) for key in c.source_ids}
        if not used or len(catalog) != len(sources) or not used <= catalog.keys():
            return None
        excerpts = {}
        for key in used:
            source = catalog[key]
            url = canonical_url(source.get("url") or "")
            if not url or not source.get("excerpt"):
                return None
            urls.add(url)
            excerpts[key] = source["excerpt"]
        audit = audit_citations(report, excerpts)
        matched += audit["values_matched"]
        checked += audit["values_checked"]
    return len(urls), matched, checked


def _metric_table(pairs: list) -> list[str]:
    left_rows = [left for left, _ in pairs]
    right_rows = [right for _, right in pairs]
    left = _metrics(left_rows)
    right = _metrics(right_rows)
    lines = ["| 指标 | 左侧 | 右侧 |", "| --- | ---: | ---: |"]
    lines += [
        f"| {label} | {value:.2f} | {right[label]:.2f} |"
        for label, value in left.items()
        if label in right
    ]
    a, b = _citation_summary(left_rows), _citation_summary(right_rows)
    if a and b:
        lines.append(f"| 正文引用网页数（跨报告 URL 去重） | {a[0]} | {b[0]} |")
        if a[2] and b[2]:
            lines.append(
                f"| 完整摘录中匹配的数字与版本号 / 逐条陈述检查数 | {a[1]}/{a[2]} | {b[1]}/{b[2]} |"
            )
    left_coverage, left_tokens = _usage_summary(left_rows)
    right_coverage, right_tokens = _usage_summary(right_rows)
    lines.append(
        f"| 研究模型用量覆盖（有用量调用 / 总调用） | {left_coverage} | {right_coverage} |"
    )
    for label, key in (("输入", "input_tokens"), ("输出", "output_tokens")):
        values = "| 缺失 | 缺失 |"
        if left_tokens is not None and right_tokens is not None:
            values = f"| {left_tokens[key]} | {right_tokens[key]} |"
        lines.append(f"| 研究模型实际{label} token {values}")
    return lines


def compare(before: dict, after: dict) -> str:
    """Build metrics on matching successful topic IDs and valid five-score pairs."""
    if before.get("phase") != "before" or after.get("phase") not in {
        "after",
        "after_nocache",
    }:
        raise ValueError("expected before and after/after_nocache phases")
    rows, pairs = _paired_docs(before, after)
    if after.get("plan_mode") == "fixed_tasks":
        for left, right in pairs:
            fields = ("id", "title", "intent", "query")
            if [[task[k] for k in fields] for task in left["todo_items"]] != [
                [task[k] for k in fields] for task in right["todo_items"]
            ]:
                raise ValueError("fixed task plans differ between the paired topics")
    common_settings = (
        "research_mode",
        "report_evidence_mode",
        "adaptive_research",
        "max_web_research_loops",
        "max_parallel_tasks",
        "max_parallel_searches",
        "enable_notes",
        "fetch_full_page",
        "strip_thinking_tokens",
        "cache_ttl_hours",
    )
    if any(
        before.get("settings", {}).get(k) != after.get("settings", {}).get(k)
        for k in common_settings
    ):
        raise ValueError("shared benchmark settings differ")
    judge_ok = before.get("judge_evidence") == after.get("judge_evidence") and all(
        before.get(k) and before[k] == after.get(k)
        for k in ("judge_model", "judge_endpoint_id", "rubric_version")
    )
    scored = [
        (left, right)
        for left, right in pairs
        if judge_ok and valid_scores(_scores(left)) and valid_scores(_scores(right))
    ]
    lines = [
        "# 研究 Agent 配对基准",
        "",
        f"左侧为 `{before['phase']}`，右侧为 `{after['phase']}`。计划方式分别为 "
        f"`{before.get('plan_mode', '历史未记录')}` 与 `{after.get('plan_mode', '历史未记录')}`。",
        f"研究模型为 `{before.get('research_model')}`，搜索后端为 `{before.get('search_backend') or '历史未记录'}`。",
        "",
        "## 运行结果",
        "",
        f"两阶段共涉及 {len(rows)} 个主题，其中 {len(pairs)} 对有效研究结果进入运行指标，{len(scored)} 对进入评分。",
        f"按各自请求的主题统计，完整完成数分别为 {_success_count(before)} 与 {_success_count(after)}。",
        "",
        "| 主题 ID | 左侧运行 | 右侧运行 | 五维评分入表 |",
        "| --- | --- | --- | --- |",
    ]
    scored_ids = {left["topic_id"] for left, _ in scored}
    lines.extend(
        f"| {k} | {_status(left)} | {_status(right)} | {'是' if k in scored_ids else '否'} |"
        for k, left, right in rows
    )
    if pairs:
        lines += [
            "",
            "## 配对运行指标",
            "",
            *_metric_table(pairs),
            "",
            "端到端耗时包含本轮实际执行的各阶段，重放会跳过规划或扩展。实际 token 仅在配对两侧全部研究模型调用成功且用量齐全时汇总，judge 用量另计。字符估计仅覆盖总结与报告的部分输入输出。",
        ]
    if scored:
        lines += [
            "",
            "## 配对评分",
            "",
            f"评审模型 `{before['judge_model']}`，量表 `{before['rubric_version']}`。",
            "",
            "| 维度 | 左侧均分 | 右侧均分 | 分差 |",
            "| --- | ---: | ---: | ---: |",
        ]
        all_b, all_a = [], []
        for key, label in DIMENSIONS.items():
            b = statistics.mean(_scores(left)[key] for left, _ in scored)
            a = statistics.mean(_scores(right)[key] for _, right in scored)
            all_b.append(b)
            all_a.append(a)
            lines.append(f"| {label} | {b:.2f} | {a:.2f} | {a - b:+.2f} |")
        b, a = statistics.mean(all_b), statistics.mean(all_a)
        lines.append(f"| 五维均分 | {b:.2f} | {a:.2f} | {a - b:+.2f} |")
    else:
        lines += ["", "评分缺少有效配对，或两阶段的评审模型、量表版本缺失或不同。"]
    return "\n".join(lines) + "\n"


def _workload(record: dict) -> dict:
    return {t["task_id"]: t["queries_expanded"] for t in record["metrics"]["tasks"]}


def warm_comparison(cold: dict, warm: dict, cold_digest: str) -> str:
    """Compare only exact cold/warm replay of the same successful queries."""
    if (
        cold["phase"] != "after"
        or warm["phase"] != "after_warm"
        or warm.get("source_sha256") != cold_digest
    ):
        raise ValueError("warm output must reference this exact cold after JSON")
    _, pairs = _paired_docs(cold, warm)
    if cold.get("settings") != warm.get("settings") or any(
        _workload(left) != _workload(right) for left, right in pairs
    ):
        raise ValueError("cold/warm settings or expanded queries differ")
    lines = [
        "",
        "## 缓存重放",
        "",
        f"左侧为冷启动，右侧为同一检索负载的热启动，有效配对 {len(pairs)} 组。",
    ]
    if pairs:
        lines += [
            "",
            *_metric_table(pairs),
            "",
            "热启动跳过规划和查询扩展。缓存命中与派发次数可直接比较。",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Read one file per phase, refusing ambiguous glob matches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--after-warm")
    parser.add_argument(
        "--parallel-probe", help="JSON artifact from eval.parallel_probe"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    before, _ = _load(args.before)
    after, after_digest = _load(args.after)
    body = compare(before, after)
    if args.after_warm:
        warm, _ = _load(args.after_warm)
        body += warm_comparison(after, warm, after_digest)
    if args.parallel_probe:
        probe, _ = _load(args.parallel_probe)
        if probe["replay_sha256"] != after_digest or not probe.get("summary"):
            parser.error("probe must be successful and use the selected after artifact")
        body += (
            f"\n## 检索批次并发探针\n\n{probe['query_count']} 条去重查询，{probe['workers']} 个并行工作线程，"
            f"{len(probe['rounds'])} 对重复测量，轮内加速比的中位数为 {probe['summary']['median_paired_speedup']:.2f} 倍。\n"
        )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.out or Path(f"eval/results/comparison_{stamp}.md")
    if out.exists():
        parser.error(f"output already exists; select a new path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    sys.stdout.write(f"{out}\n")


if __name__ == "__main__":
    main()
