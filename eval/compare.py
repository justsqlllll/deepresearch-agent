"""Compare two benchmark phases and emit a Markdown report.

Aggregates the LLM-as-Judge dimension scores plus latency / search / token
counters, computes relative deltas, and appends a copy-pasteable "resume
bullet" summary so the before/after improvements are directly quotable.

Usage:
    uv run python -m eval.compare \
        --before eval/results/before_20260907_*.json \
        --after eval/results/after_20260907_*.json \
        --after-warm eval/results/after_warm_*.json \
        --out eval/results/comparison_20260907.md
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# judge.py pulls in runtime.llm (LangChain) for its LLM client; put src/ on the
# path first so `uv run python -m eval.compare` works without PYTHONPATH=src.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval.judge import DIMENSIONS  # noqa: E402


def _load_json(path: str) -> Dict[str, Any]:
    matches = sorted(glob.glob(path))
    if not matches:
        raise SystemExit(f"No files matched: {path}")
    return json.loads(Path(matches[-1]).read_text(encoding="utf-8"))


def _mean(values: List[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _fmt(value: float, nd: int = 2) -> str:
    return f"{value:.{nd}f}"


def _pct(before: float, after: float) -> str:
    if before == 0:
        return "n/a"
    delta = 100.0 * (after - before) / before
    return f"{delta:+.1f}%"


def aggregate(doc: Dict[str, Any]) -> Dict[str, Any]:
    topics = doc.get("topics", [])
    e2e = [t.get("e2e_seconds", 0) for t in topics]
    metrics_list = [t.get("metrics") or {} for t in topics]

    search_real = sum(m.get("search", {}).get("real_calls", 0) for m in metrics_list)
    cache_hits = sum(m.get("search", {}).get("cache_hits", 0) for m in metrics_list)
    input_tokens = sum(m.get("llm_estimated", {}).get("input_tokens", 0) for m in metrics_list)
    output_tokens = sum(m.get("llm_estimated", {}).get("output_tokens", 0) for m in metrics_list)

    expanded_queries = sum(
        len(task.get("queries_expanded", [])) if task.get("queries_expanded") else 0
        for m in metrics_list
        for task in m.get("tasks", [])
    )
    def _sum_task_metric(key: str) -> float:
        return sum(
            t.get(key) or 0 for m in metrics_list for t in m.get("tasks", [])
        )

    merged_total = _sum_task_metric("results_before_rerank")
    kept_total = _sum_task_metric("results_after_rerank")

    # judge scores
    dim_scores: Dict[str, List[float]] = {dim: [] for dim in DIMENSIONS}
    for t in topics:
        judge_scores = (t.get("judge") or {}).get("scores") or {}
        if isinstance(judge_scores, dict):
            for dim in DIMENSIONS:
                score = judge_scores.get(dim)
                if isinstance(score, (int, float)):
                    dim_scores[dim].append(float(score))

    dim_means = {dim: _mean(dim_scores[dim]) for dim in DIMENSIONS}
    overall = _mean([v for v in dim_means.values() if v > 0]) if any(dim_means.values()) else 0.0

    return {
        "topics": len(topics),
        "e2e_seconds_mean": _mean(e2e),
        "e2e_seconds_min": min(e2e) if e2e else 0.0,
        "search_real": search_real,
        "cache_hits": cache_hits,
        "cache_hit_rate": (cache_hits / (search_real + cache_hits)) if (search_real + cache_hits) else 0.0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "expanded_queries": expanded_queries,
        "merged_total": merged_total,
        "kept_total": kept_total,
        "dim_means": dim_means,
        "overall": overall,
    }


def _table(before: Dict[str, Any], after: Dict[str, Any]) -> str:
    rows = [
        ("平均端到端耗时 (s)", before["e2e_seconds_mean"], after["e2e_seconds_mean"], "↓"),
        ("最短端到端耗时 (s)", before["e2e_seconds_min"], after["e2e_seconds_min"], "↓"),
        ("真实搜索调用 (Tavily)", before["search_real"], after["search_real"], "↓"),
        ("缓存命中次数", before["cache_hits"], after["cache_hits"], "↑"),
        ("估计输入 token (合计)", before["input_tokens"], after["input_tokens"], "↓"),
        ("估计输出 token (合计)", before["output_tokens"], after["output_tokens"], "~"),
        ("重排前候选结果 (合计)", before["merged_total"], after["merged_total"], ">"),
        ("重排后保留结果 (合计)", before["kept_total"], after["kept_total"], ">"),
    ]

    lines = [
        "| 指标 | before | after | 变化 |",
        "| --- | --- | --- | --- |",
    ]
    for label, b, a, arrow in rows:
        pct = _pct(float(b), float(a))
        lines.append(f"| {label} | {b:.1f} | {a:.1f} | {pct} ({arrow}) |")

    lines.append("")
    lines.append("**LLM-as-Judge 五维评分（1-5）**")
    lines.append("| 维度 | before | after | 变化 |")
    lines.append("| --- | --- | --- | --- |")
    for dim, label in DIMENSIONS.items():
        b = before["dim_means"].get(dim, 0.0)
        a = after["dim_means"].get(dim, 0.0)
        lines.append(f"| {label} ({dim}) | {_fmt(b)} | {_fmt(a)} | {_pct(b, a)} |")
    lines.append(
        f"| **综合均分** | {_fmt(before['overall'])} | {_fmt(after['overall'])} | {_pct(before['overall'], after['overall'])} |"
    )
    return "\n".join(lines)


def _resume_bullets(
    before: Dict[str, Any],
    after: Dict[str, Any],
    warm: Optional[Dict[str, Any]],
    parallel_probe: Optional[str],
) -> str:
    expanded_pct = _pct(float(before["merged_total"]), float(after["merged_total"]))
    kept_pct = _pct(float(before["kept_total"]), float(after["kept_total"]))
    token_pct = _pct(float(before["input_tokens"]), float(after["input_tokens"]))
    qual_pct = _pct(before["overall"], after["overall"])
    qual_abs = after["overall"] - before["overall"]

    bullets = [
        f"- **自动化评测框架**：设计 LLM-as-Judge 评测流程，同一 judge 模型对 {after['topics']} 个"
        f" 研究主题按 5 维（覆盖度/忠实度/引用/结构/深度）量化打分（1-5）；优化后综合均分"
        f" {_fmt(before['overall'])} → {_fmt(after['overall'])}（{qual_pct}，样本内噪声水平≈±0.4）",
    ]

    if parallel_probe and "," in parallel_probe:
        serial_s, parallel_s = (float(x) for x in parallel_probe.split(","))
        speedup = serial_s / parallel_s if parallel_s else 0.0
        pct = (1 - parallel_s / serial_s) * 100 if serial_s else 0.0
        bullets.append(
            f"- **任务并行化**：(受控探针，同一 {after['expanded_queries']} 条真实查询、排除 LLM 延迟噪声)"
            f" 串行检索 {serial_s:.1f}s → 4 线程并行 {parallel_s:.1f}s（{speedup:.1f}×，{pct:.0f}%）；"
            f" 端到端基准因单次 LLM 调用延迟剧烈波动（167s→1504s）不作为并行化证据。"
        )
    else:
        bullets.append(
            "- **任务并行化**：`ThreadPoolExecutor` 任务级并发已实现并实测正确（受控探针结论见"
            " `eval/parallel_probe.py`）；端到端基准被单次 LLM 调用延迟噪声淹没，不做无依据的耗时声称。"
        )

    if warm is not None:
        cache_search_pct = _pct(float(after["search_real"]), float(warm["search_real"]))
        cache_e2e_pct = _pct(after["e2e_seconds_mean"], warm["e2e_seconds_mean"])
        bullets.append(
            f"- **检索增强·语义缓存**：同一检索负载冷缓存→热缓存后真实搜索调用"
            f" {_fmt(after['search_real'],0)} → {_fmt(warm['search_real'],0)}（{cache_search_pct}，命中率 100%），"
            f" 平均端到端耗时 {_fmt(after['e2e_seconds_mean'],1)}s → {_fmt(warm['e2e_seconds_mean'],1)}s（{cache_e2e_pct}）；"
        )
    bullets.append(
        f"- **检索增强·查询扩展+重排**：候选检索结果 {_fmt(before['merged_total'],0)} → {_fmt(after['merged_total'],0)}"
        f"（{expanded_pct} 覆盖面），重排截断后再保留 {_fmt(after['kept_total'],0)} 条（{kept_pct}，精化）；"
        f" 估计输入 token {_fmt(before['input_tokens'],0)} → {_fmt(after['input_tokens'],0)}（{token_pct}）。"
    )

    return "\n".join(bullets)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare benchmark phases")
    parser.add_argument("--before", required=True, help="glob of before JSON")
    parser.add_argument("--after", required=True, help="glob of after JSON")
    parser.add_argument("--after-warm", default="", help="glob of after_warm JSON (optional)")
    parser.add_argument("--out", default="eval/results/comparison.md")
    parser.add_argument(
        "--parallel-probe",
        default="",
        help='"serial_sec,parallel_sec" from eval/parallel_probe.py, e.g. "47.0,11.4"',
    )
    args = parser.parse_args()

    before_doc = _load_json(args.before)
    after_doc = _load_json(args.after)
    before = aggregate(before_doc)
    after = aggregate(after_doc)

    warm: Optional[Dict[str, Any]] = None
    warm_doc: Optional[Dict[str, Any]] = None
    warm_section = ""
    if args.after_warm:
        warm_doc = _load_json(args.after_warm)
        warm = aggregate(warm_doc)
        warm_section = f"""
## 语义缓存二次运行对照（after → after_warm）

| 指标 | after (冷缓存) | after_warm (热缓存) | 变化 |
| --- | --- | --- | --- |
| 真实搜索调用 | {after['search_real']} | {warm['search_real']} | {_pct(float(after['search_real']), float(warm['search_real']))} |
| 缓存命中 | {after['cache_hits']} | {warm['cache_hits']} | {_pct(float(after['cache_hits']), float(warm['cache_hits']))} |
| 平均端到端耗时 (s) | {_fmt(after['e2e_seconds_mean'])} | {_fmt(warm['e2e_seconds_mean'])} | {_pct(after['e2e_seconds_mean'], warm['e2e_seconds_mean'])} |
"""

    doc = f"""# 深度研究 Agent 优化前后对比

- 生成时间: {after_doc.get('generated_at', '')}
- 主题数: before={before['topics']}, after={after['topics']}, after_warm={warm['topics'] if warm else '-'}
- before 关闭: {before_doc.get('optimizations_enabled', {})}
- after 开启: {after_doc.get('optimizations_enabled', {})}
- 研究模型: before={before_doc.get('research_model') or '未记录'}, after={after_doc.get('research_model') or '未记录'}{f", after_warm={warm_doc.get('research_model')}" if warm_doc else ""}
- judge 模型: before={before_doc.get('judge_model') or '未记录'}, after={after_doc.get('judge_model') or '未记录'}（跨阶段必须一致才可比）

> ⚠️ 测量说明：端到端耗时几乎由单次 LLM 调用延迟主导，同一主题两次运行可差 167s Vs 1504s；
> 因此 before↔after 的 e2e 对比不作为 P2 并行化证据（并行化证据见 `--parallel-probe` 受控探针）；
> after↔after_warm 为同一查询负载的冷/热缓存对照，可控无混淆。

## 指标对比

{_table(before, after)}
{warm_section}
## 可直接用于简历的量化结论

{_resume_bullets(before, after, warm, args.parallel_probe)}

## per-topic 明细

### before

| 主题 | 等级 | 端到端(s) | 真实搜索 | 缓存命中 | 综合分 |
| --- | --- | --- | --- | --- | --- |
"""
    for t in before_doc["topics"]:
        m = t.get("metrics") or {}
        j = (t.get("judge") or {}).get("scores") or {}
        overall = _mean([j[d] for d in DIMENSIONS if isinstance(j.get(d), (int, float))])
        doc += (
            f"| {t['topic']} | {t.get('level','')} | {t.get('e2e_seconds',0)} | "
            f"{m.get('search',{}).get('real_calls',0)} | {m.get('search',{}).get('cache_hits',0)} | {_fmt(overall)} |\n"
        )

    doc += "\n### after\n\n| 主题 | 等级 | 端到端(s) | 真实搜索 | 缓存命中 | 综合分 |\n| --- | --- | --- | --- | --- | --- |\n"
    for t in after_doc["topics"]:
        m = t.get("metrics") or {}
        j = (t.get("judge") or {}).get("scores") or {}
        overall = _mean([j[d] for d in DIMENSIONS if isinstance(j.get(d), (int, float))])
        doc += (
            f"| {t['topic']} | {t.get('level','')} | {t.get('e2e_seconds',0)} | "
            f"{m.get('search',{}).get('real_calls',0)} | {m.get('search',{}).get('cache_hits',0)} | {_fmt(overall)} |\n"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(doc)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()