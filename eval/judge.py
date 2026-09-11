"""LLM-as-Judge: scores a generated research report on 5 quality dimensions.

Each dimension is rated 1-5 using explicit rubrics. The judge reads only the
report text (fidelity/citation also reference the source list), never the
pipeline internals, so it stays an independent evaluator.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from runtime.llm import ResearchLLM

from services.text_processing import extract_json_payload

logger = logging.getLogger(__name__)

DIMENSIONS: dict[str, str] = {
    "coverage": "信息覆盖度",
    "fidelity": "忠实度 / 防幻觉",
    "citation": "引用质量",
    "structure": "结构条理",
    "depth": "分析深度",
}

_JUDGE_SYSTEM_PROMPT = (
    "你是一名严格、客观的研究报告评审专家。你会收到一篇研究报告及其参考来源，"
    "请依据评分准则逐维打分，并给出简短理由。只输出一个 JSON 对象，不要输出其它内容。"
)

_RUBRIC = """
【研究主题】
{topic}

【评分维度与准则】（1=非常差，3=一般，5=优秀）
- coverage 信息覆盖度：是否覆盖主题的重要方面与关键事实，有无明显遗漏
- fidelity 忠实度/防幻觉：陈述是否都能在给定来源中找到支持；有无凭空编造、张冠李戴
- citation 引用质量：信息是否按来源可追溯（标题/链接/任务编号），引用是否密集且相关
- structure 结构条理：分节是否清晰、逻辑递进顺畅、易读易检索
- depth 分析深度：是罗列事实还是有对比、归因、权衡与洞察

【输出格式】
{{
  "scores": {{"coverage": 1-5, "fidelity": 1-5, "citation": 1-5, "structure": 1-5, "depth": 1-5}},
  "rationale": {{"coverage": "…", "fidelity": "…", "citation": "…", "structure": "…", "depth": "…"}}
}}
"""


def _clip_sources(sources_text: str, max_chars: int = 4000) -> str:
    if len(sources_text) <= max_chars:
        return sources_text
    return sources_text[:max_chars] + "\n… [来源列表已截断]"


def _safe_int(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return max(1, min(5, number))


def _parse_scores(raw: str) -> Optional[Dict[str, Any]]:
    """Extract ``{"scores": {...}, "rationale": {...}}`` with graceful fallbacks."""
    payload = extract_json_payload(raw or "")
    if isinstance(payload, dict):
        return payload
    return None


def build_judge_prompt(topic: str, report: str, sources_text: str) -> list[dict[str, str]]:
    user_prompt = (
        _RUBRIC.format(topic=topic)
        + "\n\n===== 参考来源 =====\n"
        + _clip_sources(sources_text)
        + "\n\n===== 研究报告 =====\n"
        + (report or "(空报告)")
    )
    return [
        {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


class JudgeService:
    """Scores reports using the configured LLM with a 1-5 rubric (temperature 0)."""

    def __init__(self, llm: ResearchLLM, *, retries: int = 1) -> None:
        self._llm = llm
        self._retries = retries

    def judge(
        self,
        topic: str,
        report: str,
        sources_text: str,
    ) -> Dict[str, Any]:
        messages = build_judge_prompt(topic, report, sources_text)
        raw: str = ""
        for attempt in range(self._retries + 1):
            try:
                raw = self._llm.invoke(messages, temperature=0.0)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Judge LLM call failed (attempt %d): %s", attempt + 1, exc)
                raw = ""
            parsed = _parse_scores(raw)
            if parsed is not None and isinstance(parsed.get("scores"), dict):
                break
            messages = messages + [
                {
                    "role": "user",
                    "content": (
                        "你上一条输出无法解析为 JSON，请重新输出严格符合指定格式的 JSON 对象："
                        '{"scores": {...}, "rationale": {...}}'
                    ),
                }
            ]
        else:
            parsed = None

        scores = parsed.get("scores") if isinstance(parsed, dict) else {}
        rationale = parsed.get("rationale") if isinstance(parsed, dict) else {}

        normalized_scores: dict[str, int] = {
            dim: _safe_int(scores.get(dim)) for dim in DIMENSIONS
        }
        if any(value == 0 for value in normalized_scores.values()):
            logger.warning("Judge scores partially missing/out-of-range: %s", scores)

        return {
            "topic": topic,
            "scores": normalized_scores,
            "rationale": {
                dim: (str(rationale.get(dim)) if isinstance(rationale, dict) else "")
                for dim in DIMENSIONS
            },
            "raw_judge_output": raw,
        }