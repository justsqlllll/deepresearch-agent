"""Query expansion: turn one task query into several complementary sub-queries.

A single search query rarely covers every aspect of a research intent. The
expander asks the LLM (a cheap, direct ``invoke`` — no tool calling overhead)
to produce additional standalone queries attacking the intent from different
angles, then the retrieval pipeline searches them all in parallel/sequence and
merges the results.

The original query is always kept first, so enabling expansion never loses the
user-authored phrasing.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from services.cache import normalize_query
from services.text_processing import extract_string_list

if TYPE_CHECKING:
    from config import Configuration
    from runtime.llm import ResearchLLM

logger = logging.getLogger(__name__)

_EXPANSION_SYSTEM_PROMPT = (
    "你是一名检索策略专家，擅长把研究意图拆解为互补的独立搜索查询。"
    "只输出 JSON 字符串数组，不要输出任何解释或 Markdown。"
)

_EXPANSION_INSTRUCTION = """
研究主查询：{query}
研究任务意图：{intent}

请生成恰好 {count} 个互补的检索查询：
1. 第 1 个必须是原查询本身。
2. 其余从不同角度切入：子领域、关键实体、对比项、时间维度、英文/中文关键词变体等，尽可能覆盖该意图的各个侧面。
3. 每个查询必须独立可搜索、具体、彼此避免重复。

按要求输出 JSON 数组，例如：
["原查询", "补充查询2", "补充查询3"]
""".strip()


class QueryExpander:
    """Expands a task query into additional sub-queries using the shared LLM."""

    def __init__(self, llm: ResearchLLM, config: Configuration) -> None:
        """Use the run's language model and query budget."""
        self._llm = llm
        self._config = config

    def expand(self, query: str, intent: str) -> tuple[list[str], float]:
        """Return ``(queries, elapsed_seconds)`` — original query always first."""
        count = max(1, int(self._config.expansion_queries))
        if count <= 1:
            return [query], 0.0

        prompt = _EXPANSION_INSTRUCTION.format(query=query, intent=intent, count=count)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": _EXPANSION_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        started = time.monotonic()
        try:
            raw = self._llm.invoke(messages, temperature=0.0)
        except Exception as exc:  # expander must never break the task
            logger.warning("Query expansion failed (%s), using original", type(exc).__name__)
            return [query], time.monotonic() - started

        elapsed = time.monotonic() - started
        candidates = extract_string_list(raw or "")
        queries = [query]
        seen = {normalize_query(query)}
        for candidate in candidates:
            key = normalize_query(candidate)
            if key and key not in seen:
                seen.add(key)
                queries.append(candidate)
                if len(queries) >= count:
                    break

        logger.info("Query expansion produced %d distinct queries", len(queries))

        return queries, elapsed
