"""Search dispatch helpers leveraging the local runtime SearchTool."""

from __future__ import annotations

import logging
from threading import local
from typing import Any, Optional, Tuple

from config import Configuration
from runtime.search import SearchTool
from utils import (
    deduplicate_and_format_sources,
    format_sources,
    get_config_value,
)

logger = logging.getLogger(__name__)

MAX_TOKENS_PER_SOURCE = 2000
_worker = local()


def _search_tool() -> SearchTool:
    """Initialize a provider session on the first live dispatch in each worker."""
    if not hasattr(_worker, "tool"):
        _worker.tool = SearchTool(backend="hybrid")
    return _worker.tool


def dispatch_search(
    query: str,
    config: Configuration,
    loop_count: int,
) -> Tuple[dict[str, Any] | None, list[str], Optional[str], str]:
    """Execute configured search backend and normalise response payload."""
    search_api = get_config_value(config.search_api)

    raw_response = _search_tool().run(
        {
            "input": query,
            "backend": search_api,
            "mode": "structured",
            "fetch_full_page": config.fetch_full_page,
            "max_results": 5,
            "max_tokens_per_source": MAX_TOKENS_PER_SOURCE,
            "loop_count": loop_count,
        }
    )

    if isinstance(raw_response, str):
        raise RuntimeError("搜索后端未返回结构化结果")
    payload = raw_response
    notices = list(payload.get("notices") or [])

    backend_label = str(payload.get("backend") or search_api)
    answer_text = payload.get("answer")
    results = payload.get("results", [])

    if notices:
        for notice in notices:
            logger.info("Search notice (%s): %s", backend_label, notice)

    logger.info(
        "Search backend=%s resolved_backend=%s answer=%s results=%s",
        search_api,
        backend_label,
        bool(answer_text),
        len(results),
    )

    return payload, notices, answer_text, backend_label


def prepare_research_context(
    search_result: dict[str, Any] | None,
    answer_text: Optional[str],
    config: Configuration,
) -> tuple[str, str]:
    """Build structured context and source summary for downstream agents."""
    sources_summary = format_sources(search_result)
    context = deduplicate_and_format_sources(
        search_result or {"results": []},
        max_tokens_per_source=MAX_TOKENS_PER_SOURCE,
        fetch_full_page=config.fetch_full_page,
    )

    if answer_text:
        context = f"AI直接答案：\n{answer_text}\n\n{context}"

    return sources_summary, context
