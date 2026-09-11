"""Utility helpers for normalizing agent generated text."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

_TOOL_CALL_RE = re.compile(r"\[TOOL_CALL:[^\]]+\]")


def strip_tool_calls(text: str) -> str:
    """移除文本中的工具调用标记。"""

    if not text:
        return text

    return _TOOL_CALL_RE.sub("", text)


def extract_json_payload(text: str) -> Optional[Any]:
    """Best-effort extraction of a JSON object/array embedded in free text.

    Tries the outermost brace/parens pair first, then falls back to the outermost
    bracket pair. Used by the query expander and eval judge to parse structured
    LLM output reliably.
    """

    if not text:
        return None

    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = text.find(open_char)
        end = text.rfind(close_char)
        if start == -1 or end == -1 or end <= start:
            continue
        candidate = text[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    return None


def extract_string_list(text: str) -> list[str]:
    """Extract a list of strings from a JSON array (or ``{"queries": [...]}``)."""

    payload = extract_json_payload(text)
    if isinstance(payload, list):
        return [str(item).strip() for item in payload if str(item).strip()]
    if isinstance(payload, dict):
        for key in ("queries", "query", "items"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                return [str(item).strip() for item in candidate if str(item).strip()]
    return []

