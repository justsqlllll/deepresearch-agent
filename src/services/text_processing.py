"""Utility helpers for normalizing agent generated text."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

_TOOL_CALL_RE = re.compile(r"\[TOOL_CALL:[^\]]+\]")


def strip_tool_calls(text: str) -> str:
    """Remove tool markers from generated text."""
    if not text:
        return text

    return _TOOL_CALL_RE.sub("", text)


def extract_json_payload(text: str) -> Optional[Any]:
    """Best-effort extraction of a JSON object/array embedded in free text.

    Decode an object or array in its original order, including fenced JSON.
    """
    if not text:
        return None

    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
            return value
        except json.JSONDecodeError:
            continue

    return None


def extract_string_list(text: str) -> list[str]:
    """Extract a list of strings from a JSON array (or ``{"queries": [...]}``)."""
    payload = extract_json_payload(text)
    if isinstance(payload, dict):
        for key in ("queries", "query", "items"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                payload = candidate
                break
    if isinstance(payload, list):
        return [item.strip() for item in payload if isinstance(item, str) and item.strip()]
    return []

