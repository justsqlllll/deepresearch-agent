"""Tool primitives for the agent loop.

Replaces ``hello_agents.tools.ToolRegistry`` and ``SimpleAgent``'s private
``[TOOL_CALL:...]`` parser with a small, explicit, unit-testable version.

The wire format is unchanged and still the one the prompts are written against::

    [TOOL_CALL:note:{"action": "create", "title": "...", "content": "..."}]

Native function calling (``bind_tools``) is deliberately *not* used yet: the
prompts in ``prompts.py`` and the guidance built by ``services/notes.py`` spell
out the ``[TOOL_CALL:...]`` form, and mixing the two makes the model emit both.
Switching to native tool calls is a self-contained follow-up that requires
rewriting those prompt sites.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

TOOL_CALL_MARKER = "[TOOL_CALL:"

# ``key=value`` fallback, used when the model emits a non-JSON argument body
# (e.g. ``[TOOL_CALL:note:action=read,note_id=abc]``).
_KV_PAIR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^,]+)")


@dataclass(frozen=True)
class ToolCall:
    """One parsed ``[TOOL_CALL:...]`` expression."""

    name: str
    arguments: str
    original: str


@dataclass
class ToolResult:
    """Outcome of executing one tool call."""

    call: ToolCall
    parameters: dict[str, Any]
    result: str


class AgentTool:
    """Base class for tools the agent can invoke by name.

    Subclasses set ``name``/``description`` and implement ``run``, which takes
    the parsed argument dictionary and returns a human-readable string. The
    string is fed back to the model *and* surfaced to the frontend, so tools
    should report failures as text (conventionally prefixed with ``❌``) rather
    than raising.
    """

    name: str = ""
    description: str = ""

    def run(self, parameters: dict[str, Any]) -> str:  # pragma: no cover - abstract
        """Execute the tool and return its model-facing result text."""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        """Render as ``<AgentTool name>``."""
        return f"<AgentTool {self.name}>"


@dataclass
class ToolRegistry:
    """Name -> tool lookup shared by every agent in a run."""

    _tools: dict[str, AgentTool] = field(default_factory=dict)

    def register(self, tool: AgentTool) -> None:
        """Register ``tool`` under its own ``name`` (overwriting any previous one)."""
        if not tool.name:
            raise ValueError("Tool must define a non-empty name")
        self._tools[tool.name] = tool

    def get(self, name: str) -> AgentTool | None:
        """Return the tool registered under ``name``, or ``None``."""
        return self._tools.get(name)

    def names(self) -> list[str]:
        """Return the registered tool names, sorted."""
        return sorted(self._tools)

    def describe(self) -> str:
        """Render the tool catalogue for injection into a system prompt."""
        if not self._tools:
            return ""
        return "\n".join(
            f"- {tool.name}: {tool.description}" for tool in self._tools.values()
        )

    def __bool__(self) -> bool:
        """Return True when at least one tool is registered."""
        return bool(self._tools)

    def __len__(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Extract every ``[TOOL_CALL:name:arguments]`` expression from ``text``.

    The argument body may itself contain ``]`` (a JSON ``tags`` array, say), so
    the scanner tracks bracket depth and string quoting instead of stopping at
    the first closing bracket.
    """
    if not text or TOOL_CALL_MARKER not in text:
        return []

    calls: list[ToolCall] = []
    cursor = 0

    while True:
        begin = text.find(TOOL_CALL_MARKER, cursor)
        if begin == -1:
            break

        name_start = begin + len(TOOL_CALL_MARKER)
        colon = text.find(":", name_start)
        if colon == -1:
            break

        name = text[name_start:colon].strip()
        body_start = colon + 1
        position = body_start
        depth = 0
        in_string = False
        quote = ""
        body_end = -1

        while position < len(text):
            char = text[position]

            if in_string:
                if char == "\\":
                    position += 2
                    continue
                if char == quote:
                    in_string = False
            elif char in {'"', "'"}:
                in_string = True
                quote = char
            elif char == "[":
                depth += 1
            elif char == "]":
                if depth == 0:
                    body_end = position
                    break
                depth -= 1

            position += 1

        if body_end == -1:
            # Unterminated call (truncated stream): keep what we have and stop.
            logger.debug("Unterminated tool call at offset %d; ignoring tail", begin)
            tail = text[body_start:].strip()
            if name and tail:
                calls.append(ToolCall(name=name, arguments=tail, original=text[begin:]))
            break

        calls.append(
            ToolCall(
                name=name,
                arguments=text[body_start:body_end].strip(),
                original=text[begin : body_end + 1],
            )
        )
        cursor = body_end + 1

    return calls


def parse_tool_arguments(arguments: str) -> dict[str, Any]:
    """Parse a tool-call argument body into a dictionary.

    JSON is the documented format; a ``key=value`` scan is kept as a fallback so
    a model that emits ``action=read,note_id=abc`` still gets its call executed.
    """
    body = (arguments or "").strip()
    if not body:
        return {}

    if body.startswith("{"):
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            logger.warning("Tool arguments are not valid JSON (%s): %s", exc, body[:200])
        else:
            if isinstance(payload, dict):
                return payload

    fallback: dict[str, Any] = {}
    for key, raw_value in _KV_PAIR_RE.findall(body):
        fallback[key] = raw_value.strip().strip('"').strip("'")
    return fallback


def strip_tool_calls(text: str) -> str:
    """Remove every ``[TOOL_CALL:...]`` expression from ``text``."""
    if not text or TOOL_CALL_MARKER not in text:
        return text

    result = text
    for call in parse_tool_calls(text):
        result = result.replace(call.original, "")
    return result


__all__ = [
    "AgentTool",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "parse_tool_arguments",
    "parse_tool_calls",
    "strip_tool_calls",
]
