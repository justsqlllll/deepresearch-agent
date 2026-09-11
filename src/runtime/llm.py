"""LLM access layer backed by LangChain's ``ChatOpenAI``.

Replaces ``hello_agents.HelloAgentsLLM``. The public surface deliberately keeps
the same two-method contract the rest of the codebase already speaks:

* ``invoke(messages, temperature=...) -> str`` — one-shot completion
* ``stream(messages, temperature=...) -> Iterator[str]`` — token stream

Both take the plain ``[{"role": ..., "content": ...}]`` dictionaries that the
services build, so no caller needs to know about LangChain message objects.

Two things the old wrapper needed a monkeypatch for are handled natively here:

* DashScope/Qwen send a trailing stream block whose ``choices`` list is empty
  (usage-only). ``patches.py`` existed solely to survive that; ``stream_usage``
  is disabled below so the endpoint has no reason to emit such a block.
* The debug prints on every call are gone — progress reporting is the SSE
  stream's job.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 60

_MESSAGE_FACTORIES: dict[str, type[BaseMessage]] = {
    "system": SystemMessage,
    "assistant": AIMessage,
    "user": HumanMessage,
}


def _to_messages(messages: Sequence[Any]) -> list[BaseMessage]:
    """Normalise a message sequence into LangChain message objects.

    Accepts both the OpenAI-style dicts the services build and ``BaseMessage``
    objects (which the agent passes straight through from graph state).
    """
    converted: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, BaseMessage):
            converted.append(message)
            continue
        role = str(message.get("role") or "user").lower()
        factory = _MESSAGE_FACTORIES.get(role, HumanMessage)
        converted.append(factory(content=message.get("content") or ""))
    return converted


def content_to_text(content: Any) -> str:
    """Flatten message content to plain text.

    LangChain models may return either a string or a list of content blocks
    (``[{"type": "text", "text": ...}, ...]``); both shapes show up across
    OpenAI-compatible providers, so callers get one normalised string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return "".join(parts)
    return str(content) if content else ""


class ResearchLLM:
    """``ChatOpenAI`` wrapper exposing the project's ``invoke``/``stream`` contract.

    A client is built lazily per temperature because LangChain chat models do not
    accept model parameters reliably as call-time kwargs; in practice every
    caller uses ``temperature=0.0``, so exactly one client is ever constructed.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout: float | None = None,
        max_retries: int = 2,
    ) -> None:
        """Record connection settings; clients are built lazily per temperature."""
        self.model = model
        self.temperature = temperature
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._base_url = base_url
        self._timeout = float(
            timeout or os.getenv("LLM_TIMEOUT") or DEFAULT_TIMEOUT_SECONDS
        )
        self._max_retries = max_retries
        self._lock = threading.Lock()
        self._clients: dict[float, ChatOpenAI] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def invoke(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
    ) -> str:
        """Return the assistant text for ``messages``."""
        client = self._client_for(temperature)
        response = client.invoke(_to_messages(messages))
        return content_to_text(getattr(response, "content", response))

    def stream(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
    ) -> Iterator[str]:
        """Yield assistant text chunks for ``messages`` as they arrive."""
        client = self._client_for(temperature)
        for chunk in client.stream(_to_messages(messages)):
            text = content_to_text(getattr(chunk, "content", ""))
            if text:
                yield text

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _client_for(self, temperature: float | None) -> ChatOpenAI:
        effective = self.temperature if temperature is None else float(temperature)
        with self._lock:
            client = self._clients.get(effective)
            if client is None:
                client = self._build_client(effective)
                self._clients[effective] = client
            return client

    def _build_client(self, temperature: float) -> ChatOpenAI:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "timeout": self._timeout,
            "max_retries": self._max_retries,
            # 关闭流式 usage 块：DashScope/Qwen 会在流末尾追加一个 choices 为空的
            # usage 块，旧版 hello_agents 写死 chunk.choices[0] 因此崩溃（见被删除的
            # patches.py）。不请求 usage 就不存在这个块。
            "stream_usage": False,
        }
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self._base_url:
            kwargs["base_url"] = self._base_url

        logger.debug(
            "Building ChatOpenAI client: model=%s base_url=%s temperature=%s timeout=%s",
            self.model,
            self._base_url or "default",
            temperature,
            self._timeout,
        )
        return ChatOpenAI(**kwargs)


__all__ = ["ResearchLLM", "content_to_text"]
