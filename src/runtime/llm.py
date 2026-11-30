"""LLM access layer backed by LangChain's ``ChatOpenAI``.

Replaces ``hello_agents.HelloAgentsLLM``. The public surface deliberately keeps
the same two-method contract the rest of the codebase already speaks:

* ``invoke(messages, temperature=...) -> str`` — one-shot completion
* ``stream(messages, temperature=...) -> Iterator[str]`` — token stream

Both take the plain ``[{"role": ..., "content": ...}]`` dictionaries that the
services build, so no caller needs to know about LangChain message objects.

The usage ledger counts logical facade calls. A partial stream, a failed call,
or a provider that omits usage cannot establish a complete token total.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI
from openai import APITimeoutError

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 60
MODEL_TIMEOUT_ERRORS = (APITimeoutError, TimeoutError)


@dataclass
class _Usage:
    started: int = 0
    completed: int = 0
    failed: int = 0
    covered: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class _UsageAwareChatOpenAI(ChatOpenAI):
    """Preserve provider counters before LangChain fills missing stream fields with zero."""

    def _convert_chunk_to_generation_chunk(
        self, chunk, default_chunk_class, base_generation_info
    ):
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation is not None and chunk.get("usage") is not None:
            # The pinned adapter keeps raw token_usage on invoke responses but
            # otherwise keeps only its normalized usage_metadata on stream chunks.
            generation.message.response_metadata["token_usage"] = chunk["usage"]
        return generation


def _usage_pair(message: Any) -> tuple[int, int] | None:
    metadata = getattr(message, "response_metadata", {}) or {}
    if "token_usage" in metadata:
        usage = metadata["token_usage"]
        keys = ("prompt_tokens", "completion_tokens")
    else:
        usage = getattr(message, "usage_metadata", None)
        keys = ("input_tokens", "output_tokens")
    if not isinstance(usage, dict):
        return None
    in_count, out_count = (usage.get(key) for key in keys)
    if (
        type(in_count) is not int
        or type(out_count) is not int
        or min(in_count, out_count) < 0
    ):
        return None
    return in_count, out_count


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
        stream_usage: bool = False,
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
        self._stream_usage = stream_usage
        self._lock = threading.Lock()
        self._clients: dict[float, ChatOpenAI] = {}
        self._usage = _Usage()
        self.cancel_event: threading.Event | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def invoke(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
    ) -> str:
        """Return the assistant text for ``messages``."""
        window = self._start_call()
        try:
            response = self._client_for(temperature).invoke(_to_messages(messages))
            text = content_to_text(getattr(response, "content", response))
            usage = _usage_pair(response)
        except BaseException:
            self._finish_call(window, completed=False)
            raise
        self._finish_call(window, completed=True, usage=usage)
        return text

    def stream(
        self,
        messages: Sequence[dict[str, Any]],
        temperature: float | None = None,
    ) -> Iterator[str]:
        """Yield assistant text chunks for ``messages`` as they arrive."""
        window = self._start_call()
        usage = None
        completed = False
        try:
            chunks = self._client_for(temperature).stream(_to_messages(messages))
            try:
                for chunk in chunks:
                    self._check_cancelled()
                    if getattr(
                        chunk, "usage_metadata", None
                    ) is not None or "token_usage" in (
                        getattr(chunk, "response_metadata", {}) or {}
                    ):
                        # OpenAI-compatible streams report request totals. A repeated
                        # usage packet is a newer snapshot of this same completion.
                        usage = _usage_pair(chunk)
                    text = content_to_text(getattr(chunk, "content", ""))
                    if text:
                        yield text
            finally:
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()
            completed = True
        finally:
            self._finish_call(window, completed=completed, usage=usage)

    def reset_usage(self) -> None:
        """Start a new measurement window. Already-started calls finish in their old window."""
        with self._lock:
            self._usage = _Usage()

    def usage_summary(self) -> dict[str, int | bool | None]:
        """Snapshot observed tokens from completed, fully reported calls in this window."""
        with self._lock:
            usage = self._usage
            return {
                "started_calls": usage.started,
                "completed_calls": usage.completed,
                "failed_calls": usage.failed,
                "covered_calls": usage.covered,
                "input_tokens": usage.input_tokens if usage.covered else None,
                "output_tokens": usage.output_tokens if usage.covered else None,
                "complete": usage.started > 0 and usage.covered == usage.started,
            }

    def _start_call(self) -> _Usage:
        self._check_cancelled()
        with self._lock:
            self._usage.started += 1
            return self._usage

    def _check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise InterruptedError("研究已停止")

    def _finish_call(
        self, window: _Usage, *, completed: bool, usage: tuple[int, int] | None = None
    ) -> None:
        with self._lock:
            if not completed:
                window.failed += 1
                return
            window.completed += 1
            if usage is not None:
                window.covered += 1
                window.input_tokens += usage[0]
                window.output_tokens += usage[1]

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
            "stream_usage": self._stream_usage,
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
        return _UsageAwareChatOpenAI(**kwargs)


__all__ = ["ResearchLLM", "content_to_text"]
