"""Logical call accounting for LangChain completions, including empty usage chunks."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from runtime.llm import ResearchLLM, _UsageAwareChatOpenAI


def _with_client(client):
    llm = ResearchLLM(model="scripted", api_key="unused")
    llm._clients[0.0] = client
    return llm


def test_cancel_stops_active_provider_stream_and_suppresses_next_model_call():
    closed = Event()

    def chunks(*args):
        try:
            while True:
                yield AIMessageChunk(content="x")
        finally:
            closed.set()

    client = Mock()
    client.stream.side_effect = chunks
    llm = _with_client(client)
    llm.cancel_event = Event()
    stream = llm.stream([])
    assert next(stream) == "x"
    llm.cancel_event.set()
    with pytest.raises(InterruptedError):
        next(stream)
    assert closed.is_set()
    with pytest.raises(InterruptedError):
        llm.invoke([])
    client.invoke.assert_not_called()
    assert llm.usage_summary()["failed_calls"] == llm.usage_summary()["started_calls"] == 1


def test_zero_tokens_require_both_counters_and_missing_calls_leave_coverage_partial():
    normalized = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    client = Mock()
    client.invoke.side_effect = [
        AIMessage(content="empty"),
        AIMessage(
            content="partial",
            usage_metadata=normalized,
            response_metadata={"token_usage": {"prompt_tokens": 0}},
        ),
        AIMessage(content="zero", usage_metadata=normalized),
        RuntimeError("unavailable"),
    ]
    llm = _with_client(client)
    for expected in ("empty", "partial"):
        assert llm.invoke([]) == expected
        assert llm.usage_summary()["output_tokens"] is None
    assert llm.invoke([]) == "zero"
    with pytest.raises(RuntimeError):
        llm.invoke([])
    assert llm.usage_summary() == dict(
        started_calls=4,
        completed_calls=3,
        failed_calls=1,
        covered_calls=1,
        input_tokens=0,
        output_tokens=0,
        complete=False,
    )


@pytest.mark.parametrize("mode", ["invoke", "stream"])
@pytest.mark.parametrize(
    "usage,expected",
    [
        ({"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}, (4, 2)),
        ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, (0, 0)),
        ({"prompt_tokens": 0, "total_tokens": 0}, (None, None)),
    ],
)
def test_pinned_adapter_preserves_wire_counters(mode, usage, expected):
    def respond(request):
        body = json.loads(request.content)
        outer = {"id": "chatcmpl-test", "created": 1, "model": "scripted"}
        if mode == "invoke":
            return httpx.Response(
                200,
                json={
                    **outer,
                    "object": "chat.completion",
                    "usage": usage,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "text"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        assert body["stream_options"] == {"include_usage": True}
        parts = [
            {
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "text"}}
                ]
            },
            {"choices": [], "usage": usage},
        ]
        events = [
            json.dumps({**outer, "object": "chat.completion.chunk", **part})
            for part in parts
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {event}\n\n" for event in [*events, "[DONE]"]),
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        chat = _UsageAwareChatOpenAI(
            model="scripted",
            api_key="unused",
            base_url="https://model.invalid/v1",
            http_client=transport,
            stream_usage=True,
        )
        llm = _with_client(chat)
        messages = [{"role": "user", "content": "hello"}]
        result = (
            llm.invoke(messages) if mode == "invoke" else "".join(llm.stream(messages))
        )
        assert result == "text"
        snapshot = llm.usage_summary()
        assert (snapshot["input_tokens"], snapshot["output_tokens"]) == expected
        assert snapshot["complete"] == (expected[0] is not None)


def test_stream_cancel_and_error_never_count_partial_usage():
    reported = AIMessageChunk(
        content="partial",
        usage_metadata={
            "input_tokens": 6,
            "output_tokens": 3,
            "total_tokens": 9,
        },
    )

    def interrupted(*args):
        yield reported
        raise RuntimeError("lost stream")

    client = Mock()
    client.stream.side_effect = interrupted
    llm = _with_client(client)
    stream = llm.stream([])
    assert llm.usage_summary()["started_calls"] == 0
    assert next(stream) == "partial"
    assert llm.usage_summary()["completed_calls"] == 0
    stream.close()
    with pytest.raises(RuntimeError):
        list(llm.stream([]))
    assert llm.usage_summary() == dict(
        started_calls=2,
        completed_calls=0,
        failed_calls=2,
        covered_calls=0,
        input_tokens=None,
        output_tokens=None,
        complete=False,
    )


def test_reset_isolates_old_inflight_calls_and_new_concurrent_calls():
    llm = _with_client(
        Mock(
            stream=Mock(return_value=iter([AIMessageChunk(content="partial")])),
            invoke=Mock(
                return_value=AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": 2,
                        "output_tokens": 0,
                        "total_tokens": 2,
                    },
                )
            ),
        )
    )
    old = llm.stream([])
    next(old)
    llm.reset_usage()
    old.close()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: llm.invoke([]), range(48)))
    assert llm.usage_summary() == dict(
        started_calls=48,
        completed_calls=48,
        covered_calls=48,
        failed_calls=0,
        input_tokens=96,
        output_tokens=0,
        complete=True,
    )


def test_requesting_stream_usage_is_optional():
    for requested in (False, True):
        llm = ResearchLLM(model="scripted", api_key="unused", stream_usage=requested)
        assert llm._client_for(0).stream_usage is requested
