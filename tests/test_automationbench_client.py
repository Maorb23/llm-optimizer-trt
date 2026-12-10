"""Actual HTTP transport parsing, independent of optional benchmark dependencies."""

import asyncio
import json

import httpx
import pytest

from llm_optimizer.experiment.v4.automationbench_client import ToolStream, stream_chat


def event(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


def test_fragmented_tool_calls_and_reasoning_are_timed():
    stream = ToolStream(10)
    stream.feed(event({"role": "assistant"}), 10.1)
    stream.feed(event({"reasoning_content": "think"}), 10.2)
    stream.feed(
        event(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "function": {"name": "set_", "arguments": '{"id":'},
                    }
                ]
            }
        ),
        10.3,
    )
    stream.feed(
        event(
            {
                "tool_calls": [
                    {"index": 0, "function": {"name": "phone", "arguments": '"003"}'}},
                    {
                        "index": 1,
                        "id": "call_2",
                        "function": {"name": "notify", "arguments": "{}"},
                    },
                ]
            },
            "tool_calls",
        ),
        10.5,
    )
    stream.feed(
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 4}}, 10.6
    )
    message, metrics = stream.result(10.7)
    assert message["content"] is None
    assert message["reasoning_content"] == "think"
    assert message["tool_calls"][0]["function"] == {
        "name": "set_phone",
        "arguments": '{"id":"003"}',
    }
    assert len(message["tool_calls"]) == 2
    assert metrics["ttft_s"] == pytest.approx(0.2)
    assert metrics["tpot_s"] == pytest.approx(0.1)
    assert metrics["chunk_intervals_s"] == pytest.approx([0.1, 0.2])
    assert metrics["latency_s"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    "usage,finish",
    [
        (None, "stop"),
        ({"prompt_tokens": 1}, "stop"),
        ({"prompt_tokens": 1, "completion_tokens": -1}, "stop"),
        ({"prompt_tokens": 1, "completion_tokens": 1}, None),
    ],
)
def test_rejects_missing_authoritative_accounting(usage, finish):
    stream = ToolStream(0)
    stream.feed(event({"content": "text"}, finish), 0.1)
    stream.feed({"choices": [], "usage": usage}, 0.2)
    with pytest.raises(ValueError):
        stream.result(0.3)


def test_tool_only_response_and_single_token_tpot():
    stream = ToolStream(0)
    stream.feed(
        event(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "a",
                        "function": {"name": "write", "arguments": "{}"},
                    }
                ]
            },
            "tool_calls",
        ),
        0.1,
    )
    stream.feed({"usage": {"prompt_tokens": 5, "completion_tokens": 1}}, 0.2)
    _, metrics = stream.result(0.3)
    assert metrics["tpot_s"] is None


@pytest.mark.parametrize("done", [True, False])
def test_http_sse_comments_usage_and_truncated_connection(done):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        body = (
            ": keepalive\n\n"
            + "\n\n".join(
                "data: " + json.dumps(v)
                for v in [
                    event({"content": "ok"}, "stop"),
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    },
                ]
            )
            + "\n\n"
        )
        if done:
            body += "data: [DONE]\n\n"
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await stream_chat(
                client, "http://local/v1/chat/completions", {"stream": True}
            )

    if done:
        message, metrics = asyncio.run(run())
        assert message["content"] == "ok"
        assert metrics["usage"]["completion_tokens"] == 2
    else:
        with pytest.raises(ValueError, match="without"):
            asyncio.run(run())
    assert len(calls) == 1  # no automatic retries
