"""Tool-aware SSE transport. No AutomationBench/verifiers imports in the controller."""

from __future__ import annotations

import json
import time


class ToolStream:
    """Assemble indexed OpenAI tool-call fragments and retain chunk arrival times."""

    def __init__(self, started):
        self.started = started
        self.events = []
        self.content = []
        self.reasoning = []
        self.tools = {}
        self.finish = None
        self.usage = None

    def feed(self, event, now):
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if event.get("usage") is not None:
            self.usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("Only n=1 is supported")
            delta = choice.get("delta") or {}
            content = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            calls = delta.get("tool_calls") or []
            meaningful = bool(content or reasoning)
            self.content.append(content)
            self.reasoning.append(reasoning)
            for call in calls:
                index = call["index"]
                tool = self.tools.setdefault(
                    index,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if call.get("id"):
                    tool["id"] += call["id"]
                function = call.get("function") or {}
                for key in ("name", "arguments"):
                    fragment = function.get(key) or ""
                    tool["function"][key] += fragment
                    meaningful = meaningful or bool(fragment)
            if meaningful:
                self.events.append(now)
            self.finish = choice.get("finish_reason") or self.finish

    def result(self, ended):
        if self.finish not in {"stop", "length", "tool_calls"}:
            raise ValueError(f"Missing/unsupported finish reason: {self.finish!r}")
        if not self.events:
            raise ValueError("No generation payload in stream")
        usage = self.usage or {}
        for key in ("prompt_tokens", "completion_tokens"):
            if type(usage.get(key)) is not int or usage[key] < 0:
                raise ValueError(f"Missing authoritative {key}")
        tools = [self.tools[k] for k in sorted(self.tools)]
        if self.finish == "tool_calls" and not tools:
            raise ValueError("Tool-call finish without tool calls")
        if any(not t["id"] or not t["function"]["name"] for t in tools):
            raise ValueError("Incomplete tool-call identity")
        if len({t["id"] for t in tools}) != len(tools):
            raise ValueError("Duplicate tool-call IDs")
        message = {"role": "assistant", "content": "".join(self.content) or None}
        if tools:
            message["tool_calls"] = tools
        if self.reasoning and any(self.reasoning):
            message["reasoning_content"] = "".join(self.reasoning)
        tokens = usage["completion_tokens"]
        metric = {
            "started_s": self.started,
            "ended_s": ended,
            "latency_s": ended - self.started,
            "ttft_s": self.events[0] - self.started,
            "tpot_s": (self.events[-1] - self.events[0]) / (tokens - 1)
            if tokens > 1
            else None,
            "chunk_intervals_s": [b - a for a, b in zip(self.events, self.events[1:])],
            "itl_unit": "stream_chunk",
            "usage": usage,
            "finish_reason": self.finish,
            "error": None,
        }
        return message, metric


async def stream_chat(http, url, payload, *, headers=None):
    """One request, no retries. http is an httpx-compatible async client."""
    started = time.perf_counter()
    stream = ToolStream(started)
    async with http.stream(
        "POST", url, json=payload, headers=headers or {}
    ) as response:
        response.raise_for_status()
        data = []
        done = False
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                body = "\n".join(data)
                data.clear()
                if body == "[DONE]":
                    done = True
                    break
                stream.feed(json.loads(body), time.perf_counter())
        if data:
            body = "\n".join(data)
            if body == "[DONE]":
                done = True
            else:
                stream.feed(json.loads(body), time.perf_counter())
        if not done:
            raise ValueError("Stream ended without [DONE]")
    return stream.result(time.perf_counter())


def make_verifiers_client(http, base_url, generation, *, api_key=""):
    """Lazy dependency boundary; reuse upstream message/tool/response serialization."""
    from openai import AsyncOpenAI
    from openai.types.chat import ChatCompletion
    from verifiers.clients.openai_chat_completions_client import (
        OpenAIChatCompletionsClient,
    )

    class StreamingClient(OpenAIChatCompletionsClient):
        async def to_native_prompt(self, messages):
            native, extra = await super().to_native_prompt(messages)
            for message in native:
                if message.get("reasoning_content") is None:
                    message.pop("reasoning_content", None)
            return native, extra

        async def get_native_response(
            self, prompt, model, sampling_args, tools=None, **kwargs
        ):
            state = kwargs["state"]
            rows = state.setdefault("_inference", [])
            payload = {
                "model": model,
                "messages": prompt,
                "max_tokens": generation["output_tokens"],
                "temperature": generation["temperature"],
                "top_p": generation["top_p"],
                "seed": generation["seed"],
                "n": 1,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if tools:
                payload.update(tools=tools, tool_choice="auto")
            if generation["thinking"] != "default":
                payload["chat_template_kwargs"] = {
                    "enable_thinking": generation["thinking"] == "on"
                }
            if generation.get("stop"):
                payload["stop"] = generation["stop"]
            started = time.perf_counter()
            try:
                message, metric = await stream_chat(
                    http,
                    base_url.rstrip("/") + "/chat/completions",
                    payload,
                    headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                )
                response_usage = dict(metric["usage"])
                response_usage.setdefault(
                    "total_tokens",
                    response_usage["prompt_tokens"]
                    + response_usage["completion_tokens"],
                )
                response = ChatCompletion.model_validate(
                    {
                        "id": f"automationbench-{len(rows)}",
                        "object": "chat.completion",
                        "created": 0,
                        "model": model,
                        "usage": response_usage,
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": metric["finish_reason"],
                            }
                        ],
                    }
                )
                rows.append({**metric, "request": payload, "response": message})
                return response
            except Exception as exc:
                rows.append(
                    {
                        "started_s": started,
                        "ended_s": time.perf_counter(),
                        "request": payload,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                raise

    # The SDK instance is used for upstream serialization only; all HTTP uses http.
    return StreamingClient(
        AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "local",
            max_retries=0,
        )
    )
