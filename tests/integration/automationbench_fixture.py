"""Executed with upstream's locked interpreter, using scripted HTTP responses."""

import asyncio
import json
import sys
from dataclasses import asdict

import httpx

from llm_optimizer.experiment.v4.automationbench_worker import Harness


def main():
    harness = Harness(sys.argv[1], "4a8e1061254004d9dac807054eed33fad7d1ff14")
    from llm_optimizer.experiment.v4.runtime import Generation

    harness.prepare(
        {
            "max_turns": 8,
            "task_timeout_s": 10,
            "request_timeout_s": 5,
            "seed": 2026,
            "clock": "2026-02-20T12:00:00+00:00",
            "api_key_var": "AUTOMATIONBENCH_TEST_UNUSED_KEY",
            "generation": asdict(Generation(output_tokens=1024)),
        }
    )
    original_client = httpx.AsyncClient
    failing = False
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert "initial_state" not in body and "assertions" not in body
        assert body["stream_options"]["include_usage"] is True
        assert len(body["tools"]) in (2, 4)  # task-filtered definitions
        messages = body["messages"]
        if messages[-1]["role"] == "tool":
            assert messages[-1]["tool_call_id"] == "call_1"
            delta, finish = {"content": "Done"}, "stop"
        else:
            is_slack = "Spring Forward" in messages[-1]["content"]
            name = (
                "slack_send_channel_message"
                if is_slack
                else "salesforce_contact_update"
            )
            arguments = (
                {"channel": "CMKTG001", "text": "Spring Forward"}
                if is_slack
                else {"id": "003001", "phone": "wrong" if failing else "+1-555-0101"}
            )
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ]
            }
            finish = "tool_calls"
        chunks = [
            {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
            {"choices": [], "usage": {"prompt_tokens": 123, "completion_tokens": 12}},
        ]
        text = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
        return httpx.Response(
            200,
            text=text + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    class MockClient(original_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    httpx.AsyncClient = MockClient
    tasks = [r for r in harness.rows if r["example_id"] in (3001, 3071)]
    assert len(tasks) == 2

    async def run(concurrency):
        return await harness.run(
            {
                "tasks": tasks,
                "concurrency": concurrency,
                "base_url": "http://fixture/v1",
                "model": "fixture",
            }
        )

    previous = None
    for concurrency in (1, 2, 2):
        measured = asyncio.run(run(concurrency))
        scored = harness.score()
        assert len(scored["scores"]) == 2
        assert all(s["task_completed_correctly"] == 1 for s in scored["scores"]), scored
        assert all(len(t["inference"]) == 2 for t in measured["tasks"])
        assert all(len(t["tools"]) == 1 for t in measured["tasks"])
        states = [s["end_state"] for s in scored["scores"]]
        if previous is not None:
            assert states == previous, (
                "Fresh state/IDs/timestamps must match across concurrency/repeats"
            )
        previous = states
    failing = True
    asyncio.run(run(2))
    scores = harness.score()["scores"]
    assert [s["task_completed_correctly"] for s in scores] == [0, 1]
    assert len(seen) == 16
    print("real harness: reset, concurrency, IDs/clocks, usage and assertions passed")


if __name__ == "__main__":
    main()
