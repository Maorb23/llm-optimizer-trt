"""Isolated Python 3.13 AutomationBench worker; JSON-lines RPC on stdio.

Install the pinned upstream checkout with ``uv sync --frozen``. The controller
never imports its dependencies. Simulation clocks/RNGs are task-local; real
monotonic clocks used for measurement and asyncio deadlines are untouched.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import importlib.metadata
import json
import os
import random
import resource
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

_task = contextvars.ContextVar("automationbench_task", default=None)


def install_simulation_controls():
    """Patch only the isolated process, dispatching randomness by async task."""
    from pydantic import BaseModel

    replacements = {}
    for name in (
        "random",
        "choices",
        "choice",
        "randint",
        "randrange",
        "uniform",
        "getrandbits",
        "shuffle",
        "sample",
    ):
        original = getattr(random, name)

        def controlled(*args, _name=name, _original=original, **kwargs):
            context = _task.get()
            function = getattr(context["rng"], _name) if context else _original
            return function(*args, **kwargs)

        replacements[original] = controlled
        setattr(random, name, controlled)
    original_uuid = uuid.uuid4

    def uuid4():
        context = _task.get()
        return (
            uuid.UUID(int=context["rng"].getrandbits(128), version=4)
            if context
            else original_uuid()
        )

    replacements[original_uuid] = uuid4
    uuid.uuid4 = uuid4

    class SimulationDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            context = _task.get()
            if context is None:
                return datetime.now(tz)
            value = context["clock"]
            return value.astimezone(tz) if tz else value.replace(tzinfo=None)

        @classmethod
        def utcnow(cls):
            return cls.now(timezone.utc).replace(tzinfo=None)

    def simulation_time():
        context = _task.get()
        return context["clock"].timestamp() if context else time.time()

    classes = set()
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith(
            ("automationbench.schema", "automationbench.tools")
        ):
            continue
        for name, value in list(vars(module).items()):
            if value is datetime:
                setattr(module, name, SimulationDatetime)
            elif value is time:
                setattr(
                    module,
                    name,
                    SimpleNamespace(**{**vars(time), "time": simulation_time}),
                )
            elif callable(value) and value in replacements:
                setattr(module, name, replacements[value])
            if (
                isinstance(value, type)
                and issubclass(value, BaseModel)
                and value is not BaseModel
            ):
                classes.add(value)
    # Pydantic retains direct datetime.now/random factories independently of globals.
    for cls in classes:
        for field in cls.model_fields.values():
            factory = field.default_factory
            if factory in replacements:
                field.default_factory = replacements[factory]
            elif getattr(factory, "__self__", None) is datetime:
                name = getattr(factory, "__name__", "")
                if name in {"now", "utcnow"}:
                    field.default_factory = getattr(SimulationDatetime, name)
        cls.model_rebuild(force=True)


def source_identity(checkout, revision):
    root = Path(checkout).resolve()

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != revision:
        raise ValueError("AutomationBench checkout differs from pinned commit")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("AutomationBench checkout must be clean")
    digest = hashlib.sha256()
    for name in git("ls-files").splitlines():
        path = root / name
        if path.is_file():
            digest.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    packages = {
        name: importlib.metadata.version(name)
        for name in (
            "automation-bench",
            "verifiers",
            "pydantic",
            "openai",
            "httpx",
            "datasets",
        )
    }
    if packages["verifiers"] != "0.2.1":
        raise ValueError("Use the reviewed verifiers==0.2.1 lock")
    return {
        "revision": revision,
        "source_sha256": digest.hexdigest(),
        "python": sys.version.split()[0],
        "packages": packages,
    }


class Harness:
    def __init__(self, checkout, revision):
        started = time.perf_counter()
        if sys.version_info < (3, 13):
            raise RuntimeError("AutomationBench worker requires Python >=3.13")
        self.identity = source_identity(checkout, revision)
        sys.path.insert(0, str(Path(checkout).resolve()))
        from automationbench.domains import get_domain_dataset
        from automationbench.rubric import create_rubric
        from automationbench.runner import AutomationBenchEnv

        self.dataset = get_domain_dataset("simple")
        self.rows = self.dataset.to_list()
        if len(self.rows) != 200 or len({r["example_id"] for r in self.rows}) != 200:
            raise ValueError("Pinned simple domain must contain 200 unique tasks")
        install_simulation_controls()

        class TimedEnv(AutomationBenchEnv):
            async def call_tool(self, tool_name, tool_args, tool_call_id, **kwargs):
                started = time.perf_counter()
                error = None
                try:
                    return await super().call_tool(
                        tool_name, tool_args, tool_call_id, **kwargs
                    )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    _task.get()["tools"].append(
                        {
                            "name": tool_name,
                            "call_id": tool_call_id,
                            "duration_s": time.perf_counter() - started,
                            "error": error,
                        }
                    )

        self.env_class = TimedEnv
        self.rubric_factory = create_rubric
        self.states = []
        self.output = []
        self.initialization_seconds = time.perf_counter() - started

    def inventory(self):
        return {
            "identity": self.identity,
            "tasks": self.rows,
            "initialization_seconds": self.initialization_seconds,
        }

    def prepare(self, settings):
        self.settings = settings
        self.env = self.env_class(
            dataset=self.dataset,
            rubric=self.rubric_factory(),
            toolset="limited_zapier",
            max_turns=settings["max_turns"],
            timeout_seconds=settings["task_timeout_s"],
        )
        return self.identity

    async def run(self, command):
        import httpx

        from llm_optimizer.experiment.v4.automationbench_client import (
            make_verifiers_client,
        )

        cpu_started = time.process_time()
        tasks = command["tasks"]
        concurrency = command["concurrency"]
        sem = asyncio.Semaphore(concurrency)
        settings = self.settings
        self.states, self.output = [], []
        clock = datetime.fromisoformat(settings["clock"])
        if clock.tzinfo is None:
            raise ValueError("Simulation clock requires a timezone")
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings["request_timeout_s"]),
            limits=httpx.Limits(
                max_connections=concurrency, max_keepalive_connections=concurrency
            ),
            trust_env=False,
        ) as http:
            client = make_verifiers_client(
                http,
                command["base_url"],
                settings["generation"],
                api_key=os.environ.get(settings["api_key_var"], ""),
            )

            async def execute(row):
                async with sem:
                    context = {
                        "rng": random.Random(f"{settings['seed']}:{row['example_id']}"),
                        "clock": clock,
                        "tools": [],
                    }
                    token = _task.set(context)
                    started = time.perf_counter()
                    try:
                        state = await self.env.rollout(
                            row,
                            client,
                            command["model"],
                            sampling_args={"n": 1},
                        )
                        error = state.get("error")
                        if state.get("timed_out"):
                            error = "task timeout"
                        output = {
                            "example_id": str(row["example_id"]),
                            "task_name": json.loads(row["info"])["task_name"],
                            "latency_s": time.perf_counter() - started,
                            "inference": state.get("_inference", []),
                            "tools": context["tools"],
                            "stop_condition": state.get("stop_condition"),
                            "error": f"{type(error).__name__}: {error}"
                            if error is not None
                            else None,
                            "tool_calls": state.get("_perf", {}).get(
                                "tool_calls", len(context["tools"])
                            ),
                            "turn_limit_reached": len(state.get("_inference", []))
                            >= settings["max_turns"],
                            "truncated": bool(state.get("is_truncated"))
                            or any(
                                r.get("finish_reason") == "length"
                                for r in state.get("_inference", [])
                            ),
                        }
                        return state, output
                    finally:
                        _task.reset(token)

            started = time.perf_counter()
            try:
                results = await asyncio.gather(*(execute(row) for row in tasks))
                elapsed = time.perf_counter() - started
            finally:
                await client.close()
        self.states = [state for state, _ in results]
        self.output = [output for _, output in results]
        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss_bytes = (
            usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024
        )
        return {
            "tasks": self.output,
            "wall_seconds": elapsed,
            "host": {
                "cpu_seconds": time.process_time() - cpu_started,
                "peak_rss_mib": rss_bytes / (1024 * 1024),
                "peak_rss_scope": "worker_lifetime",
            },
        }

    def score(self):
        from automationbench.rubric import partial_credit, task_completed_correctly
        from automationbench.rubric.registry import AssertionRegistry

        AssertionRegistry.reset_error_counts()
        started = time.perf_counter()
        scores = []
        for state, output in zip(self.states, self.output):
            token = _task.set(
                {
                    "rng": random.Random(
                        f"{self.settings['seed']}:{output['example_id']}"
                    ),
                    "clock": datetime.fromisoformat(self.settings["clock"]),
                    "tools": [],
                }
            )
            try:
                credit = partial_credit(state)
                success = task_completed_correctly(state)
                scores.append(
                    {
                        **output,
                        "partial_credit": credit,
                        "task_completed_correctly": 0.0 if output["error"] else success,
                        "assertions": state.get("_assertion_results", []),
                        "end_state": state.get("_end_state"),
                        "scorer_error": None,
                    }
                )
            except Exception as exc:
                scores.append(
                    {
                        **output,
                        "partial_credit": 0.0,
                        "task_completed_correctly": 0.0,
                        "scorer_error": f"{type(exc).__name__}: {exc}",
                    }
                )
            finally:
                _task.reset(token)
        return {"scores": scores, "scoring_seconds": time.perf_counter() - started}


def main():
    # All imported library output, including atexit summaries, goes to stderr.
    protocol = sys.stdout
    sys.stdout = sys.stderr
    os.environ["AUTOMATIONBENCH_STRICT_ASSERTIONS"] = "1"
    harness = None
    for line in sys.stdin:
        try:
            command = json.loads(line)
            operation = command.pop("operation")
            if operation == "inventory":
                harness = Harness(command["checkout"], command["revision"])
                result = harness.inventory()
            elif operation == "prepare":
                result = harness.prepare(command["settings"])
            elif operation == "run":
                result = asyncio.run(harness.run(command))
            elif operation == "score":
                result = harness.score()
            else:
                raise ValueError(f"Unknown worker operation: {operation}")
            reply = {"result": result}
        except Exception as exc:
            import traceback

            traceback.print_exc(file=sys.stderr)
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        protocol.write(json.dumps(reply, allow_nan=False) + "\n")
        protocol.flush()


if __name__ == "__main__":
    main()
