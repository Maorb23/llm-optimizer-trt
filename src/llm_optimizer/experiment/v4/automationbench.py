"""Opt-in vLLM agent workload composed with the existing V4/Optuna lifecycle."""

from __future__ import annotations

import json
import math
import os
import random
import re
import select
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from .campaign import _clone
from .datasets import canonical, digest, pinned_revision

BENCHMARK_REVISION = "4a8e1061254004d9dac807054eed33fad7d1ff14"
VERSION = "automationbench-v4.1"


@dataclass(frozen=True)
class AutomationSettings:
    checkout: str
    python: str
    tool_call_parser: str
    revision: str = BENCHMARK_REVISION
    max_turns: int = 8
    task_timeout_s: float = 300
    request_timeout_s: float = 120
    worker_timeout_s: float = 7200
    clock: str = "2026-02-20T12:00:00+00:00"
    seed: int = 2026
    warmup_tasks: int = 1
    api_key_var: str = "OPENAI_API_KEY"

    def __post_init__(self):
        if not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("Pin AutomationBench to a full commit")
        if (
            not self.tool_call_parser.strip()
            or self.tool_call_parser.startswith("REPLACE")
            or not self.checkout
            or not self.python
        ):
            raise ValueError(
                "Worker checkout, Python and verified tool parser are required"
            )
        if type(self.max_turns) is not int or self.max_turns < 1:
            raise ValueError("max_turns must be positive")
        if type(self.warmup_tasks) is not int or self.warmup_tasks < 0:
            raise ValueError("warmup_tasks must be nonnegative")
        for value in (
            self.task_timeout_s,
            self.request_timeout_s,
            self.worker_timeout_s,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Worker and inference timeouts must be positive")
        from datetime import datetime

        if datetime.fromisoformat(self.clock).utcoffset() is None:
            raise ValueError("Simulation clock must include a timezone")

    @property
    def fixed_server(self):
        return {
            "enable_auto_tool_choice": True,
            "tool_call_parser": self.tool_call_parser,
        }


class Worker:
    """Bounded RPC to a persistent CPU worker; no engine packages in that process."""

    def __init__(self, settings, log_path=None):
        self.settings = settings
        self.log = None
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.log = Path(log_path).open("a")
        env = dict(os.environ)
        source = str(Path(__file__).resolve().parents[3])
        env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
        env["CUDA_VISIBLE_DEVICES"] = ""  # CPU harness only
        env["PYTHONHASHSEED"] = "0"
        try:
            self.process = subprocess.Popen(
                [
                    settings.python,
                    "-u",
                    "-m",
                    "llm_optimizer.experiment.v4.automationbench_worker",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                env=env,
            )
        except BaseException:
            if self.log:
                self.log.close()
            raise

    def call(self, operation, **arguments):
        self.process.stdin.write(
            canonical({"operation": operation, **arguments}) + "\n"
        )
        self.process.stdin.flush()
        ready, _, _ = select.select(
            [self.process.stdout], [], [], self.settings.worker_timeout_s
        )
        if not ready:
            raise TimeoutError(f"AutomationBench worker timed out during {operation}")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"AutomationBench worker exited during {operation}; inspect worker log"
            )
        reply = json.loads(line)
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply["result"]

    def inventory(self):
        return self.call(
            "inventory",
            checkout=self.settings.checkout,
            revision=self.settings.revision,
        )

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            stream.close()
        if self.log:
            self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class AutomationManifest:
    document_json: str
    references_json: str

    @property
    def document(self):
        return json.loads(self.document_json)

    @property
    def references(self):
        return json.loads(self.references_json)

    @property
    def signature(self):
        return digest(self.document)

    def verify(self):
        doc, refs = self.document, self.references
        ids = [e["example_id"] for e in doc["examples"]]
        if (
            doc["version"] != VERSION
            or len(set(ids)) != len(ids)
            or set(ids) != set(refs)
            or digest(refs) != doc["references_sha256"]
        ):
            raise ValueError("AutomationBench manifest/reference identity mismatch")
        for item in doc["examples"]:
            row = refs[item["example_id"]]
            if (
                str(row["example_id"]) != item["example_id"]
                or digest(row) != item["task_sha256"]
                or item["payload"] != {"messages": row["prompt"]}
            ):
                raise ValueError("AutomationBench frozen task changed")
        return self

    def limit(self, count):
        doc = self.document
        if type(count) is not int or not 1 <= count <= len(doc["examples"]):
            raise ValueError("Requested task count exceeds frozen manifest")
        doc["examples"] = doc["examples"][:count]
        refs = {
            e["example_id"]: self.references[e["example_id"]] for e in doc["examples"]
        }
        doc["sampling"]["count"] = count
        doc["references_sha256"] = digest(refs)
        return AutomationManifest(canonical(doc), canonical(refs)).verify()

    def save(self, directory):
        self.verify()
        root = Path(directory) / self.signature
        root.mkdir(parents=True, exist_ok=True)
        for name, value in (
            ("manifest.json", self.document_json),
            ("references.json", self.references_json),
        ):
            path = root / name
            if path.exists():
                if path.read_text() != value:
                    raise ValueError(
                        "Refusing to overwrite frozen AutomationBench tasks"
                    )
            else:
                with path.open("x") as stream:
                    stream.write(value)
                path.chmod(0o444)
        return root


class AutomationWorkloads:
    framework = "vllm"
    score_quality = True

    def __init__(
        self,
        *,
        settings,
        generation,
        models,
        revisions,
        requests,
        repeat_count,
        repeat_seeds,
        held_out_count=40,
        sampling_seed=2026,
        thresholds=(),
        thinking_verified=False,
        worker_factory=Worker,
    ):
        if generation.eos != "stop" or generation.reasoning_tokens is not None:
            raise ValueError(
                "AutomationBench requires natural EOS and a total output-token cap"
            )
        if generation.thinking != "default" and not thinking_verified:
            raise ValueError("Explicit thinking requires a verified model template")
        if not requests or any(type(c) is not int or c < 1 for c in requests):
            raise ValueError("Positive agent concurrencies are required")
        if type(held_out_count) is not int or not 1 <= held_out_count < 200:
            raise ValueError("Reserve between 1 and 199 held-out tasks")
        self.settings, self.generation = settings, generation
        self.worker_factory = worker_factory
        self.thresholds = tuple(sorted(tuple(p) for p in thresholds))
        if len(dict(self.thresholds)) != len(self.thresholds) or any(
            k not in {"accuracy", "partial_credit"}
            or not math.isfinite(v)
            or not 0 <= v <= 1
            for k, v in self.thresholds
        ):
            raise ValueError("Use accuracy/partial_credit thresholds in [0,1]")
        for revision in revisions.values():
            if len(pinned_revision(revision)) != 40:
                raise ValueError("Pin model/tokenizer commits")
        if set(models) != set(revisions):
            raise ValueError("Models and revisions must contain the same phases")
        with worker_factory(settings) as worker:
            inventory = worker.inventory()
        rows = inventory["tasks"]
        if len(rows) != 200 or len({str(r["example_id"]) for r in rows}) != 200:
            raise ValueError("Expected 200 unique simple tasks")
        self.worker_identity = inventory["identity"]
        rows = sorted(rows, key=lambda row: str(row["example_id"]))
        random.Random(sampling_seed).shuffle(rows)
        held, tuning = rows[:held_out_count], rows[held_out_count:]
        self.training, self.validation, self.repeats = {}, {}, {}
        settings_identity = asdict(settings)
        settings_identity.pop("checkout")
        settings_identity.pop("python")
        implementation = {
            name: digest(Path(__file__).with_name(name).read_text())
            for name in (
                "automationbench.py",
                "automationbench_client.py",
                "automationbench_worker.py",
            )
        }
        evaluation = {
            "benchmark": inventory["identity"],
            "settings": settings_identity,
            "toolset": "limited_zapier",
            "implementation": implementation,
        }

        def make(pool, count, seed, phase, role):
            if type(count) is not int or not 1 <= count <= len(pool):
                raise ValueError(
                    f"Task budget {count} exceeds available unique tasks ({len(pool)})"
                )
            selected = list(pool)
            random.Random(seed).shuffle(selected)
            selected = selected[:count]
            refs = {str(r["example_id"]): r for r in selected}
            doc = {
                "version": VERSION,
                "task": "automationbench_simple",
                "role": role,
                "model": models[phase],
                "model_revision": revisions[phase],
                "tokenizer_revision": revisions[phase],
                "generation": asdict(generation),
                "sampling": {"count": count, "seed": seed},
                "evaluation": evaluation,
                "references_sha256": digest(refs),
                "examples": [
                    {
                        "example_id": str(r["example_id"]),
                        "task_sha256": digest(r),
                        "payload": {"messages": r["prompt"]},
                    }
                    for r in selected
                ],
            }
            return AutomationManifest(canonical(doc), canonical(refs)).verify()

        repeat_seeds = tuple(repeat_seeds)
        for phase in models:
            self.validation[phase] = make(
                held, len(held), sampling_seed, phase, "validation"
            )
            for concurrency, count in requests.items():
                self.training[phase, concurrency] = make(
                    tuning, count, sampling_seed, phase, "train"
                )
            for seed in repeat_seeds:
                self.repeats[phase, seed] = make(
                    tuning, repeat_count, seed, phase, "train"
                )
        self.identity = {
            "version": VERSION,
            "source": "automationbench",
            "domain": "simple",
            "evaluation": evaluation,
            "generation": asdict(generation),
            "thresholds": self.thresholds,
            "thinking_template_verified": thinking_verified,
            "concurrency_unit": "agent",
            "accounting_unit": "task",
            "objective_unit": "inference_request",
            "itl_unit": "stream_chunk",
            "training": {
                f"{p}:{c}": m.signature for (p, c), m in self.training.items()
            },
            "held_out": {p: m.signature for p, m in self.validation.items()},
            "repeats": {f"{p}:{s}": m.signature for (p, s), m in self.repeats.items()},
        }

    @property
    def benchmark_factory(self):
        return AutomationBenchmark

    def check_runtime(self):
        with self.worker_factory(self.settings) as worker:
            if worker.inventory()["identity"] != self.worker_identity:
                raise ValueError("AutomationBench runtime changed after preparation")

    def save(self, directory):
        for manifest in (
            *self.training.values(),
            *self.validation.values(),
            *self.repeats.values(),
        ):
            manifest.save(directory)


def percentile(values, q=0.95):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def aggregate_performance(run):
    """Keep objective latencies at request scope, accounting at frozen task scope."""
    tasks = run["tasks"]
    requests = [row for task in tasks for row in task["inference"]]
    successful = [r for r in requests if not r.get("error")]
    if not successful or not tasks or run["wall_seconds"] <= 0:
        raise RuntimeError("No valid inference requests measured")
    failed_tasks = sum(
        bool(t["error"])
        or not t["inference"]
        or any(r.get("error") for r in t["inference"])
        for t in tasks
    )
    output = sum(r["usage"]["completion_tokens"] for r in successful)
    intervals = [v for r in successful for v in r["chunk_intervals_s"]]
    for task in tasks:
        task["inference_seconds"] = sum(
            r.get("latency_s", r["ended_s"] - r["started_s"]) for r in task["inference"]
        )
        task["tool_seconds"] = sum(t["duration_s"] for t in task["tools"])
    return {
        "completed": len(tasks) - failed_tasks,
        "total_requests": len(tasks),
        "failed": failed_tasks,
        "benchmark_valid": failed_tasks == 0,
        "accounting_unit": "task",
        "configured_client_concurrency_unit": "agent",
        "inference_requests": len(requests),
        "successful_inference_requests": len(successful),
        "failed_inference_requests": len(requests) - len(successful),
        "request_throughput": len(successful) / run["wall_seconds"],
        "output_throughput": output / run["wall_seconds"],
        "total_input": sum(r["usage"]["prompt_tokens"] for r in successful),
        "total_output": output,
        "duration": run["wall_seconds"],
        "p95_ttft_ms": percentile([r["ttft_s"] for r in successful]) * 1000,
        "p95_e2e_latency_ms": percentile([r["latency_s"] for r in successful]) * 1000,
        "p95_tpot_ms": _milliseconds(
            [r["tpot_s"] for r in successful if r["tpot_s"] is not None]
        ),
        "p95_itl_ms": _milliseconds(intervals),
        "itl_unit": "stream_chunk",
        "task_throughput": len(tasks) / run["wall_seconds"],
        "p95_task_completion_ms": _milliseconds([t["latency_s"] for t in tasks]),
        "p95_task_inference_ms": _milliseconds([t["inference_seconds"] for t in tasks]),
        "tool_seconds": sum(t["tool_seconds"] for t in tasks),
        "tool_calls": sum(t.get("tool_calls", len(t["tools"])) for t in tasks),
        "turn_limit_reached": sum(t.get("turn_limit_reached", False) for t in tasks),
        "host": run.get("host"),
        "request_errors": [
            {"example_id": t["example_id"], "error": t["error"]}
            for t in tasks
            if t["error"]
        ],
    }


def _milliseconds(values):
    value = percentile(values)
    return value * 1000 if value is not None else None


def inference_occupancy(run):
    events = []
    for task in run["tasks"]:
        for row in task["inference"]:
            events.extend(((row["started_s"], 1), (row["ended_s"], -1)))
    active, peak, area, previous = 0, 0, 0.0, None
    for stamp, change in sorted(events):
        if previous is not None:
            area += active * (stamp - previous)
        active += change
        peak = max(peak, active)
        previous = stamp
    return {
        "unit": "requests",
        "peak": peak,
        "time_weighted_avg": area / run["wall_seconds"],
        "meaning": (
            "Actual HTTP request intervals; excludes tools, scoring and agent idle time"
        ),
    }


class AutomationBenchmark:
    @staticmethod
    def bind(factory, workloads, *, held_out_run=False):
        from .. import runtime_vllm_v3, telemetry_vllm_v3
        from ..lab import RepositoryBenchmark

        parent = factory.func

        def create(*args, **kwargs):
            phase, concurrency = kwargs["phase"], args[3]
            seed = kwargs.get("workload_seed")
            manifest = (
                workloads.validation[phase]
                if held_out_run
                else workloads.repeats[phase, seed]
                if seed is not None
                else workloads.training[phase, concurrency]
            )
            if kwargs.get("num_prompts") is not None:
                manifest = manifest.limit(kwargs["num_prompts"])
            doc = manifest.verify().document
            examples = doc["examples"]
            tasks = [manifest.references[e["example_id"]] for e in examples]

            def prepare(_):
                return {
                    "version": VERSION,
                    "manifest": manifest.signature,
                    "requests": [
                        {
                            "prompt": e["example_id"],
                            "prompt_len": 0,
                            "output_len": doc["generation"]["output_tokens"],
                        }
                        for e in examples
                    ],
                }, {"evaluation_manifest": manifest.signature, **workloads.identity}

            init = _clone(
                RepositoryBenchmark.__init__,
                {},
                {
                    "llm_optimizer.bench_client": SimpleNamespace(
                        prepare_workload_manifest=prepare
                    ),
                },
            )

            class Benchmark(parent):
                supports_checkpoints = False

                def __init__(self, *args, **kwargs):
                    parent_init = _clone(
                        parent.__init__,
                        {
                            "super": lambda: SimpleNamespace(
                                __init__=init.__get__(self)
                            ),
                        },
                    )
                    parent_init(self, *args, **kwargs)
                    manifest.save(self.output_path.parent / "workloads")
                    for name, value in workloads.settings.fixed_server.items():
                        if (
                            name in self.fixed_server
                            and self.fixed_server[name] != value
                        ):
                            raise ValueError(
                                f"Fixed AutomationBench setting conflicts: {name}"
                            )
                        self.fixed_server[name] = value

                def measure(self, framework, config, concurrency, **measure_kwargs):
                    from ..lab import BenchmarkFailure

                    if framework != "vllm":
                        raise ValueError("AutomationBench adapter supports vLLM only")
                    if measure_kwargs.get("checkpoint_requests") or measure_kwargs.get(
                        "checkpoint_callback"
                    ):
                        raise ValueError(
                            "Live AutomationBench requires pruner_name='nop'"
                        )
                    if set(config) & set(workloads.settings.fixed_server):
                        raise ValueError(
                            "Tool-calling settings are fixed, never sampled"
                        )
                    kind = (
                        "held_out"
                        if held_out_run
                        else "candidate_repeat"
                        if seed is not None
                        else "tuning"
                    )
                    log = self.output_path.with_suffix(".automationbench-worker.log")
                    with workloads.worker_factory(
                        workloads.settings, log_path=log
                    ) as worker:
                        if worker.inventory()["identity"] != workloads.worker_identity:
                            raise ValueError(
                                "AutomationBench runtime changed after preparation"
                            )
                        worker.call(
                            "prepare",
                            settings={
                                **asdict(workloads.settings),
                                "generation": doc["generation"],
                            },
                        )
                        run, performance = None, None

                        def run_client(arguments):
                            nonlocal run, performance
                            telemetry = arguments["_telemetry"]
                            base_url = (
                                f"http://{arguments['host']}:{arguments['port']}/v1"
                            )
                            shared = {
                                "base_url": base_url,
                                "model": arguments["model"],
                                "concurrency": concurrency,
                            }
                            with telemetry.phase("warmup"):
                                if workloads.settings.warmup_tasks:
                                    warmup = worker.call(
                                        "run",
                                        tasks=tasks[: workloads.settings.warmup_tasks],
                                        **shared,
                                    )
                                    aggregate_performance(warmup)
                                    if any(t["error"] for t in warmup["tasks"]):
                                        raise RuntimeError(
                                            "AutomationBench warmup failed"
                                        )
                            options = self.environment.get("vllm_v3_telemetry", {})
                            collector = telemetry_vllm_v3.Collector(
                                base_url.removesuffix("/v1") + "/metrics", options
                            )
                            enabled = options.get("enabled", False)
                            try:
                                if enabled:
                                    collector.start()
                                with telemetry.phase("benchmark"):
                                    run = worker.call("run", tasks=tasks, **shared)
                            finally:
                                server = (
                                    collector.stop()
                                    if enabled
                                    else telemetry_vllm_v3.unavailable_telemetry(
                                        "collection disabled"
                                    )
                                )
                                if run is not None:
                                    server["client_requests_in_flight"] = (
                                        inference_occupancy(run)
                                    )
                                telemetry.data["server_telemetry"] = server
                            with self.output_path.with_suffix(
                                ".trajectories.jsonl"
                            ).open("a") as stream:
                                stream.write(
                                    canonical(
                                        {
                                            "attempt": telemetry.data.get("attempt_id"),
                                            "manifest": manifest.signature,
                                            "kind": kind,
                                            **run,
                                        }
                                    )
                                    + "\n"
                                )
                            metrics = performance = aggregate_performance(run)
                            telemetry.data["configured_client_concurrency"] = (
                                concurrency
                            )
                            telemetry.data["configured_client_concurrency_unit"] = (
                                "agent"
                            )
                            telemetry.data["request_throughput"] = metrics[
                                "request_throughput"
                            ]
                            return {
                                **metrics,
                                "server_telemetry": server,
                                "configured_client_concurrency": concurrency,
                            }

                        lifecycle = _clone(
                            runtime_vllm_v3.run_single_configuration,
                            {},
                            {
                                "": SimpleNamespace(
                                    telemetry_vllm_v3=SimpleNamespace(
                                        run_benchmark=run_client
                                    )
                                ),
                            },
                        )
                        measure = _clone(
                            parent.measure, {"run_single_configuration": lifecycle}
                        )
                        failure = None
                        try:
                            measured = measure(
                                self, framework, config, concurrency, **measure_kwargs
                            )
                        except BenchmarkFailure as exc:
                            if run is None:
                                raise
                            failure, measured = exc, None
                        # Parent has stopped server and telemetry before scoring.
                        scored = worker.call("score")
                    scores = scored["scores"]
                    expected = {e["example_id"] for e in examples}
                    if (
                        len(scores) != len(expected)
                        or {s["example_id"] for s in scores} != expected
                    ):
                        raise RuntimeError(
                            "AutomationBench accounting differs from frozen workload"
                        )
                    quality = {
                        "accuracy": sum(s["task_completed_correctly"] for s in scores)
                        / len(tasks),
                        "partial_credit": sum(s["partial_credit"] for s in scores)
                        / len(tasks),
                    }
                    generation_failures = sum(bool(s["error"]) for s in scores)
                    scorer_failures = sum(bool(s["scorer_error"]) for s in scores)
                    feasible = (
                        not generation_failures
                        and not scorer_failures
                        and all(quality[k] >= v for k, v in workloads.thresholds)
                    )
                    evaluation = {
                        "manifest": manifest.signature,
                        "role": doc["role"],
                        "kind": kind,
                        "task": doc["task"],
                        "evaluation": doc["evaluation"],
                        "planned_requests": len(tasks),
                        "planned_tasks": len(tasks),
                        "full_workload": True,
                        "quality_available": True,
                        "quality": quality,
                        "quality_feasible": feasible,
                        "generation_failures": generation_failures,
                        "scorer_failures": scorer_failures,
                        "truncated": sum(s["truncated"] for s in scores),
                        "scoring_seconds": scored["scoring_seconds"],
                        "performance": performance,
                    }
                    execution = (
                        measured.execution if measured else failure.execution
                    ) or {}
                    result = {
                        "evaluation": evaluation,
                        "scores": scores,
                        "measurement": asdict(measured) if measured else None,
                        "attempt": execution.get("attempt_id"),
                        "config": config,
                        "concurrency": concurrency,
                    }
                    with self.output_path.with_suffix(".quality.jsonl").open(
                        "a"
                    ) as stream:
                        stream.write(
                            canonical(self._context.artifact_value(result)) + "\n"
                        )
                    execution = {**execution, "dataset_v4": evaluation}
                    if failure:
                        failure.execution = execution
                        raise failure
                    return replace(measured, execution=execution)

            return Benchmark(*args, **kwargs, **factory.keywords)

        return create
