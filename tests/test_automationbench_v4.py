"""Frozen tasks and real V4 runner integration with a synthetic CPU worker."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest

from llm_optimizer.experiment.v4.automationbench import (
    AutomationManifest,
    AutomationSettings,
    AutomationWorkloads,
    aggregate_performance,
    inference_occupancy,
)
from llm_optimizer.experiment.v4.datasets import canonical
from llm_optimizer.experiment.v4.runtime import Generation

ROOT = Path(__file__).resolve().parents[1]


class FakeWorker:
    identity = {"revision": "a" * 40, "packages": {"verifiers": "0.2.1"}}
    running = False
    score_checks = 0
    first_score_credit = 1

    def __init__(self, settings, log_path=None):
        self.settings = settings

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def inventory(self):
        return {
            "identity": dict(self.identity),
            "tasks": [
                {
                    "example_id": i,
                    "prompt": [{"role": "user", "content": f"task {i}"}],
                    "info": json.dumps(
                        {
                            "task_name": f"simple.{i}",
                            "zapier_tools": ["write"],
                            "initial_state": {"private": i},
                            "assertions": [{"private": i}],
                        }
                    ),
                    "answer": "",
                }
                for i in range(200)
            ],
        }

    def call(self, operation, **kwargs):
        if operation == "prepare":
            assert not self.running
            return dict(self.identity)
        if operation == "run":
            assert self.running
            self.tasks = [
                {
                    "example_id": str(t["example_id"]),
                    "task_name": json.loads(t["info"])["task_name"],
                    "latency_s": 0.8,
                    "tools": [{"duration_s": 0.1}],
                    "error": None,
                    "truncated": False,
                    "inference": [
                        {
                            "started_s": 100 + k * 0.3,
                            "ended_s": 100.2 + k * 0.3,
                            "latency_s": 0.2,
                            "ttft_s": 0.05,
                            "tpot_s": 0.02,
                            "chunk_intervals_s": [0.02, 0.02],
                            "usage": {
                                "prompt_tokens": 100 + k * 20,
                                "completion_tokens": 4,
                            },
                            "error": None,
                            "finish_reason": "tool_calls" if k == 0 else "stop",
                        }
                        for k in range(2)
                    ],
                }
                for t in kwargs["tasks"]
            ]
            return {"tasks": copy.deepcopy(self.tasks), "wall_seconds": 1.0}
        if operation == "score":
            assert not self.running  # evaluate only after server cleanup
            type(self).score_checks += 1
            credit = self.first_score_credit if self.score_checks == 1 else 1
            return {
                "scores": [
                    {
                        **t,
                        "partial_credit": credit,
                        "task_completed_correctly": credit,
                        "scorer_error": None,
                        "assertions": [],
                    }
                    for t in self.tasks
                ],
                "scoring_seconds": 20.0,
            }
        raise AssertionError(operation)


def workloads(**overrides):
    kwargs = {
        "settings": AutomationSettings(
            checkout="/tmp/upstream", python="python", tool_call_parser="hermes"
        ),
        "generation": Generation(output_tokens=1024),
        "models": {"A": "model", "B": "model"},
        "revisions": {"A": "a" * 40, "B": "a" * 40},
        "requests": {1: 2, 8: 8},
        "repeat_count": 8,
        "repeat_seeds": [50000, 50001],
        "held_out_count": 40,
        "thresholds": (("accuracy", 1.0),),
        "worker_factory": FakeWorker,
    }
    return AutomationWorkloads(**{**kwargs, **overrides})


def test_freezing_identity_split_limits_and_reference_isolation(tmp_path):
    first, again = workloads(), workloads()
    assert first.identity == again.identity
    first.save(tmp_path)
    tuning = set(first.training["A", 8].references)
    held = set(first.validation["A"].references)
    assert not tuning & held
    assert not set(first.repeats["A", 50000].references) & held
    assert first.training["A", 8].signature != first.repeats["A", 50000].signature
    manifest = first.training["A", 8]
    assert all(set(e["payload"]) == {"messages"} for e in manifest.document["examples"])
    assert "initial_state" not in canonical(manifest.document)
    assert len(manifest.limit(3).document["examples"]) == 3
    refs = manifest.references
    refs[next(iter(refs))]["info"] = "changed"
    with pytest.raises(ValueError, match="identity mismatch"):
        AutomationManifest(manifest.document_json, canonical(refs)).verify()
    with pytest.raises(ValueError, match="unique tasks"):
        workloads(requests={1: 161})
    with pytest.raises(ValueError, match="EOS"):
        workloads(generation=Generation(eos="ignore"))
    changed = workloads(settings=replace(first.settings, max_turns=50))
    assert first.identity != changed.identity


def test_request_and_task_metrics_have_distinct_units():
    worker = FakeWorker(None)
    worker.running = True
    run = worker.call("run", tasks=worker.inventory()["tasks"][:2])
    metric = aggregate_performance(run)
    assert metric["total_requests"] == 2  # lifecycle accounting is frozen tasks
    assert metric["inference_requests"] == 4
    assert metric["p95_e2e_latency_ms"] == pytest.approx(200)
    assert metric["p95_task_completion_ms"] == pytest.approx(800)
    assert metric["p95_task_inference_ms"] == pytest.approx(400)
    assert metric["total_input"] == 440  # includes every turn, including final response
    assert metric["output_throughput"] == 16
    assert inference_occupancy(run)["peak"] == 2
    assert inference_occupancy(run)["time_weighted_avg"] == pytest.approx(0.8)
    run["tasks"][0]["error"] = "timeout"
    assert aggregate_performance(run)["benchmark_valid"] is False


def test_real_v4_lifecycle_objectives_resume_and_held_out(tmp_path, monkeypatch):
    from test_campaign_v4 import prepare_notebook

    from llm_optimizer.experiment import runtime_vllm_v3 as runtime
    from llm_optimizer.experiment import vllm_policy_v3 as policy
    from llm_optimizer.experiment.v4.campaign import evaluate_held_out

    monkeypatch.setattr(FakeWorker, "score_checks", 0)
    monkeypatch.setattr(FakeWorker, "first_score_credit", 0)

    env = prepare_notebook("vllm", tmp_path)
    env.update(
        DATASETS=workloads(models=dict.fromkeys(("A", "B"), env["MODEL"])),
        DATA_SOURCE="automationbench",
    )
    env["PREPARED_CONTROLS"] = env["dataset_controls"]()
    runner = env["get_runner"]()
    lab = runner.lab
    monkeypatch.setattr(policy, "verify_runtime", lambda: None)

    def start(command, *_):
        assert "--enable-auto-tool-choice" in command
        assert "--tool-call-parser=hermes" in command
        FakeWorker.running = True
        return object()

    def stop(_):
        FakeWorker.running = False

    monkeypatch.setattr(runtime, "start_server", start)
    monkeypatch.setattr(runtime, "terminate_process_top_down", stop)
    monkeypatch.setattr(runtime, "_close_server_log", lambda _: None)
    monkeypatch.setattr(runtime, "get_server_env", lambda *args: {})
    lab.RUN_REAL_GPU = True
    lab.REST_SECONDS = 0
    lab.telemetry_options["enabled"] = False
    lab.MODEL_SNAPSHOTS["A"] = str(tmp_path)
    lab.REAL_PREFLIGHT["A", "vllm"]["native_config_verified"] = True
    (study,) = runner.run_objective_group("A", "throughput", [8]).values()
    assert len(study.trials) == 2
    assert [t.state.name for t in study.trials] == ["PRUNED", "COMPLETE"]
    for trial in study.trials:
        if trial.state.name == "COMPLETE":
            assert trial.value == 64  # 8 tasks * 2 requests * 4 tokens / second
        evaluation = trial.user_attrs["dataset_v4"]
        assert evaluation["quality"]["accuracy"] == trial.number
        assert evaluation["scoring_seconds"] == 20
        assert trial.user_attrs["measurement"]["wall_seconds"] < 20
        assert evaluation["performance"]["p95_e2e_latency_ms"] == pytest.approx(200)
    (resumed,) = runner.run_objective_group("A", "throughput", [8]).values()
    assert len(resumed.trials) == 2
    held = evaluate_held_out(runner, study)
    assert held["measurement"]["execution"]["dataset_v4"]["planned_tasks"] == 40
    assert list(runner.run_dir.glob("*.trajectories.jsonl"))
    with pytest.raises(ValueError, match="checkpoint|Checkpoints"):
        runner.run_objective_group("A", "throughput", [8], pruner_name="median")


def test_auto_notebook_is_valid_opt_in_and_preserves_study_cells():
    path = ROOT / "docs/phase1_vllm_datasets_v4_multi_gpu_auto.ipynb"
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    cells = {c.id: c.source for c in book.cells}
    original = nbformat.read(
        ROOT / "docs/phase1_vllm_datasets_v4_multi_gpu.ipynb", as_version=4
    )
    for cell in original.cells:
        if cell.id in {
            "phase1-15",
            "phase1-17",
            "phase1-19",
            "phase1-21",
            "phase1-23",
            "phase1-25",
            "phase1-27",
            "phase1-29",
            "25e1f058",
            "b0796ee7",
        }:
            assert cells[cell.id] == cell.source
    assert "RUN_REAL_GPU = False" in cells["phase1-04"]
    assert "RUN_STUDIES = False" in cells["phase1-04"]
    assert "AUTO_TOOL_CALLING_VERIFIED = False" in cells["phase1-04"]
    assert 'DATA_SOURCE != "automationbench"' in cells["phase1-31"]
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(path), "exec")


def test_auto_notebook_offline_execution_and_preparation(tmp_path):
    book = nbformat.read(
        ROOT / "docs/phase1_vllm_datasets_v4_multi_gpu_auto.ipynb", as_version=4
    )
    namespace = {"display": lambda *args: None}
    for cell in book.cells:
        if cell.cell_type != "code":
            continue
        exec(compile(cell.source, cell.id, "exec"), namespace)
        if cell.id == "phase1-04":
            namespace["RUN_ROOT"] = tmp_path
    assert namespace["DATASETS"] is None  # no worker launched by default
    namespace.update(
        RUN_REAL_GPU=True,
        MODEL="model",
        MODEL_REVISION="a" * 40,
        AutomationWorkloads=lambda **kwargs: AutomationWorkloads(
            **kwargs, worker_factory=FakeWorker
        ),
    )
    namespace["AUTO_CONFIG"]["tool_call_parser"] = "hermes"
    make_runner = namespace["make_runner"]
    namespace["make_runner"] = lambda **kwargs: SimpleNamespace(
        lab=SimpleNamespace(sampling_menu=lambda *args: {"ready": True})
    )
    preparation = next(c.source for c in book.cells if c.id == "v4-preparation")
    exec(compile(preparation, "v4-preparation", "exec"), namespace)
    assert isinstance(namespace["DATASETS"], AutomationWorkloads)
    assert len(namespace["DATASETS"].training["A", 8].references) == 32
    namespace.update(RUN_REAL_GPU=False, make_runner=make_runner)
    runner = namespace["get_runner"]()
    assert runner.dataset_workloads is namespace["DATASETS"]

    # Exercise the GPU settings branch without launching a worker or a server.
    captured = {}

    def capture_settings(settings, *args, **kwargs):
        captured.update(settings)
        raise RuntimeError("captured GPU settings")

    namespace.update(RUN_REAL_GPU=True, WORKER=object(), VLLMRunnerV3=capture_settings)
    for profile in (
        namespace["PREFLIGHT"]["vllm"],
        namespace["MODEL_PROFILES"].setdefault("vllm", {}),
    ):
        profile.setdefault("fixed_server", {}).update(
            trust_remote_code=True, reasoning_parser="qwen4"
        )
    with pytest.raises(RuntimeError, match="captured GPU settings"):
        make_runner(for_model_setup=True)
    assert captured["base_workload"]["random_input_len"] == 1
    for phase in ("A", "B"):
        fixed = captured["real_preflight"][phase]["vllm"]["fixed_server"]
        assert fixed["trust_remote_code"] is True
        assert fixed["reasoning_parser"] == "qwen4"
        assert fixed["enable_auto_tool_choice"] is True
        assert fixed["tool_call_parser"] == "hermes"
