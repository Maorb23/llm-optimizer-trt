"""CPU regression coverage; real GPU acceptance is an explicit VM operation."""

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest

from llm_optimizer.experiment import multi_gpu_checks as checks
from llm_optimizer.experiment import multi_gpu_workers as workers
from llm_optimizer.experiment.multi_gpu import WorkerConfig, load_workers
from llm_optimizer.experiment.parallelism import (
    Capabilities,
    NativeParameter,
    ParallelismConfig,
    UnsupportedParallelism,
)
from llm_optimizer.experiment.parallelism_discovery import (
    merge_parameter,
    source_parameters,
)

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ("vllm", "sglang", "trtllm")


def capability_fixture(engine, *, alias_index=0, version="test-1"):
    policy = importlib.import_module(f"llm_optimizer.experiment.{engine}_policy_v3")
    parameters = {}
    for _dimension, names in policy.PARALLELISM_ALIASES.items():
        name = names[min(alias_index, len(names) - 1)]
        kind = (
            "bool"
            if name in {"enable_expert_parallel", "enable_attention_dp"}
            else "int"
        )
        parameters[name] = NativeParameter(
            name, kind, False if kind == "bool" else 1, True
        )
    flags = " ".join("--" + n.replace("_", "-") for n in parameters)
    return Capabilities(
        engine,
        version,
        "/test/engine/__init__.py",
        ("python", "serve"),
        parameters,
        flags,
        ("fixture",),
    )


def worker(tmp_path, name="w0", **kwargs):
    defaults = {
        "name": name,
        "gpus": ("0", "1"),
        "jupyter_port": 18888,
        "inference_port": 18000,
        "run_root": str(tmp_path / name),
        "threads": 3,
    }
    return WorkerConfig(**{**defaults, **kwargs})


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_parallelism_requires_positive_integers(value):
    with pytest.raises(UnsupportedParallelism):
        ParallelismConfig(tp=value)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("alias_index", (0, 1))
def test_native_resolution_uses_installed_alias(engine, alias_index):
    policy = importlib.import_module(f"llm_optimizer.experiment.{engine}_policy_v3")
    caps = capability_fixture(engine, alias_index=alias_index)
    resolution = policy.resolve_parallelism(ParallelismConfig(tp=2), caps)
    assert resolution.gpu_count == 2
    assert resolution.native == {
        next(n for n in policy.PARALLELISM_ALIASES["tp"] if n in caps.parameters): 2
    }
    assert resolution.requested.ep == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_missing_flags_and_unknown_defaults_do_not_fallback(engine):
    policy = importlib.import_module(f"llm_optimizer.experiment.{engine}_policy_v3")
    caps = capability_fixture(engine)
    tp = policy.PARALLELISM_ALIASES["tp"][0]
    with pytest.raises(UnsupportedParallelism, match="cannot establish tp"):
        policy.resolve_parallelism(
            ParallelismConfig(tp=2),
            replace(
                caps, parameters={k: v for k, v in caps.parameters.items() if k != tp}
            ),
        )
    pp = policy.PARALLELISM_ALIASES["pp"][0]
    params = {**caps.parameters, pp: NativeParameter(pp, "int")}
    # Unknown defaults force explicit unit settings instead of omission.
    assert (
        policy.resolve_parallelism(
            ParallelismConfig(tp=2), replace(caps, parameters=params)
        ).native[pp]
        == 1
    )
    params[tp] = replace(params[tp], cli_available=False)
    with pytest.raises(UnsupportedParallelism, match="no advertised CLI"):
        policy.resolve_parallelism(
            ParallelismConfig(tp=2), replace(caps, parameters=params)
        )


def test_boolean_ep_and_combination_constraints():
    from llm_optimizer.experiment.vllm_policy_v3 import resolve_parallelism

    caps = capability_fixture("vllm")
    assert (
        resolve_parallelism(ParallelismConfig(tp=2, ep=2), caps).native[
            "enable_expert_parallel"
        ]
        is True
    )
    with pytest.raises(UnsupportedParallelism, match="Boolean EP"):
        resolve_parallelism(ParallelismConfig(tp=4, ep=2), caps)
    with pytest.raises(UnsupportedParallelism, match="CP must divide"):
        resolve_parallelism(ParallelismConfig(tp=2, cp=3), caps)
    params = {
        **caps.parameters,
        "enable_expert_parallel": NativeParameter("enable_expert_parallel", "bool"),
    }
    with pytest.raises(UnsupportedParallelism, match="explicit false"):
        resolve_parallelism(ParallelismConfig(tp=2), replace(caps, parameters=params))


@pytest.mark.parametrize("known_first", [False, True])
def test_unresolved_ep_default_preserves_literal_default(known_first):
    from llm_optimizer.experiment.parallelism import resolve_native

    name = "enable_expert_parallel"
    known = source_parameters(f"{name}: bool = False", {name})[name]
    unknown = source_parameters(
        f"{name}: bool = ParallelConfig.enable_expert_parallel", {name}
    )[name]
    params = {}
    for parameter in ([known, unknown] if known_first else [unknown, known]):
        merge_parameter(params, parameter)
    aliases = {
        "tp": ("tensor_parallel_size",),
        "pp": ("pipeline_parallel_size",),
        "dp": ("data_parallel_size",),
        "ep": (name,),
        "cp": ("decode_context_parallel_size",),
    }
    for dimension, (native_name,) in aliases.items():
        if dimension != "ep":
            params[native_name] = NativeParameter(native_name, "int", 1, True)
    caps = Capabilities("vllm", "test", "/test", ("python",), params)
    resolution = resolve_native(
        ParallelismConfig(tp=2), caps, aliases,
        allocation=lambda p: p.tp * p.pp * p.dp, revision="test",
    )
    assert resolution.native == {"tensor_parallel_size": 2}
    assert resolution.requested.ep == 1


@pytest.mark.parametrize("first, second", [(False, True), (True, False), (False, 0)])
def test_conflicting_known_defaults_are_rejected(first, second):
    name = "enable_expert_parallel"
    params = {}
    merge_parameter(params, NativeParameter(name, "bool", first, True))
    with pytest.raises(UnsupportedParallelism, match="Conflicting defaults"):
        merge_parameter(params, NativeParameter(name, "bool", second, True))


def test_unresolved_ep_defaults_remain_unknown():
    name = "enable_expert_parallel"
    params = {}
    merge_parameter(params, NativeParameter(name, "bool"))
    merge_parameter(params, NativeParameter(name, "bool"))
    assert not params[name].default_known


def test_source_parser_schema_defaults_and_aliases():
    source = """
class ParallelConfig:
    pipeline_parallel_size: int = Field(default=1)
    decode_context_parallel_size: int = field(default=1)
parser.add_argument('--tp-size', '--tensor-parallel-size', type=int, default=2)
parser.add_argument('--enable-expert-parallel', action='store_true')
parser.add_argument('--data-parallel-size', type=int, default=engine_default())
"""
    names = {
        "tp_size",
        "tensor_parallel_size",
        "enable_expert_parallel",
        "data_parallel_size",
        "pipeline_parallel_size",
        "decode_context_parallel_size",
    }
    params = source_parameters(source, names)
    assert params["tp_size"].default == params["tensor_parallel_size"].default == 2
    assert (
        params["pipeline_parallel_size"].default
        == params["decode_context_parallel_size"].default
        == 1
    )
    assert params["enable_expert_parallel"].default is False
    assert not params["data_parallel_size"].default_known


def test_worker_isolation_and_overlap_rejection(tmp_path):
    config = json.loads((ROOT / "config/multi_gpu_workers.json").read_text())
    path = tmp_path / "workers.json"
    path.write_text(json.dumps(config))
    configured = load_workers(path)
    assert [w.gpus for w in configured] == [
        ("0", "1"),
        ("2", "3"),
        ("4", "5"),
        ("6", "7"),
    ]
    assert len({w.environment()["TMPDIR"] for w in configured}) == 4
    assert len({w.environment()["TRITON_CACHE_DIR"] for w in configured}) == 4
    assert len({w.environment()["HF_HUB_CACHE"] for w in configured}) == 1
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "LLM_CPU_THREADS"):
        assert all(w.environment()[key] == "8" for w in configured)
    for key, value in [
        ("gpus", ["0", "1"]),
        ("inference_port", 8000),
        ("run_root", "/workspace/runs/w0/cache"),
    ]:
        changed = json.loads(json.dumps(config))
        changed["workers"][1][key] = value
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="Overlapping"):
            load_workers(path)


def test_launch_environment_must_precede_cuda(tmp_path, monkeypatch):
    w = worker(tmp_path)
    with pytest.raises(RuntimeError, match="restart"):
        w.assert_environment()
    for key, value in w.environment().items():
        monkeypatch.setenv(key, value)
    w.assert_environment()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    with pytest.raises(RuntimeError):
        w.assert_environment()


def test_baseline_relative_cleanup_and_inventory():
    checks.compare_memory({"GPU-a": 500}, {"GPU-a": 650}, 200)
    with pytest.raises(RuntimeError, match="baseline"):
        checks.compare_memory({"GPU-a": 500}, {"GPU-a": 701}, 200)
    with pytest.raises(RuntimeError, match="inventory"):
        checks.compare_memory({"GPU-a": 500}, {"GPU-b": 500}, 200)


def test_memory_alone_is_not_sharding_evidence():
    from llm_optimizer.experiment.vllm_policy_v3 import sharding_evidence

    with pytest.raises(RuntimeError, match="distinct ranks"):
        sharding_evidence("allocated 20 GB on two GPUs", {"gpu_count": 2})
    assert sharding_evidence("[rank0] started\n[rank1] started", {"gpu_count": 2}) == [
        0,
        1,
    ]


def test_device_inspection_requires_owned_processes_on_all_gpus(tmp_path, monkeypatch):
    process = SimpleNamespace(
        pid=10,
        create_time=lambda: 42,
        children=lambda **_: [SimpleNamespace(pid=11, create_time=lambda: 43)],
    )
    monkeypatch.setattr(checks.psutil, "Process", lambda _: process)
    monkeypatch.setattr(
        checks, "allocation", lambda _: [{"uuid": "GPU-a"}, {"uuid": "GPU-b"}]
    )
    monkeypatch.setattr(
        checks, "compute_processes", lambda: [(10, "GPU-a"), (999, "GPU-b")]
    )
    with pytest.raises(RuntimeError, match="expected"):
        checks.observe_server(process, worker(tmp_path))
    monkeypatch.setattr(
        checks, "compute_processes", lambda: [(10, "GPU-a"), (11, "GPU-b")]
    )
    assert checks.observe_server(process, worker(tmp_path))["physical_gpu_uuids"] == [
        "GPU-a",
        "GPU-b",
    ]


def test_stop_never_signals_reused_or_unrelated_pid(tmp_path, monkeypatch):
    w = worker(tmp_path)
    Path(w.run_root).mkdir()
    workers.save_state(
        w,
        {
            "pid": 2,
            "created": 1,
            "config_digest": workers.config_digest(w),
            "owned": {},
        },
    )
    monkeypatch.setattr(
        workers,
        "owned_process",
        lambda *_: SimpleNamespace(cmdline=lambda: ["unrelated"]),
    )
    with pytest.raises(RuntimeError, match="Refusing"):
        workers.stop(w)
    monkeypatch.setattr(workers, "owned_process", lambda *_: None)
    monkeypatch.setattr(workers, "available_ports", lambda _: None)
    workers.stop(w)


def test_restart_checks_configuration_and_cleanup(tmp_path, monkeypatch):
    w = worker(tmp_path)
    Path(w.run_root).mkdir()
    workers.save_state(
        w,
        {
            "status": "stopped",
            "config_digest": workers.config_digest(w),
            "memory_before": {"GPU-a": 500},
        },
    )
    with pytest.raises(RuntimeError, match="configuration changed"):
        workers.stop(replace(w, gpus=("2", "3")))
    calls = []
    monkeypatch.setattr(
        workers, "verify_process_cleanup", lambda _: calls.append("processes")
    )
    monkeypatch.setattr(workers, "wait_memory", lambda *_: calls.append("memory"))
    monkeypatch.setattr(workers, "available_ports", lambda _: calls.append("ports"))
    workers.stop(w)
    assert calls == ["processes", "memory", "ports"]


@pytest.mark.parametrize("engine", ENGINES)
def test_new_notebooks_safe_and_keep_search_studies(engine, tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_WORKERS_CONFIG", raising=False)
    monkeypatch.delenv("LLM_WORKER", raising=False)
    suffix = "_" if engine == "vllm" else ""
    old = json.loads(
        (ROOT / "docs" / f"phase1_{engine}{suffix}_datasets_v4.ipynb").read_text()
    )
    new = json.loads(
        (ROOT / "docs" / f"phase1_{engine}_datasets_v4_multi_gpu.ipynb").read_text()
    )
    nbformat.validate(nbformat.from_dict(new))
    source = "\n".join(
        "".join(c["source"]) for c in new["cells"] if c["cell_type"] == "code"
    )
    assert "RUN_REAL_GPU = False" in source
    assert "ParallelismConfig(tp=2, pp=1, dp=1, ep=1, cp=1)" in source
    assert source.count("preflight_smoke(") == 1
    for forbidden in (
        "verify_runtime(",
        "SMOKE_PORT",
        "start_server(",
        "MethodType",
        "TRT140_COMPATIBILITY",
    ):
        assert forbidden not in source
    new_sources = ["".join(c["source"]) for c in new["cells"]]
    for cell in old["cells"]:
        text = "".join(cell["source"])
        if (
            text.startswith(("PREFILL_BUDGETS", "PRECISION_CHOICES", "# Enable only"))
            or " = run_objective_group(" in text
        ):
            assert text in new_sources
    namespace = {"display": lambda *_: None}
    for cell in new["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = "".join(cell["source"])
        exec(compile(text, engine, "exec"), namespace)
        if text.startswith("CAMPAIGN ="):
            namespace.update(RUN_ROOT=tmp_path, WANDB_ENABLED=False)
    assert namespace["RUN_REAL_GPU"] is False
    namespace["RUN_REAL_GPU"] = True
    with pytest.raises(RuntimeError, match="multi_gpu_workers"):
        namespace["make_runner"](for_model_setup=True)


def runner_fixture(engine, tmp_path, monkeypatch, *, version="test-1"):
    from test_campaign_v4 import prepare_notebook

    ns = prepare_notebook(engine, tmp_path / "legacy")
    ns["WANDB_ENABLED"] = False
    if engine == "trtllm":
        ns["PRECISION_CHOICES"][engine]["weight_precision"] = ["bf16"]
    legacy = ns["make_runner"]()
    policy = importlib.import_module(f"llm_optimizer.experiment.{engine}_policy_v3")
    caps = capability_fixture(engine, version=version)
    real_resolve = policy.resolve_parallelism
    monkeypatch.setattr(policy, "resolve_parallelism", lambda p: real_resolve(p, caps))
    cls = getattr(
        policy,
        {
            "vllm": "VLLMRunnerV3",
            "sglang": "SGLangRunnerV3",
            "trtllm": "TRTLLMRunnerV3",
        }[engine],
    )
    payload = legacy.payload
    configured = worker(tmp_path)
    runner = cls(
        payload["settings"],
        payload["base_spaces"],
        payload["expanded_choices"],
        payload["extra_spaces"],
        tmp_path / "ignored",
        precision_choices=payload["precision_choices"],
        trt_fp8_calibration=payload["trt_fp8_calibration"],
        requests_by_concurrency=payload["requests_by_concurrency"],
        pruning_min_completed_requests=payload["pruning_min_completed_requests"],
        worker_config=configured,
        parallelism=ParallelismConfig(tp=2),
    )
    return runner, cls, payload, configured


@pytest.mark.parametrize("engine", ENGINES)
def test_fixed_native_configuration_and_legacy_identity(engine, tmp_path, monkeypatch):
    runner, cls, payload, configured = runner_fixture(engine, tmp_path, monkeypatch)
    assert runner.lab.GPU_COUNT == 2
    assert runner.run_root == Path(configured.run_root)
    assert (
        runner.lab.RepositoryBenchmark.keywords["inference_port"]
        == configured.inference_port
    )
    assert ("multi_gpu" in runner.payload) and ("multi_gpu" not in payload)
    if engine == "trtllm":
        assert runner.lab.telemetry_options["enabled"] is False
    native = runner.lab.serialize_engine_config(engine, 8, {})
    expected = runner.lab.parallelism_resolutions[engine].native
    assert all(native[k] == v for k, v in expected.items())
    alias = next(iter(expected))
    with pytest.raises(UnsupportedParallelism, match="fixed outside"):
        runner.lab.serialize_engine_config(engine, 8, {alias: 1})
    # Legacy identity freezes the original adapter hashes and omits worker fields.
    legacy = cls(
        payload["settings"],
        payload["base_spaces"],
        payload["expanded_choices"],
        payload["extra_spaces"],
        tmp_path / "legacy-again",
        precision_choices=payload["precision_choices"],
        trt_fp8_calibration=payload["trt_fp8_calibration"],
        requests_by_concurrency=payload["requests_by_concurrency"],
        pruning_min_completed_requests=payload["pruning_min_completed_requests"],
    )
    assert legacy.payload == payload
    assert legacy.worker_benchmark_kwargs == {}


@pytest.mark.parametrize("engine", ENGINES)
def test_identity_resume_and_engine_upgrade(engine, tmp_path, monkeypatch):
    runner, cls, payload, configured = runner_fixture(engine, tmp_path, monkeypatch)
    arguments = (
        payload["settings"],
        payload["base_spaces"],
        payload["expanded_choices"],
        payload["extra_spaces"],
        tmp_path / "ignored",
    )
    kwargs = {
        "precision_choices": payload["precision_choices"],
        "worker_config": configured,
        "trt_fp8_calibration": payload["trt_fp8_calibration"],
    }
    # Use same maps as first runner to preserve its signature.
    kwargs.update(
        requests_by_concurrency=payload["requests_by_concurrency"],
        pruning_min_completed_requests=payload["pruning_min_completed_requests"],
    )
    resumed = cls(*arguments, **kwargs)
    assert resumed.run_dir == runner.run_dir
    policy = importlib.import_module(f"llm_optimizer.experiment.{engine}_policy_v3")
    resolved = runner.lab.parallelism_resolutions[engine]
    monkeypatch.setattr(
        policy,
        "resolve_parallelism",
        lambda _: replace(
            resolved, capabilities=replace(resolved.capabilities, version="test-2")
        ),
    )
    upgraded = cls(*arguments, **kwargs)
    assert upgraded.run_dir != runner.run_dir
    assert upgraded.lab.STORAGE.url != runner.lab.STORAGE.url


@pytest.mark.parametrize("engine", ENGINES)
def test_all_benchmark_factories_propagate_allocation_port_and_metadata(
    engine, tmp_path, monkeypatch
):
    runner, _, _, configured = runner_fixture(engine, tmp_path, monkeypatch)
    lab = runner.lab
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"num_attention_heads":4}')
    for phase in ("A", "B"):
        lab.MODEL_SNAPSHOTS[phase] = str(model)
        lab.REAL_PREFLIGHT[phase, engine].update(
            native_config_verified=True,
            quality_verified=True,
            expanded_choices=lab.EXPANDED_CHOICES[engine],
        )
    for key, value in configured.environment().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(checks, "available_ports", lambda ports: None)
    monkeypatch.setattr(
        checks,
        "allocation",
        lambda _: [
            {"uuid": "GPU-a", "local_device": 0},
            {"uuid": "GPU-b", "local_device": 1},
        ],
    )
    monkeypatch.setattr(
        checks, "configure_torch_threads", lambda _: None, raising=False
    )
    from llm_optimizer import bench_client

    monkeypatch.setattr(
        bench_client,
        "prepare_workload_manifest",
        lambda args: ({"requests": []}, {"port_seen": args["port"]}),
    )
    lab.RUN_REAL_GPU = True
    with runner.lock(), pytest.raises(RuntimeError, match="preflight_smoke"):
        lab.benchmark_for("A", engine, 8, "before-smoke")
    lab.multi_gpu_smoking = True
    runtime = importlib.import_module(f"llm_optimizer.experiment.runtime_{engine}_v3")
    calls = []
    monkeypatch.setattr(checks, "audit_settings", lambda b, s: None)

    def run(settings, **kwargs):
        calls.append((settings, kwargs))
        assert kwargs["gpus"] == 2
        assert kwargs["port"] == configured.inference_port
        assert f":{configured.inference_port}" in kwargs["ready_url"]
        assert (
            kwargs["workload_metadata"]["multi_gpu"]["engines"][engine]["capabilities"][
                "version"
            ]
            == "test-1"
        )
        return {
            "results": {
                "output_throughput": 12.0,
                "p95_ttft_ms": 2.0,
                "p95_e2e_latency_ms": 4.0,
                "completed": 8,
                "total_requests": 8,
                "failed": 0,
            }
        }, None

    monkeypatch.setattr(runtime, "run_single_configuration", run)
    # TRT's installed schema is exercised separately by fixture discovery tests;
    # avoid importing a CUDA package in this CPU propagation test.
    original_serialize = lab.serialize_engine_config

    def serialize(*args):
        lab.RUN_REAL_GPU = False
        try:
            return original_serialize(*args)
        finally:
            lab.RUN_REAL_GPU = True

    lab.serialize_engine_config = serialize
    lab.REST_SECONDS = 0
    for phase, label, kwargs in [
        ("A", "study-a", {}),
        ("B", "study-b", {}),
        ("B", "candidate-repeat", {"num_prompts": 8, "workload_seed": 101}),
        ("B", "held-out", {"num_prompts": 8, "workload_seed": 103}),
    ]:
        with runner.lock():
            benchmark = lab.benchmark_for(phase, engine, 8, label, **kwargs)
            assert benchmark.port == configured.inference_port
            assert benchmark.workload_metadata["port_seen"] == configured.inference_port
            benchmark.measure(engine, {}, 8)
    assert len(calls) == 4


def test_smoke_runs_both_phases_and_persists_only_success(tmp_path, monkeypatch):
    from llm_optimizer.experiment.lab import Measurement

    w = worker(tmp_path)
    resolution = SimpleNamespace(identity=lambda: {"version": "fixture"})
    lab = SimpleNamespace(
        RUN_REAL_GPU=True,
        PHASE_MODELS={"A": "a", "B": "b"},
        FRAMEWORKS=["vllm"],
        MODEL_SNAPSHOTS={"A": str(tmp_path), "B": str(tmp_path)},
        REAL_PREFLIGHT={("A", "vllm"): {}, ("B", "vllm"): {}},
        FIXED_SERVER={},
        parallelism_resolutions={"vllm": resolution},
        multi_gpu_smokes=set(),
        multi_gpu_smoking=False,
        SPACES={"single": {"vllm": {"x": [1]}}},
        regime_key=lambda _: "single",
        render_engine_config=lambda *args: {},
    )
    seen = []

    def benchmark(phase, engine, concurrency, label):
        assert lab.multi_gpu_smoking
        seen.append(phase)
        return SimpleNamespace(
            measure=lambda *args: Measurement(1, 1, 2, 2, 0, 1, 2, "MEASURED", 1, {})
        )

    lab.benchmark_for = benchmark
    from contextlib import nullcontext

    runner = SimpleNamespace(
        lab=lab, worker_config=w, run_dir=tmp_path, lock=nullcontext
    )
    assert checks.preflight_smoke(runner)["status"] == "disabled"
    assert seen == []
    assert checks.preflight_smoke(runner, enabled=True)["status"] == "passed"
    assert seen == ["A", "B"] and not lab.multi_gpu_smoking
    assert (
        len(json.loads((tmp_path / "multi-gpu-smoke-keys.json").read_text())) == 1
    )  # identical model identities


@pytest.mark.parametrize(
    "failure", [RuntimeError("startup failed"), KeyboardInterrupt()]
)
def test_supervisor_startup_failure_and_interruption_clean_owned_children(
    tmp_path, monkeypatch, failure
):
    w = worker(tmp_path)
    Path(w.run_root).mkdir()
    monkeypatch.setattr(WorkerConfig, "assert_environment", lambda _: None)
    monkeypatch.setattr(workers, "available_ports", lambda _: None)
    monkeypatch.setattr(workers, "allocation", lambda _: [{"uuid": "GPU-a"}])
    monkeypatch.setattr(workers, "memory_baseline", lambda _: {"GPU-a": 500})
    monkeypatch.setenv("JUPYTER_TOKEN", "fixture-token")
    monkeypatch.setattr(workers.signal, "signal", lambda *args: None)
    child = SimpleNamespace(pid=42, create_time=lambda: 123.0)
    parent = SimpleNamespace(create_time=lambda: 100.0, children=lambda **_: [child])
    monkeypatch.setattr(workers.psutil, "Process", lambda: parent)

    def launch(*args, **kwargs):
        raise failure

    monkeypatch.setattr(workers.subprocess, "Popen", launch)
    cleaned = []
    monkeypatch.setattr(
        workers, "terminate_owned", lambda identities: cleaned.append(dict(identities))
    )
    monkeypatch.setattr(workers, "wait_memory", lambda w, b: b)
    with pytest.raises(type(failure)):
        workers.serve(w)
    assert cleaned == [{42: 123.0}]
    state = workers.read_state(w)
    assert state["status"] == "failed"
    assert state["memory_before"] == state["memory_after"] == {"GPU-a": 500}


def test_screen_launch_inherits_visibility_auth_and_disables_fallback(
    tmp_path, monkeypatch
):
    w = worker(
        tmp_path,
        python="/existing/engine/bin/python",
        shared_models=str(tmp_path / "models"),
    )
    monkeypatch.setattr(workers, "allocation", lambda _: [])
    monkeypatch.setattr(workers, "available_ports", lambda _: None)
    monkeypatch.setattr(workers, "owned_process", lambda *_: object())
    captured = []

    def launch(command, env, check):
        captured.append((command, env))
        workers.save_state(
            w,
            {
                "status": "running",
                "pid": 42,
                "created": 123.0,
                "invocation": env["LLM_WORKER_INVOCATION"],
            },
        )

    monkeypatch.setattr(workers.subprocess, "run", launch)
    result = workers.start(w, tmp_path / "workers.json")
    command, env = captured[0]
    assert command[:2] == ["screen", "-dmS"]
    assert command[3] == "/existing/engine/bin/python"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["JUPYTER_TOKEN"]
    assert (Path(w.run_root) / "jupyter-token").stat().st_mode & 0o077 == 0
    assert result["status"] == "running"
    # The supervisor command is authenticated and disables fallback before launch.
    source = (ROOT / "src/llm_optimizer/experiment/multi_gpu_workers.py").read_text()
    assert "--ServerApp.port_retries=0" in source
    assert "--ServerApp.ip=127.0.0.1" in source


def test_installed_discovery_click_fields_and_cache(tmp_path, monkeypatch):
    from llm_optimizer.experiment import parallelism_discovery as discovery

    parsed = source_parameters(
        """
@click.option('--tp_size', type=int, default=1)
@click.option('--enable_attention_dp', is_flag=True, default=False)
def serve(): pass
""",
        {"tp_size", "enable_attention_dp"},
    )
    assert parsed["tp_size"].kind == "int"
    assert parsed["enable_attention_dp"].default is False
    root = tmp_path / "engine"
    root.mkdir()
    init = root / "__init__.py"
    init.write_text("")
    (root / "server_args.py").write_text(
        'parser.add_argument("--tp-size",type=int,default=1)'
    )
    calls = []

    def help_call(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout="--tp-size TP_SIZE", stderr="")

    monkeypatch.setattr(discovery.subprocess, "run", help_call)
    discovery._discover.cache_clear()
    args = (
        "sglang",
        "fixture",
        str(init),
        "python",
        "path",
        "visibility",
        ("tp_size",),
        ("stamp",),
    )
    first = discovery._discover(*args)
    assert discovery._discover(*args) is first
    assert len(calls) == 1 and first.parameters["tp_size"].default == 1
    discovery._discover(*args[:-1], ("new-installation",))
    assert len(calls) == 2


def test_monitoring_configuration_and_matched_overhead():
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location(
        "monitoring_tools", ROOT / "monitoring/tools.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [
        {
            "campaign_configuration": "same",
            "workload_signature": "frozen",
            "repetition": 1,
            "condition": condition,
            "metrics": {"throughput": throughput, "p95_latency": latency},
        }
        for condition, throughput, latency in [
            ("baseline", 100, 10),
            ("comparison", 98, 10.5),
        ]
    ]
    result = module.compare_measurements(rows)
    assert result["pairs"] == 1
    assert result["median_percent_change"] == pytest.approx(
        {"throughput": -2.0, "p95_latency": 5.0}
    )
    with pytest.raises(ValueError, match="Unmatched"):
        module.compare_measurements(rows[:1])
    compose = yaml.safe_load((ROOT / "monitoring/compose.yaml").read_text())
    assert set(compose["services"]) == {"dcgm", "node", "prometheus", "grafana"}
    assert set(compose["volumes"]) == {"prometheus-data", "grafana-data"}
    assert "PROF_" not in (ROOT / "monitoring/dcgm-counters.csv").read_text()
    prometheus = yaml.safe_load(
        (ROOT / "monitoring/prometheus/prometheus.yml").read_text()
    )
    assert prometheus["global"]["scrape_interval"] == "5s"
