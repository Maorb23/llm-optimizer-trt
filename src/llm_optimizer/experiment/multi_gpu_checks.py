"""Allocation, smoke, rank/device evidence and baseline-relative cleanup checks."""

import importlib
import json
import socket
import subprocess
import time
from pathlib import Path

import psutil


def available_ports(ports):
    sockets = []
    try:
        for port in ports:
            sock = socket.socket()
            sockets.append(sock)
            # Match server port reuse: closed connections in TIME_WAIT are
            # reusable, while an active listener must still fail this check.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    finally:
        for sock in sockets:
            sock.close()


def gpu_inventory():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return [
        {
            "index": index.strip(),
            "uuid": uuid.strip(),
            "memory_mib": int(memory.strip()),
        }
        for index, uuid, memory in (row.split(",") for row in rows.strip().splitlines())
    ]


def allocation(worker):
    inventory = gpu_inventory()
    selected = []
    for local, device in enumerate(worker.gpus):
        row = next((r for r in inventory if device in {r["index"], r["uuid"]}), None)
        if row is None:
            raise RuntimeError(f"Missing physical GPU {device}")
        selected.append({**row, "local_device": local})
    if len({r["uuid"] for r in selected}) != len(selected):
        raise RuntimeError("GPU assignment aliases overlap")
    return selected


def memory_baseline(worker):
    return {r["uuid"]: r["memory_mib"] for r in allocation(worker)}


def compare_memory(before, after, tolerance_mib):
    if before.keys() != after.keys():
        raise RuntimeError("GPU inventory changed during execution")
    excess = {
        uuid: after[uuid] - baseline
        for uuid, baseline in before.items()
        if after[uuid] - baseline > tolerance_mib
    }
    if excess:
        raise RuntimeError(
            f"GPU memory above initial baseline + {tolerance_mib} MiB: {excess}"
        )


def wait_memory(worker, before, timeout=30):
    deadline = time.monotonic() + timeout
    while True:
        try:
            after = memory_baseline(worker)
            compare_memory(before, after, worker.memory_tolerance_mib)
            return after
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def compute_processes():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return [
        (int(pid.strip()), uuid.strip())
        for pid, uuid in (
            line.split(",") for line in output.splitlines() if line.strip()
        )
    ]


def observe_server(process, worker):
    parent = psutil.Process(process.pid)
    owned = [parent, *parent.children(recursive=True)]
    identities = {p.pid: p.create_time() for p in owned}
    devices = {uuid for pid, uuid in compute_processes() if pid in identities}
    expected = {r["uuid"] for r in allocation(worker)}
    if devices != expected:
        raise RuntimeError(f"Owned server processes use {devices}, expected {expected}")
    return {"processes": identities, "physical_gpu_uuids": sorted(devices)}


def verify_process_cleanup(identities):
    survivors = []
    for pid, created in identities.items():
        try:
            process = psutil.Process(int(pid))
            if (
                process.create_time() == created
                and process.status() != psutil.STATUS_ZOMBIE
            ):
                survivors.append(pid)
        except psutil.NoSuchProcess:
            pass
    if survivors:
        raise RuntimeError(f"Owned processes survived shutdown: {survivors}")


def smoke_key(lab, phase, framework):
    model = Path(lab.MODEL_SNAPSHOTS[phase])
    config = model / "config.json"
    import hashlib

    return json.dumps(
        {
            "model": str(model.resolve()),
            "revision": lab.REAL_PREFLIGHT[phase, framework].get("model_revision"),
            "model_config": hashlib.sha256(config.read_bytes()).hexdigest()
            if config.exists()
            else None,
            "resolution": lab.parallelism_resolutions[framework].identity(),
            "physical_allocation": [
                {k: v for k, v in row.items() if k != "memory_mib"}
                for row in allocation(lab.worker_config)
            ]
            if getattr(lab, "worker_config", None)
            else None,
            "fixed": {
                **lab.FIXED_SERVER.get(framework, {}),
                **lab.REAL_PREFLIGHT[phase, framework].get("fixed_server", {}),
            },
        },
        sort_keys=True,
    )


def benchmark_preflight(benchmark):
    lab = benchmark._context
    worker = lab.worker_config
    worker.assert_environment()
    from .multi_gpu import configure_torch_threads

    configure_torch_threads(worker)
    adapter = importlib.import_module(f".{benchmark.framework}_policy_v3", __package__)
    adapter.validate_parallel_model(
        benchmark.model, lab.parallelism_resolutions[benchmark.framework]
    )
    if not lab.worker_lock_owned:
        raise RuntimeError("Worker GPU lock must be held during execution")
    available_ports((worker.inference_port, *worker.internal_ports))
    benchmark.environment["multi_gpu"] = lab.ENVIRONMENT["multi_gpu"]
    benchmark.environment["multi_gpu_allocation"] = allocation(worker)
    if (
        not lab.multi_gpu_smoking
        and smoke_key(lab, benchmark.phase, benchmark.framework)
        not in lab.multi_gpu_smokes
    ):
        raise RuntimeError(
            "Run preflight_smoke for this engine/model/configuration before studies"
        )


def audit_settings(benchmark, settings):
    import re

    caps = benchmark._context.parallelism_resolutions[benchmark.framework].capabilities
    advertised = set(re.findall(r"--[a-z][a-z0-9_-]*", caps.help_text))
    used = {
        arg.split("=", 1)[0]
        for arg in settings["server_cmd_args"]
        if arg.startswith("--")
    }
    if used - advertised:
        raise RuntimeError(
            f"Installed engine does not advertise settings: {sorted(used - advertised)}"
        )


def preflight_smoke(runner, *, enabled=False, concurrency=1):
    """Run real frozen-workload smoke per model, then permit this runner's studies.

    Uses the existing benchmark and scoring path, including its request accounting.
    No GPU work occurs unless both explicit execution switches are enabled.
    """
    if not enabled:
        return {"status": "disabled"}
    lab = runner.lab
    if runner.worker_config is None or not lab.RUN_REAL_GPU:
        raise RuntimeError("Smoke requires a configured worker and RUN_REAL_GPU=True")
    reports = []
    with runner.lock():
        keys = {
            smoke_key(lab, phase, framework)
            for phase in lab.PHASE_MODELS
            for framework in lab.FRAMEWORKS
        }
        lab.multi_gpu_smokes.difference_update(keys)
        key_path = runner.run_dir / "multi-gpu-smoke-keys.json"
        key_path.write_text(json.dumps(sorted(lab.multi_gpu_smokes)))
        passed = set()
        lab.multi_gpu_smoking = True
        try:
            for phase in lab.PHASE_MODELS:
                for framework in lab.FRAMEWORKS:
                    benchmark = lab.benchmark_for(
                        phase, framework, concurrency, "multi-gpu-smoke"
                    )
                    space = lab.SPACES[lab.regime_key(concurrency)][framework]
                    config = lab.render_engine_config(
                        framework,
                        concurrency,
                        {k: v[len(v) // 2] for k, v in space.items()},
                    )
                    measurement = benchmark.measure(framework, config, concurrency)
                    execution = measurement.execution or {}
                    if (
                        measurement.failed
                        or measurement.completed != measurement.total_requests
                    ):
                        raise RuntimeError("Smoke request accounting failed")
                    evaluation = execution.get("dataset_v4", {})
                    # Dataset benchmark already enforces its quality constraints.
                    if evaluation.get("quality_feasible") is False:
                        raise RuntimeError("Smoke quality constraints failed")
                    passed.add(smoke_key(lab, phase, framework))
                    reports.append(
                        {"phase": phase, "framework": framework, "execution": execution}
                    )
        finally:
            lab.multi_gpu_smoking = False
        lab.multi_gpu_smokes.update(passed)
    path = runner.run_dir / "multi-gpu-smoke.json"
    path.write_text(json.dumps(reports, indent=2, default=str))
    (runner.run_dir / "multi-gpu-smoke-keys.json").write_text(
        json.dumps(sorted(lab.multi_gpu_smokes))
    )
    return {"status": "passed", "artifact": str(path)}


def begin_attempt(metadata):
    from .multi_gpu import WorkerConfig

    if "multi_gpu" not in metadata:
        return None
    worker = WorkerConfig(**metadata["multi_gpu"]["worker"])
    return worker, memory_baseline(worker)


def ready_attempt(state, process, telemetry):
    if state is None:
        return
    worker, before = state
    evidence = observe_server(process, worker)
    telemetry.data["multi_gpu_devices"] = evidence
    telemetry.data["gpu_memory_before_mib"] = before
    telemetry.save()


def finish_attempt(state, framework, metadata, telemetry):
    if state is None:
        return
    worker, before = state
    evidence = telemetry.data.get("multi_gpu_devices", {})
    verify_process_cleanup(evidence.get("processes", {}))
    after = wait_memory(worker, before)
    telemetry.data["gpu_memory_after_mib"] = after
    # Startup failure still verifies cleanup; preserve the original failure.
    if not evidence:
        return
    adapter = importlib.import_module(f".{framework}_policy_v3", __package__)
    resolution = metadata["multi_gpu"]["engines"][framework]
    ranks = adapter.sharding_evidence(
        Path(telemetry.data["server_log"]).read_text(), resolution
    )
    telemetry.data["multi_gpu_ranks"] = ranks
    telemetry.save()


def require_rank_evidence(log, patterns, required):
    import re

    ranks = set()
    for pattern in patterns:
        ranks.update(int(n) for n in re.findall(pattern, log, re.I))
    if not set(range(required)) <= ranks:
        raise RuntimeError(
            f"Startup log cannot confirm {required} distinct ranks; "
            f"found {sorted(ranks)}"
        )
    return sorted(ranks)
