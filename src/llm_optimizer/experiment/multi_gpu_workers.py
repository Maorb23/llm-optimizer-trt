"""One screen/Jupyter supervisor per explicitly allocated worker.

Run with --config workers.json start w0 (or inspect/stop/restart).
"""

import argparse
import fcntl
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import psutil

from .multi_gpu import WorkerConfig, load_workers
from .multi_gpu_checks import (
    allocation,
    available_ports,
    memory_baseline,
    verify_process_cleanup,
    wait_memory,
)


def state_path(worker):
    return Path(worker.run_root) / "worker-state.json"


def save_state(worker, state):
    path = state_path(worker)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def read_state(worker):
    path = state_path(worker)
    return json.loads(path.read_text()) if path.exists() else {}


def config_digest(worker):
    return hashlib.sha256(
        json.dumps(asdict(worker), sort_keys=True).encode()
    ).hexdigest()


def owned_process(pid, created):
    if int(pid) <= 0 or created is None:
        return None
    try:
        process = psutil.Process(int(pid))
        if (
            process.create_time() == created
            and process.status() != psutil.STATUS_ZOMBIE
        ):
            return process
    except psutil.NoSuchProcess:
        pass
    return None


def inspect(worker):
    state = read_state(worker)
    state["alive"] = (
        bool(owned_process(state.get("pid", -1), state.get("created")))
        if state
        else False
    )
    return state


def stop(worker, timeout=180):
    state = inspect(worker)
    if state.get("config_digest") and state["config_digest"] != config_digest(worker):
        raise RuntimeError(
            "Worker configuration changed; restore its launch configuration "
            "before stopping/restarting"
        )
    if state.get("alive"):
        process = owned_process(state["pid"], state["created"])
        # Creation time and original command protect against PID reuse/state mistakes.
        command = process.cmdline() if process is not None else []
        if (
            "llm_optimizer.experiment.multi_gpu_workers" not in command
            or "_serve" not in command
        ):
            raise RuntimeError(
                "Refusing to signal a process outside the worker supervisor"
            )
        process.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while owned_process(state["pid"], state["created"]):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Supervisor did not finish graceful cleanup; inspect worker logs"
                )
            time.sleep(0.2)
    state = read_state(worker)
    verify_process_cleanup(state.get("owned", {}))
    if state.get("memory_before"):
        wait_memory(worker, state["memory_before"])
    available_ports(
        (worker.jupyter_port, worker.inference_port, *worker.internal_ports)
    )
    return state


def start(worker, config):
    root = Path(worker.run_root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if inspect(worker).get("alive"):
        raise RuntimeError("Worker is already running")
    previous = read_state(worker)
    if previous:
        # Restart is conditional on verified cleanup of the previous allocation.
        previous_worker = (
            WorkerConfig(**previous["worker"]) if "worker" in previous else worker
        )
        stop(previous_worker)
    available_ports(
        (worker.jupyter_port, worker.inference_port, *worker.internal_ports)
    )
    allocation(worker)
    env = {
        **os.environ,
        **worker.environment(),
        "LLM_WORKER": worker.name,
        "LLM_WORKERS_CONFIG": str(Path(config).resolve()),
    }
    for key in (
        "TMPDIR",
        "XDG_CACHE_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "VLLM_CACHE_ROOT",
        "FLASHINFER_WORKSPACE_BASE",
        "HF_HUB_CACHE",
    ):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    token_path = root / "jupyter-token"
    if not token_path.exists():
        fd = os.open(token_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_urlsafe(32))
    token = token_path.read_text().strip()
    if not token or token_path.stat().st_mode & 0o077:
        raise RuntimeError("Jupyter token file must be nonempty and private (0600)")
    env["JUPYTER_TOKEN"] = token
    session = f"llm-{worker.name}-{config_digest(worker)[:8]}"
    invocation = secrets.token_hex(12)
    env["LLM_WORKER_INVOCATION"] = invocation
    command = [
        "screen",
        "-dmS",
        session,
        worker.python,
        "-m",
        "llm_optimizer.experiment.multi_gpu_workers",
        "--config",
        str(Path(config).resolve()),
        "_serve",
        worker.name,
    ]
    subprocess.run(command, env=env, check=True)
    deadline = time.monotonic() + 40
    try:
        while time.monotonic() < deadline:
            state = read_state(worker)
            if state.get("invocation") == invocation:
                if state.get("status") == "running" and inspect(worker).get("alive"):
                    return state
                if state.get("status") in {"failed", "stopped"}:
                    raise RuntimeError(
                        f"Jupyter startup failed: {state.get('error', '')}"
                    )
            time.sleep(0.2)
        raise RuntimeError(
            "Worker startup timed out; inspect worker-state.json and jupyter.log"
        )
    except BaseException:
        state = read_state(worker)
        if state.get("invocation") == invocation:
            stop(worker)
        raise


def terminate_owned(identities, grace=15):
    # Stop deepest descendants first, before kernels, Jupyter and screen exit.
    levels = {}
    for pid, created in identities.items():
        process = owned_process(pid, created)
        if process is None:
            continue
        try:
            depth = sum(parent.pid in identities for parent in process.parents())
            levels.setdefault(depth, []).append(process)
        except psutil.NoSuchProcess:
            pass
    for depth in sorted(levels, reverse=True):
        processes = levels[depth]
        for process in processes:
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(processes, timeout=grace)
        for process in alive:
            if owned_process(process.pid, identities[process.pid]):
                process.kill()
        psutil.wait_procs(alive, timeout=5)
    verify_process_cleanup(identities)


def serve(worker):
    worker.assert_environment()
    root = Path(worker.run_root)
    with (root / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Also exclude an executing detached notebook/campaign from a prior session.
        with (root / "gpu.lock").open("a") as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            available_ports(
                (worker.jupyter_port, worker.inference_port, *worker.internal_ports)
            )
        if worker.cpu_affinity:
            psutil.Process().cpu_affinity(list(worker.cpu_affinity))
        event = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: event.set())
        signal.signal(signal.SIGINT, lambda *_: event.set())
        state = {
            "pid": os.getpid(),
            "created": psutil.Process().create_time(),
            "config_digest": config_digest(worker),
            "worker": asdict(worker),
            "invocation": os.environ.get("LLM_WORKER_INVOCATION"),
            "status": "starting",
            "owned": {},
            "allocation": allocation(worker),
            "memory_before": memory_baseline(worker),
        }
        save_state(worker, state)
        parent = psutil.Process()
        error = None
        try:
            if not os.environ.get("JUPYTER_TOKEN"):
                raise RuntimeError("Authenticated Jupyter token missing")
            log_fd = os.open(
                root / "jupyter.log", os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600
            )
            with os.fdopen(log_fd, "a") as log:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "jupyter",
                        "lab",
                        "--no-browser",
                        "--ServerApp.ip=127.0.0.1",
                        f"--ServerApp.port={worker.jupyter_port}",
                        "--ServerApp.port_retries=0",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                deadline = time.monotonic() + 30
                while not event.wait(0.2):
                    for child in parent.children(recursive=True):
                        try:
                            state["owned"][child.pid] = child.create_time()
                        except psutil.NoSuchProcess:
                            pass
                    if process.poll() is not None:
                        raise RuntimeError(f"Jupyter exited with {process.returncode}")
                    if state["status"] == "starting":
                        try:
                            with __import__("socket").create_connection(
                                ("127.0.0.1", worker.jupyter_port), timeout=0.2
                            ):
                                state["status"] = "running"
                        except OSError:
                            if time.monotonic() >= deadline:
                                raise RuntimeError(
                                    "Jupyter readiness timed out"
                                ) from None
                    save_state(worker, state)
        except BaseException as exc:
            error = exc
            state["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            state["status"] = "stopping"
            save_state(worker, state)
            try:
                for child in parent.children(recursive=True):
                    state["owned"][child.pid] = child.create_time()
                terminate_owned(state["owned"])
                available_ports(
                    (worker.jupyter_port, worker.inference_port, *worker.internal_ports)
                )
                state["memory_after"] = wait_memory(worker, state["memory_before"])
                state["status"] = "failed" if error else "stopped"
            except BaseException as exc:
                state.update(status="cleanup_failed", error=str(exc))
                raise
            finally:
                save_state(worker, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "action", choices=("start", "inspect", "stop", "restart", "_serve")
    )
    parser.add_argument("worker")
    args = parser.parse_args()
    workers = load_workers(args.config)
    worker = next((w for w in workers if w.name == args.worker), None)
    if worker is None:
        parser.error("Unknown worker")
    if args.action == "_serve":
        serve(worker)
        return
    Path(worker.run_root).mkdir(parents=True, exist_ok=True, mode=0o700)
    with (Path(worker.run_root) / "control.lock").open("a") as control:
        fcntl.flock(control, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "restart":
            stop(worker)
            result = start(worker, args.config)
        else:
            result = {
                "start": lambda: start(worker, args.config),
                "stop": lambda: stop(worker),
                "inspect": lambda: inspect(worker),
            }[args.action]()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
