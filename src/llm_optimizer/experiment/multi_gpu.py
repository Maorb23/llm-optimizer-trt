"""Opt-in worker allocation, reproducible identity, and runner plumbing."""

import importlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .parallelism import (
    UnsupportedParallelism,
    reject_parallelism_overrides,
)


@dataclass(frozen=True)
class WorkerConfig:
    name: str
    gpus: tuple[str, ...]
    jupyter_port: int
    inference_port: int
    run_root: str
    threads: int = 8
    cpu_affinity: tuple[int, ...] = ()
    internal_ports: tuple[int, ...] = ()
    python: str = "python"
    shared_models: str = "/workspace/models"
    memory_tolerance_mib: int = 256
    engine: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "gpus", tuple(str(g) for g in self.gpus))
        object.__setattr__(self, "cpu_affinity", tuple(self.cpu_affinity))
        object.__setattr__(self, "internal_ports", tuple(self.internal_ports))
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.name):
            raise ValueError("Invalid worker name")
        if not self.gpus or len(set(self.gpus)) != len(self.gpus):
            raise ValueError("Distinct GPU assignments required")
        if self.internal_ports and self.engine is None:
            raise ValueError("Static internal ports require an engine declaration")
        if self.engine not in {None, "vllm", "sglang", "trtllm"}:
            raise ValueError("Unknown worker engine")
        ports = (self.jupyter_port, self.inference_port, *self.internal_ports)
        if len(set(ports)) != len(ports) or any(
            type(p) is not int or not 1 <= p <= 65535 for p in ports
        ):
            raise ValueError("Distinct valid ports required")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("Positive CPU thread limit required")
        if not Path(self.run_root).is_absolute() or self.memory_tolerance_mib < 0:
            raise ValueError(
                "Absolute run root and nonnegative memory tolerance required"
            )
        if any(type(c) is not int or c < 0 for c in self.cpu_affinity):
            raise ValueError("CPU affinity must contain nonnegative CPU indices")

    @classmethod
    def from_environment(cls, required=True):
        path, name = os.environ.get("LLM_WORKERS_CONFIG"), os.environ.get("LLM_WORKER")
        if not path or not name:
            if required:
                raise ValueError(
                    "Launch through multi_gpu_workers "
                    "(LLM_WORKERS_CONFIG/LLM_WORKER missing)"
                )
            return None
        return next(w for w in load_workers(path) if w.name == name)

    def environment(self):
        root = Path(self.run_root)
        env = {
            "CUDA_VISIBLE_DEVICES": ",".join(self.gpus),
            "OMP_NUM_THREADS": str(self.threads),
            "MKL_NUM_THREADS": str(self.threads),
            "OPENBLAS_NUM_THREADS": str(self.threads),
            "NUMEXPR_NUM_THREADS": str(self.threads),
            "TORCHINDUCTOR_COMPILE_THREADS": str(self.threads),
            "LLM_CPU_THREADS": str(self.threads),
            "HF_HUB_CACHE": str(Path(self.shared_models) / "hub"),
        }
        for key, folder in {
            "TMPDIR": "tmp",
            "XDG_CACHE_HOME": "cache",
            "TRITON_CACHE_DIR": "cache/triton",
            "TORCHINDUCTOR_CACHE_DIR": "cache/inductor",
            "CUDA_CACHE_PATH": "cache/cuda",
            "VLLM_CACHE_ROOT": "cache/vllm",
            "FLASHINFER_WORKSPACE_BASE": "cache/flashinfer",
        }.items():
            env[key] = str(root / folder)
        if self.engine:
            adapter = importlib.import_module(f".{self.engine}_policy_v3", __package__)
            env.update(adapter.worker_environment(self))
        return env

    def assert_environment(self):
        expected = self.environment()
        if any(os.environ.get(key) != value for key, value in expected.items()):
            raise RuntimeError(
                "Worker environment differs; restart the Jupyter worker "
                "before importing CUDA"
            )


def load_workers(path):
    workers = [
        WorkerConfig(**row) for row in json.loads(Path(path).read_text())["workers"]
    ]
    names, gpus, ports, roots, cpus = set(), set(), set(), [], set()
    for worker in workers:
        root = Path(worker.run_root).resolve()
        assigned = set(worker.gpus)
        # A single inventory notation prevents UUID/index aliases hiding overlaps.
        if not all(g.isdecimal() for g in assigned) and not all(
            g.startswith("GPU-") for g in assigned
        ):
            raise ValueError("Use uniformly GPU indices or UUIDs")
        own_ports = {worker.jupyter_port, worker.inference_port, *worker.internal_ports}
        if worker.name in names or gpus & assigned or ports & own_ports:
            raise ValueError("Overlapping worker names, GPUs, or ports")
        if any(
            root == other or root in other.parents or other in root.parents
            for other in roots
        ):
            raise ValueError("Overlapping worker run roots")
        if cpus.intersection(worker.cpu_affinity):
            raise ValueError("Overlapping CPU affinities")
        names.add(worker.name)
        gpus.update(assigned)
        ports.update(own_ports)
        roots.append(root)
        cpus.update(worker.cpu_affinity)
    if gpus and not (
        all(g.isdecimal() for g in gpus) or all(g.startswith("GPU-") for g in gpus)
    ):
        raise ValueError("Do not mix physical UUIDs and indices across workers")
    return workers


def prepare_worker(settings, worker, parallelism, spaces):
    if len(settings["frameworks"]) != 1:
        raise ValueError("Each worker runner must select one engine")
    if worker.engine is not None and settings["frameworks"] != [worker.engine]:
        raise ValueError("Notebook engine differs from the worker launch environment")
    settings["gpu_count"] = len(worker.gpus)
    resolutions = {}
    for framework in settings["frameworks"]:
        adapter = importlib.import_module(f".{framework}_policy_v3", __package__)
        for config in spaces:
            reject_parallelism_overrides(
                config,
                adapter.PARALLELISM_ALIASES,
                getattr(adapter, "WORKER_PARAMETERS", ()),
            )
        for profiles in settings["real_preflight"].values():
            reject_parallelism_overrides(
                profiles[framework].get("fixed_server", {}),
                adapter.PARALLELISM_ALIASES,
                getattr(adapter, "WORKER_PARAMETERS", ()),
            )
        reject_parallelism_overrides(
            settings["fixed_server"].get(framework, {}),
            adapter.PARALLELISM_ALIASES,
            getattr(adapter, "WORKER_PARAMETERS", ()),
        )
        resolved = adapter.resolve_parallelism(parallelism)
        if resolved.gpu_count != len(worker.gpus):
            raise UnsupportedParallelism(
                f"Allocation needs exactly {resolved.gpu_count} GPUs; "
                f"worker has {len(worker.gpus)}"
            )
        if hasattr(adapter, "worker_native_settings"):
            from dataclasses import replace

            resolved = replace(
                resolved,
                native={
                    **resolved.native,
                    **adapter.worker_native_settings(worker, resolved.capabilities),
                },
            )
        for profiles in settings["real_preflight"].values():
            profiles[framework]["framework_version"] = resolved.capabilities.version
        resolutions[framework] = resolved
    return resolutions


def install_worker(runner, resolutions):
    lab, worker = runner.lab, runner.worker_config
    configure_torch_threads(worker, initialize=True)
    lab.worker_config = worker
    lab.parallelism_resolutions = resolutions
    smoke_file = runner.run_dir / "multi-gpu-smoke-keys.json"
    lab.multi_gpu_smokes = (
        set(json.loads(smoke_file.read_text())) if smoke_file.exists() else set()
    )
    lab.multi_gpu_smoking = False
    lab.worker_lock_owned = False
    lab.ENVIRONMENT["multi_gpu"] = runner.payload["multi_gpu"]
    # ExplicitLab and adapter classes inherit this factory. Adapter constructors
    # subsequently replace the implementation but retain these keyword args.
    from functools import partial

    lab.RepositoryBenchmark = partial(
        lab.RepositoryBenchmark, **runner.worker_benchmark_kwargs
    )


def native_settings(lab, config, aliases):
    if not getattr(lab, "worker_config", None):
        return config
    adapter = importlib.import_module(f".{lab.FRAMEWORKS[0]}_policy_v3", __package__)
    reject_parallelism_overrides(
        config, aliases, getattr(adapter, "WORKER_PARAMETERS", ())
    )
    resolution = lab.parallelism_resolutions[lab.FRAMEWORKS[0]]
    native = {**config, **resolution.native}
    adapter = importlib.import_module(f".{lab.FRAMEWORKS[0]}_policy_v3", __package__)
    if hasattr(adapter, "worker_native_settings"):
        native.update(
            adapter.worker_native_settings(lab.worker_config, resolution.capabilities)
        )
    return native


def native_registry(lab, registry):
    if not getattr(lab, "worker_config", None):
        return registry
    from llm_optimizer.args import ArgConfig

    return {
        **registry,
        **{
            k: ArgConfig[type(v)](name=k)
            for k, v in native_settings(lab, {}, {}).items()
        },
    }


def summary(runner):
    worker = runner.worker_config
    return {
        "worker": worker.name,
        "gpus": worker.gpus,
        "jupyter": worker.jupyter_port,
        "inference": worker.inference_port,
        "storage": str(runner.run_dir / "studies.sqlite3"),
        "engines": {
            k: {
                "version": v.capabilities.version,
                "parallelism": asdict(v.requested),
                "native": v.native,
                "telemetry": v.telemetry,
            }
            for k, v in runner.lab.parallelism_resolutions.items()
        },
    }


def configure_torch_threads(worker, initialize=False):
    """Apply PyTorch's separate intra/inter-op limits in this worker kernel."""
    import sys

    torch = sys.modules.get("torch")
    if torch is None and initialize:
        import importlib.util

        if importlib.util.find_spec("torch") is not None:
            import torch
    if torch is None:
        return
    torch.set_num_threads(worker.threads)
    if torch.get_num_interop_threads() != worker.threads:
        try:
            torch.set_num_interop_threads(worker.threads)
        except RuntimeError as exc:
            raise RuntimeError(
                "PyTorch inter-op threads already initialized; "
                "restart this worker kernel"
            ) from exc


def verify_worker_precision(values, precision_choices):
    adapter = importlib.import_module(
        f".{values['frameworks'][0]}_policy_v3", __package__
    )
    adapter.verify_multi_gpu_precision(values, precision_choices)
