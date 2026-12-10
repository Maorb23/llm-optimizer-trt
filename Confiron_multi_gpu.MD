# Confiron multi-GPU Optuna setup — four independent TP=2 workers

Updated: 2026-12-06.

This guide revises the previous single-GPU H100 setup for an **Ubuntu x86_64 VM with eight NVIDIA H100 GPUs**, using the `feat/multi-gpu` branch of `Maorb23/llm-optimizer-trt`. It covers engine preparation, allocation, notebooks, lifecycle operations, monitoring, and VM acceptance.

Commands in this file are instructions for the VM unless explicitly marked as local-computer commands. Writing this guide does not install packages, change drivers, launch workers, configure SSH, or perform VM acceptance.

## 1. Execution model and current implementation boundary

Run four independent Confiron workers, each with exclusive ownership of two physical GPUs. Within each worker, tensor parallelism shards one engine instance across its assigned pair. Optuna continues to optimize the existing engine search parameters.

```python
ParallelismConfig(tp=2, pp=1, dp=1, ep=1, cp=1)
```

Parallelism is fixed campaign configuration, outside Optuna's search space. `ep=1` means no expert distribution. Engine adapters translate these dimensions, discover installed capabilities, validate native settings, and determine the required allocation. Unsupported or unverifiable behavior fails explicitly.

The deployment architecture does not require these exact engine versions. The following pins are retained from the previous installation guide as a reproducible starting point:

| Component | Retained installation baseline | Isolation |
|---|---|---|
| vLLM | `0.33.0` | Host environment `~/.venv-vllm` |
| SGLang | `0.5.23` | Host environment `~/.venv-sglang` |
| TensorRT-LLM | `1.4.0rc3` | NVIDIA release container |
| Optuna | `4.9.0` | Each engine environment |
| Python | `3.12` | Each prepared environment |

Installation success does not prove adapter, model, sharding, quality, or tuning-parameter compatibility. Engine upgrades create separate multi-GPU campaign identities rather than resuming incompatible trials.

**Current container limitation:** `multi_gpu_workers` launches a local Python executable. It does not implement a Docker executor, container startup, or container-aware lifecycle management. The sample `/workspace/venvs/trtllm/bin/python` is a placeholder for an actual host interpreter; it cannot represent the Python interpreter inside your TRT container.

Therefore:

- Host vLLM and SGLang workers can use the existing launcher after their configuration is prepared.
- A TRT host installation can use that launcher only if its interpreter and runtime have already been independently validated.
- Keeping the previous TRT Docker deployment requires the container integration described in Section 6 before launching w2 through this workflow.
- Four-worker mixed-engine acceptance remains deferred until that boundary is implemented and tested. This guide does not present the current host launcher as supporting Docker.

## 2. Allocation, ports, and storage

Use one authoritative worker configuration file for the VM:

| Worker | Physical GPUs | Sample engine | Jupyter | Inference | Run root |
|---|---|---|---:|---:|---|
| w0 | 0,1 | vLLM | 8888 | 8000 | `/workspace/runs/w0` |
| w1 | 2,3 | SGLang | 8889 | 8001 | `/workspace/runs/w1` |
| w2 | 4,5 | TRT-LLM | 8890 | 8002 | `/workspace/runs/w2` |
| w3 | 6,7 | vLLM | 8891 | 8003 | `/workspace/runs/w3` |

The engine assignment is an example, not a scheduling constraint. Set each worker's engine and execution environment before starting it. The GPU pairs, ports, and roots must remain disjoint.

Changes from the old guide:

- SGLang's multi-GPU worker uses its configured inference port, `8001` in this example, rather than the legacy `30000` default.
- The old TRT `8001`/`8889` port pair now belongs to w1. TRT w2 uses `8002`/`8890`.
- Each worker gets a separate Jupyter instance. Do not switch engines within a shared Jupyter instance as the allocation mechanism.
- GPU visibility is established before Jupyter starts, so kernels and server processes inherit the allocation.
- Concurrent benchmarks are allowed on disjoint worker allocations. Never overlap jobs within the same worker allocation.

Jupyter, inference, and monitoring endpoints remain authenticated where applicable and bound to VM loopback. Jupyter's automatic port fallback is disabled.

## 3. Host preflight and repository

Run read-only host checks first:

```bash
uname -m
cat /etc/os-release
python3 --version
nvidia-smi
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv,noheader
nvidia-smi topo -m
lscpu
```

Confirm Ubuntu x86_64, eight available H100 GPUs, sufficient host RAM/disk, and the intended GPU UUIDs. Record the inventory before assigning workers.

The previous guide used a CUDA 13 / driver-family-580-or-newer baseline for its pinned engines. Preserve that deployment baseline until the requirements of the actual selected wheels and container are checked. The compatibility links in Section 14 are inherited references, not a fresh certification of those releases. Ordinary wheel/container inference generally uses its supplied CUDA runtime; host driver compatibility still matters. Do not independently replace an engine-selected PyTorch/CUDA stack to repair a driver mismatch.

Install missing prerequisites only when preparing the VM:

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs curl ca-certificates build-essential \
  python3-venv python3-dev python3-pip screen
```

Python 3.12 must be available through the VM's supported package source or a managed interpreter. If using uv, install it according to your normal host-management policy; the original guide used:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

Use existing GitHub authentication. SSH configuration and key management are outside this guide. Clone or switch without discarding local changes:

```bash
cd "$HOME"
if [ ! -d llm-optimizer-trt/.git ]; then
  git clone --branch feat/multi-gpu https://github.com/Maorb23/llm-optimizer-trt.git
else
  git -C llm-optimizer-trt status --short
  git -C llm-optimizer-trt fetch origin
  git -C llm-optimizer-trt switch feat/multi-gpu
fi
cd "$HOME/llm-optimizer-trt"
git rev-parse HEAD
mkdir -p results/notebook_h100
```

Do not force-pull or reset a checkout containing local work. If the branch is not yet available remotely, transfer or publish the intended checkout through your existing repository workflow.

Prepare persistent worker storage for the account running host workers:

```bash
sudo install -d -o "$(id -u)" -g "$(id -g)" -m 0700 \
  /workspace/runs/w0 /workspace/runs/w1 /workspace/runs/w2 /workspace/runs/w3
sudo install -d -o "$(id -u)" -g "$(id -g)" -m 0755 /workspace/models/hub
```

Shared HF snapshots use `/workspace/models/hub`. Mutable worker state stays under its run root. Ensure sufficient space for model weights, compilation caches, exports, and benchmark artifacts.

For gated models, supply `HF_TOKEN` through your existing secret-management process. Do not put tokens in the worker JSON, notebooks, committed files, or logs.

## 4. vLLM host environment

Reuse a validated existing environment. For a new environment using the retained pin:

```bash
cd "$HOME/llm-optimizer-trt"
uv venv --python 3.12 --seed --managed-python "$HOME/.venv-vllm"
source "$HOME/.venv-vllm/bin/activate"
python -m pip install --upgrade pip

# Keep the engine-selected PyTorch/CUDA stack.
uv pip install 'vllm==0.33.0'

python -m pip install -e '.[optuna,notebook,dataset,campaign,wandb]'
python -m pip install jupyterlab
python -m pip check

python - <<'PY'
import sys
import vllm, torch, optuna
print('Python:', sys.executable)
print('vLLM:', vllm.__version__, vllm.__file__)
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('Optuna:', optuna.__version__)
assert vllm.__version__ == '0.33.0'
PY

python -m vllm.entrypoints.cli.main serve --help=all
llm-optimizer --help
python -m ipykernel install --user --name llmopt-vllm \
  --display-name 'Confiron - vLLM 0.33.0'
python -m pip freeze > results/notebook_h100/requirements-vllm-0.33.0.txt
deactivate
```

The dataset extra supplies packages used by the v4 dataset workflow. Dependency installation can affect engine dependencies; inspect `pip check` and the final environment. Do not force an arbitrary Torch version or use `--no-deps` as a blanket workaround.

These commands inspect the interface and prepare a kernel. They do not establish TP=2 support or launch a serving smoke test. Use the allocated notebook smoke helper in Section 9 for execution.

## 5. SGLang host environment

Reuse a validated existing environment. For a new environment using the retained pin:

```bash
cd "$HOME/llm-optimizer-trt"
uv venv --python 3.12 --seed --managed-python "$HOME/.venv-sglang"
source "$HOME/.venv-sglang/bin/activate"
python -m pip install --upgrade pip
uv pip install --prerelease=allow 'sglang==0.5.23'

python -m pip install -e '.[optuna,notebook,dataset,campaign,wandb]'
python -m pip install jupyterlab
python -m pip check

python - <<'PY'
import sys
import sglang, torch, optuna
print('Python:', sys.executable)
print('SGLang:', sglang.__version__, sglang.__file__)
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('Optuna:', optuna.__version__)
assert sglang.__version__ == '0.5.23'
PY

python -m sglang.launch_server --help
llm-optimizer --help
python -m ipykernel install --user --name llmopt-sglang \
  --display-name 'Confiron - SGLang 0.5.23'
python -m pip freeze > results/notebook_h100/requirements-sglang-0.5.23.txt
deactivate
```

If CUDA kernels, FlashInfer, or attention backends fail, investigate the installed engine's dependency requirements. Do not copy wheel versions or workarounds from an older environment without validating them.

## 6. TensorRT-LLM release container

### 6.1 Prepare and inspect the retained image

Keep the old tested container and its data intact. Docker and NVIDIA Container Toolkit are user-managed prerequisites:

```bash
docker --version
sudo docker info >/dev/null
sudo docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

The temporary GPU-access check must run before benchmarks. Its `--gpus all` is a host capability check, not a benchmark-worker allocation.

Pull and record the selected TRT image:

```bash
export TRTLLM_IMAGE='nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc3'
sudo docker pull "$TRTLLM_IMAGE"
sudo docker image inspect "$TRTLLM_IMAGE" --format '{{json .RepoDigests}}'
```

Use the resolved image digest for reproducible deployment. Inspect the engine and install the optimizer/notebook dependencies in a separately prepared container image or persistent environment, retaining before/after package inventories:

```bash
# Inside the prepared TRT environment, with this repository mounted:
cd /workspace/llm-optimizer
python -m pip freeze > results/notebook_h100/requirements-trtllm-base-1.4.0rc3.txt
python -m pip install -e '.[optuna,notebook,dataset,campaign,wandb]'
python -m pip install jupyterlab
python -m pip check

python - <<'PY'
import sys
import tensorrt_llm, torch, optuna, pynvml
print('Python:', sys.executable)
print('TRT-LLM:', tensorrt_llm.__version__, tensorrt_llm.__file__)
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('Optuna:', optuna.__version__)
print('NVML binding:', pynvml.__file__)
assert str(tensorrt_llm.__version__).startswith('1.4.0rc3')
PY

trtllm-serve serve --help
llm-optimizer --help
python -m pip freeze > results/notebook_h100/requirements-trtllm-1.4.0rc3.txt
```

This block runs only inside a container/environment you have explicitly prepared; it is not a host command sequence that creates a supported worker. Record its image digest or environment artifact, including changes made after the base image.

Do not automatically restore old click/datasets/setuptools/Hugging Face constraints or NVML workarounds. Diagnose a reproducible conflict in the new environment first. Do not separately replace core TensorRT or Torch dependencies to satisfy unrelated package requirements.

### 6.2 Required container execution integration

The old container launch command must not be reused for multi-GPU studies: it exposes all GPUs and reserves ports now assigned to another worker.

Before starting TRT w2, the launcher needs a container execution path with these properties:

1. **GPU allocation:** expose only w2's two physical GPU UUIDs through the NVIDIA container runtime. Establish the worker's CUDA visibility before Jupyter. Translate physical identity and local numbering explicitly; host indices `4,5` cannot simply be assumed to remain local indices inside a two-GPU container.
2. **Configuration:** make the authoritative worker configuration readable in the container. The current JSON schema has no Docker executor/image fields; do not add invented fields or put a shell command in `python`. The schema and launcher must be extended together.
3. **Paths:** mount the repository, `/workspace/runs/w2`, and the shared model cache at consistent paths. Keep mutable TRT compilation, temporary files, logs, and database state in w2's root. Agree on host/container UID ownership.
4. **Networking:** retain inference `8002` and Jupyter `8890`. Host networking with loopback-bound services is one possible design; a bridge design requires explicit bind/publish/readiness handling. The existing supervisor assumes localhost and does not implement that translation.
5. **Jupyter:** use an appropriate non-root account or explicitly support Jupyter's root requirement. The current supervisor does not pass `--allow-root`.
6. **Lifecycle:** retain container ID, worker identity, process ownership, logs, and memory baseline. Stop owned engine processes gracefully and verify cleanup before restart. Do not stop unrelated containers or workers.
7. **Inventory:** preserve host physical UUIDs and container-local device mapping in metadata and smoke identity. The worker file currently requires uniform GPU notation across workers; mixed index/UUID assignments are rejected.

The monitoring exporter can inspect all GPUs independently; that does not grant benchmark containers access to all GPUs.

**Do not run `start w2` against the placeholder host TRT path.** Once container execution is implemented, document its exact supported command and test independent restart before declaring the mixed-engine deployment ready.

## 7. Prepare the authoritative worker configuration

Start from `config/multi_gpu_workers.json`. The sample uses `/workspace/venvs/...` placeholders. Use absolute paths to your existing host interpreters; JSON does not expand `~` or `$HOME`.

The following creates a local deployment copy with the vLLM and SGLang host paths corrected. It deliberately leaves the TRT entry unlaunchable until Section 6 is resolved:

```bash
cd "$HOME/llm-optimizer-trt"
python3 - <<'PY'
import json
from pathlib import Path

source = Path('config/multi_gpu_workers.json')
destination = Path('config/multi_gpu_workers.local.json')
if destination.exists():
    raise SystemExit('Deployment configuration exists; inspect/edit it rather than overwriting it')
config = json.loads(source.read_text())
paths = {
    'vllm': str(Path.home() / '.venv-vllm' / 'bin' / 'python'),
    'sglang': str(Path.home() / '.venv-sglang' / 'bin' / 'python'),
}
for worker in config['workers']:
    if worker['engine'] in paths:
        worker['python'] = paths[worker['engine']]
    worker['shared_models'] = '/workspace/models'
    worker['threads'] = 8
    worker['memory_tolerance_mib'] = 256

destination.write_text(json.dumps(config, indent=2) + '\n')
print(destination.resolve())
PY
```

Keep this file free of credentials. Set `WORKERS_CONFIG` to its absolute path for subsequent commands:

```bash
export WORKERS_CONFIG="$HOME/llm-optimizer-trt/config/multi_gpu_workers.local.json"
"$HOME/.venv-vllm/bin/python" - <<'PY'
import os
from llm_optimizer.experiment.multi_gpu import load_workers
for worker in load_workers(os.environ['WORKERS_CONFIG']):
    print(worker.name, worker.engine, worker.gpus,
          worker.jupyter_port, worker.inference_port, worker.run_root)
PY
```

Configuration validation rejects overlapping GPUs, names, ports, roots, and explicit CPU affinities. It does not certify the existence or compatibility of a container executor.

Use host GPU indices consistently for the current host-only configuration, or convert every worker to physical UUIDs. Capture the inventory after any VM replacement or GPU topology change.

### CPU and communication settings

`threads` sets per-worker OpenMP, MKL, OpenBLAS, NumExpr, and compilation thread limits. The Python helpers configure/check PyTorch intra/inter-op settings in the kernel. These limits reduce oversubscription but do not guarantee CPU isolation.

Optionally add a non-overlapping `cpu_affinity` list to each worker after inspecting `nvidia-smi topo -m` and `lscpu`. Choose cores aligned with each GPU pair's NUMA placement and budget for the OS and monitoring. Do not assume GPU indices imply CPU-core numbering.

Keep `internal_ports: []` unless configuring a verified adapter-owned interface:

- vLLM accepts one `VLLM_PORT` seed.
- SGLang accepts one advertised `--nccl-port`.
- Static TRT MPI port control is not established by the current adapter; configured static TRT internal ports fail explicitly.

Reserve any declared internal ports across the whole worker file. Do not add port or parallelism overrides to model profiles or Optuna search configurations.

## 8. Launch and manage host workers

Run from the repository with an optimizer-equipped control interpreter. The launcher starts each screen supervisor using the configured worker interpreter:

```bash
cd "$HOME/llm-optimizer-trt"
"$HOME/.venv-vllm/bin/python" -m llm_optimizer.experiment.multi_gpu_workers \
  --config "$WORKERS_CONFIG" start w0
```

Start w1 and w3 when ready, using the same configuration and control interpreter. Start one worker at a time for initial acceptance. TRT w2 remains subject to Section 6.

Lifecycle commands:

```bash
"$HOME/.venv-vllm/bin/python" -m llm_optimizer.experiment.multi_gpu_workers \
  --config "$WORKERS_CONFIG" inspect w0
"$HOME/.venv-vllm/bin/python" -m llm_optimizer.experiment.multi_gpu_workers \
  --config "$WORKERS_CONFIG" stop w0
"$HOME/.venv-vllm/bin/python" -m llm_optimizer.experiment.multi_gpu_workers \
  --config "$WORKERS_CONFIG" restart w0
```

Each worker owns a screen session, authenticated Jupyter instance, private token file, logs, and persisted process identities. A restart verifies process and GPU-memory cleanup before launching another session.

Keep the configuration at its original absolute path while workers run. Stop the affected worker before changing its engine, allocation, ports, interpreter, or root. `restart` preserves configuration; it is not a mechanism for changing configuration while a worker is active.

Use the lifecycle CLI rather than terminating a screen session directly. If the supervisor is killed abruptly, surviving tracked processes can block restart. Inspect the worker's state and logs; do not use a broad `pkill`, terminate another worker, or bypass a failed cleanup check.

### Jupyter access

Do not launch a second manual Jupyter server on the worker's port. Each worker inherits `CUDA_VISIBLE_DEVICES` before kernel startup and disables automatic port fallback.

Use your existing SSH-forwarding mechanism for the required localhost ports. For example, from the local computer, with an already configured host alias:

```bash
ssh -N \
  -L 8888:127.0.0.1:8888 \
  -L 8889:127.0.0.1:8889 \
  -L 8890:127.0.0.1:8890 \
  -L 8891:127.0.0.1:8891 \
  YOUR_EXISTING_H100_HOST_ALIAS
```

Use each worker's token from `<run_root>/jupyter-token`; keep it private. Select the kernel matching that worker's configured engine/interpreter. A globally registered kernel for another environment is not a supported way to change the worker's engine.

## 9. Multi-GPU notebooks and preflight

Use only the dedicated copies for this deployment:

- `docs/phase1_vllm_datasets_v4_multi_gpu.ipynb`
- `docs/phase1_sglang_datasets_v4_multi_gpu.ipynb`
- `docs/phase1_trtllm_datasets_v4_multi_gpu.ipynb`

The existing single-GPU notebooks retain their prior defaults and behavior.

### Model and dataset controls

The previous guide described Phase A `Qwen/Qwen3.5-0.8B` and Phase B `Qwen/Qwen3.5-4B`. Do not assume those are the defaults of these notebook copies: the vLLM copy currently initializes `MODEL` to `Qwen/Qwen3.5-4B` to compare search spaces on one model, and setup cells can update the Phase A model as well.

Before a real campaign, choose whether A/B compares the same model or the historical 0.8B/4B protocol. Set and inspect the effective `phase_models` and `model_snapshots` after model setup, ensuring any later setup cell has not overwritten that choice. Pin immutable model revisions and verify both phases independently.

Choose the intended dataset, immutable dataset revision or local-content identity, split, scorer, quality thresholds, request counts, repeat seeds, and held-out size. The shipped offline `DATA_SOURCE="fixture"` supports CPU wiring only and is rejected for real GPU campaigns. Retain the existing study groups and search spaces unless you intentionally create a new campaign configuration.

### Execution sequence

1. Open the notebook in its allocated worker and matching kernel. Run configuration cells with real execution disabled while reviewing controls.
2. Start with conservative trial counts and workload sizes. Leave study, validation, and held-out switches disabled during preparation.
3. Enable `RUN_REAL_GPU` and the explicit model-setup switch only when ready. Model setup runs under the worker lock and records allocation and resolved configuration.
4. Prepare the frozen tuning, repeat, and held-out datasets with pinned model/tokenizer identities.
5. Run the notebook's compact summary and common helper cell:

   ```python
   preflight_runner = get_runner()
   print(summary(preflight_runner))
   smoke_result = preflight_smoke(preflight_runner, enabled=RUN_REAL_GPU)
   print(smoke_result)
   ```

6. Require successful smoke for each phase/model before enabling studies. Then run a small study and inspect results before increasing the trial budget or concurrency.
7. Use the configured runner for candidate repeats and held-out evaluation. Retain the existing scoring and result views.

Real GPU execution defaults to false. A missing worker launch environment blocks real notebook setup/execution. Do not repair that by setting GPU visibility after importing CUDA; restart through the worker launcher.

The helper checks allocation, model partition constraints, port availability, lock ownership, and smoke success. Actual sharding requires distinct startup-rank evidence and owned compute processes on both allocated physical GPUs. Memory allocation alone is insufficient.

GPU memory is measured before model launch and after shutdown. Cleanup compares against that initial baseline plus `memory_tolerance_mib` (default 256 MiB), rather than requiring zero VRAM use. Do not increase the tolerance merely to conceal surviving processes.

The adapter probes requested parallelism types/defaults and native CLI support. Existing attention-backend, quantization, CUDA-graph, speculative-decoding, and model constraints still apply. CLI advertisement alone does not prove that every search combination is executable; confirm conservative settings first and retain startup failures as failures.

TRT's incompatible engine telemetry is disabled on the multi-GPU path. Client measurements and external monitoring remain available.

## 10. Centralized monitoring — deploy once per VM

Use the separate deployment in `monitoring/`:

- NVIDIA DCGM Exporter: GPU utilization, VRAM, temperature, and power.
- Node Exporter: host CPU, RAM, disk capacity, and IO.
- Prometheus: default five-second scraping and persistent time-series storage.
- Grafana: provisioned individual-GPU, worker-pair, and host-resource dashboard.

Review the configurable container-image references against the installed driver/container runtime. The supplied collector list excludes advanced profiling counters.

Generate the physical UUID-to-worker labels from the host inventory:

```bash
cd "$HOME/llm-optimizer-trt"
"$HOME/.venv-vllm/bin/python" monitoring/tools.py mapping "$WORKERS_CONFIG"
```

Deploy from `monitoring`, supplying the Grafana password privately through your normal process. One interactive option is:

```bash
cd "$HOME/llm-optimizer-trt/monitoring"
read -rsp 'Grafana admin password: ' GRAFANA_ADMIN_PASSWORD; echo
export GRAFANA_ADMIN_PASSWORD
docker compose config --quiet
docker compose up -d
unset GRAFANA_ADMIN_PASSWORD
```

Use your normal authorized Docker access method. Later Compose commands also need the required password variable available for configuration interpolation; do not put its value in committed files.

| Service | VM loopback port |
|---|---:|
| Grafana | 3000 |
| Prometheus | 9090 |
| Node Exporter | 9100 |
| DCGM Exporter | 9400 |

These ports are separate from worker ports. Access dashboards through existing localhost forwarding. Prometheus and Grafana use persistent named volumes; do not remove those volumes as part of routine worker restart.

Change `scrape_interval` and `evaluation_interval` in `monitoring/prometheus/prometheus.yml` to configure cadence. Coordinate `DCGM_INTERVAL_MS` and dashboard refresh when changing it.

Optional compatible engine endpoints can be listed in `monitoring/prometheus/engines.json`. Targets must be reachable from the Prometheus container; its own localhost is not the VM host. Optional engine scraping is separate from client request accounting and does not enable unsupported TRT engine telemetry.

Correlate dashboard time windows with attempt `started_at`/`finished_at` timestamps and worker UUID labels. Monitoring overhead must be measured, not assumed negligible.

## 11. Reproducibility, storage, and resume

Record the repository commit and dirty state, engine versions and locations, Python/Torch/CUDA versions, driver, GPU UUIDs, model/tokenizer revisions, dataset/workload identities, native settings, adapter revision, and environment/package inventories. For TRT, also record the runtime image digest and any prepared-image/environment changes.

Example host capture commands:

```bash
cd "$HOME/llm-optimizer-trt"
git rev-parse HEAD
git status --short
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv,noheader
"$HOME/.venv-vllm/bin/python" -c \
  'import sys,vllm,torch; print(sys.executable,vllm.__version__,vllm.__file__,torch.__version__,torch.version.cuda)'
"$HOME/.venv-sglang/bin/python" -c \
  'import sys,sglang,torch; print(sys.executable,sglang.__version__,sglang.__file__,torch.__version__,torch.version.cuda)'
```

Treat command outputs and environment inventories as artifacts; avoid capturing secrets.

Each worker uses this layout:

```text
/workspace/runs/wN/
  jupyter-token
  jupyter.log
  worker-state.json
  control.lock / session.lock / gpu.lock
  cache/
  tmp/
  <campaign-group>-<configuration-hash>/
    config.json
    environment.json
    studies.sqlite3
    multi-gpu-smoke.json
    multi-gpu-smoke-keys.json
    workloads/
    ...benchmark, quality, validation, and attempt artifacts...
```

Actual artifact filenames depend on the notebook/run path. Preserve attempt directories containing `execution.json` and `server.log`, not only aggregate result files.

Identical engine/configuration identities resume the same campaign. Engine upgrades, changed resolved parallelism, adapter execution revisions, or other configuration changes create separate campaign directories/databases. Do not rename an upgraded campaign into an old directory or migrate studies to bypass that separation.

Smoke approval is tied to the effective model/fixed configuration, resolution, and physical GPU allocation. Rerun the helper after relevant changes. Each attempt independently checks launch evidence and cleanup.

Share downloaded HF snapshots and completed immutable artifacts where safe. Keep mutable compilation caches, temporary files, SQLite databases, and incomplete ModelOpt exports worker-local. Back up databases using a consistent SQLite backup method or after stopping the affected writer.

## 12. VM acceptance order and performance comparisons

Local CPU regression tests validate software wiring, not engine/GPU correctness. Perform VM acceptance only after the actual host/container execution paths are available.

1. **One TP=2 worker per engine:** run each engine separately with conservative BF16 settings. Confirm rank evidence, physical/local GPU mapping, model loading, quality, finish reasons, and cleanup for both phases.
2. **Small persistent studies:** run a few trials per engine. Check completed/failed request counts, latency, throughput, failure artifacts, resume, candidate repeats, and held-out evaluation. Verify GPU cost accounting uses the two-GPU allocation.
3. **Four concurrent workers:** run identical frozen benchmark configurations and retain each worker's independent artifacts.
4. **Independent restart:** stop/restart one worker while the others continue. Verify their process identities, request accounting, and attempt timelines remain intact.
5. **Isolation comparison:** compare isolated and concurrent repetitions with the same worker/model/engine/native configuration, workload, seeds, and completed request counts. Confirm quality and failure rates remain acceptable.
6. **Monitoring comparison:** alternate monitoring-disabled and monitoring-enabled repetitions under the same conditions. Stop/start only the monitoring stack, without removing volumes or changing worker identities. Supply Compose's required password environment when operating it.

Do not change an optimization algorithm or search space during these comparisons. Set quality/SLO and acceptable slowdown criteria before interpreting the measurements.

`monitoring/tools.py compare` accepts matched repetitions. Example `measurements.json`:

```json
[
  {
    "campaign_configuration": "same-engine-model-native-configuration",
    "workload_signature": "same-frozen-workload",
    "repetition": 1,
    "condition": "baseline",
    "metrics": {"throughput": 100, "p95_latency_ms": 1000}
  },
  {
    "campaign_configuration": "same-engine-model-native-configuration",
    "workload_signature": "same-frozen-workload",
    "repetition": 1,
    "condition": "comparison",
    "metrics": {"throughput": 98, "p95_latency_ms": 1030}
  }
]
```

Run:

```bash
cd "$HOME/llm-optimizer-trt"
"$HOME/.venv-vllm/bin/python" monitoring/tools.py compare measurements.json
```

Use separate measurement files for isolated/concurrent and monitoring-off/on comparisons. The tool rejects unmatched repetitions and reports per-pair and median percentage changes. Negative throughput change means lower throughput; positive latency change means higher latency. Inspect raw accounting, quality, dispersion, and host/GPU metrics alongside those percentages. The comparison helper does not itself certify valid benchmark requests or quality.

Defer the CPU analysis agent until monitoring and concurrent benchmarks are stable.

## 13. Troubleshooting and recovery

| Symptom | Action |
|---|---|
| Missing worker environment or changed CUDA visibility | Launch through the worker CLI and restart the matching kernel before CUDA imports. |
| Occupied configured port | Inspect the owning process/worker. Stop only its owner; do not rely on Jupyter fallback. |
| Unsupported or unknown capability/default | Inspect installation discovery evidence and the adapter. Do not silently reduce TP, substitute DP, or drop a dimension. |
| Native host/port/parallelism conflict | Remove the override from the search/model profile and configure allocation through the worker/parallelism controls. |
| OOM or graph warmup failure | Inspect only the affected worker, start with conservative concurrency/graphs, and verify the model fits its two-GPU allocation. |
| Missing sharding evidence | Inspect startup logs and owned compute processes. Update the adapter's rank parser only when native evidence is understood; VRAM on two GPUs is insufficient. |
| Cleanup or restart failure | Inspect `worker-state.json`, attempt logs, owned process birth times, and baseline-relative memory. Do not terminate unrelated workers or bypass ownership checks. |
| PyTorch inter-op settings already initialized | Restart the worker kernel and rerun setup in order. |
| TRT launch points to a nonexistent host interpreter | Resolve the container execution boundary in Section 6. A `docker exec` command is not a valid `python` field. |
| TRT root/network/device-mapping failure | Validate the container account, localhost networking, mount paths, and physical UUID/local mapping through the supported container execution path. |
| Dependency or NVML conflict | Compare before/after inventories in the affected environment. Do not blindly restore old workarounds or replace the engine's Torch/CUDA stack. |
| Worker-pair dashboard has no data | Regenerate UUID labels on the host, verify the textfile mount, and check DCGM/Node scrape health. |

Never expose Jupyter publicly or disable its token authentication to make forwarding work. Preserve the old tested TRT container and persistent artifacts until the replacement has passed acceptance. Avoid broad process-kill commands and VM-wide cleanup scripts during concurrent runs.

## 14. References and repository entry points

Repository implementation and operational details:

- [Multi-GPU usage and acceptance](docs/multi_gpu.md)
- [Worker configuration template](config/multi_gpu_workers.json)
- [Worker CLI](src/llm_optimizer/experiment/multi_gpu_workers.py)
- [Common worker integration](src/llm_optimizer/experiment/multi_gpu.py)
- [Parallelism configuration](src/llm_optimizer/experiment/parallelism.py)
- [Preflight, sharding, and cleanup checks](src/llm_optimizer/experiment/multi_gpu_checks.py)
- [Monitoring deployment](monitoring/compose.yaml)
- [Multi-GPU regression tests](tests/test_multi_gpu.py)

Official references retained from the previous guide; verify them against the actual installation before VM changes:

- [vLLM releases](https://github.com/vllm-project/vllm/releases)
- [vLLM v0.33.0 GPU installation](https://docs.vllm.ai/en/v0.33.0/getting_started/installation/gpu/)
- [SGLang releases](https://github.com/sgl-project/sglang/releases)
- [SGLang installation](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/install.mdx)
- [SGLang quickstart](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/quickstart.mdx)
- [TensorRT-LLM v1.4.0rc3 installation](https://nvidia.github.io/TensorRT-LLM/1.4.0rc3/installation/installation-guide.html)
- [TensorRT-LLM 1.4.0rc3 NGC tag](https://catalog.ngc.nvidia.com/orgs/nvidia/tensorrt-llm/containers/release/1.4.0rc3/tags)
- [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
