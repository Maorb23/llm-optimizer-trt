# Fixed multi-GPU campaigns

Multi-GPU execution is opt-in. The original notebooks, default ports, GPU
selection and campaign identity remain unchanged. Start with
`ParallelismConfig(tp=2, pp=1, dp=1, ep=1, cp=1)`; these are fixed allocation
settings, never Optuna dimensions. Engine installations are managed separately.

## Workers

Edit `config/multi_gpu_workers.json` with the existing engine Python paths. It
contains the requested four disjoint GPU pairs, ports and run roots. The sample
assigns vLLM to w0/w3, SGLang to w1 and TRT to w2; choose the engine for each
worker before starting it. Stop a worker before editing its launch configuration.

From the repository, using a Python environment with the optimizer installed:

```sh
python -m llm_optimizer.experiment.multi_gpu_workers --config config/multi_gpu_workers.json start w0
python -m llm_optimizer.experiment.multi_gpu_workers --config config/multi_gpu_workers.json inspect w0
python -m llm_optimizer.experiment.multi_gpu_workers --config config/multi_gpu_workers.json stop w0
python -m llm_optimizer.experiment.multi_gpu_workers --config config/multi_gpu_workers.json restart w0
```

Start w1–w3 with the same file. `screen` and JupyterLab must already be available.
Each screen session supervises its own authenticated, localhost-only Jupyter.
Automatic port fallback is disabled. The private token is in
`<run_root>/jupyter-token`; logs and process birth times are under that same
root. Keep the configuration file at its original absolute path while a worker
is running. Notebook kernels and their server children inherit GPU visibility,
thread limits and mutable cache paths before importing CUDA.

The optional `cpu_affinity` list binds the supervisor and its descendants to
explicit CPU cores. Choose these using the VM's GPU NUMA topology; OpenMP/MKL
thread counts alone do not isolate CPUs. PyTorch intra/inter-op limits are
checked in the kernel before benchmark preparation. Immutable HF snapshots use
one shared Hub cache, whose downloads use the Hub client's file locks. Temporary
files, compilation caches, logs, ModelOpt exports and SQLite databases stay in
each worker's root. Share a ModelOpt artifact only after its export is complete.

`internal_ports` is optional: the vLLM adapter accepts one `VLLM_PORT` seed;
SGLang accepts one advertised `--nccl-port`. TRT's MPI port ownership is not
established by this adapter, so configured static TRT ports fail explicitly;
MPI's ephemeral allocation remains engine-owned. Inference/Jupyter/internal
ports must be distinct across the configuration. An occupied port fails startup.

Restart verifies owned processes and the initial GPU memory baseline before
launching another session. It never signals another worker's screen session.
If cleanup fails, inspect `worker-state.json`, `jupyter.log`, and the attempt's
`server.log` before retrying. An abrupt supervisor kill cannot promise graceful
cleanup; persisted process identities make a subsequent restart fail if tracked
processes survive rather than taking over unrelated processes.

## Notebooks and evidence

Use the new `phase1_{vllm,sglang,trtllm}_datasets_v4_multi_gpu.ipynb` notebooks.
They retain dataset preparation, search groups, quality scoring, repeats and
held-out evaluation. GPU execution defaults to false. Run the common smoke cell
after preparing models/datasets and before studies. Changing a model, fixed
profile, engine version, worker configuration or resolved native configuration
requires the corresponding smoke/configuration identity. The smoke uses the
same frozen workload and scoring path as studies.

Adapters inspect the installed package's parallelism declarations and CLI help.
Types/defaults that cannot be established cause an explicit error. Discovery is
cached per installation/source timestamps and relevant environment; it is not a
version support matrix. New native interfaces may require an adapter adjustment.
Attention backend, precision, graph and speculative constraints continue through
the existing adapters. Unsupported combinations fail; TP is never replaced by DP.

Each attempt records installed package version/location, command, requested and
native parallelism, adapter revision, discovery evidence, physical UUIDs, local
device mapping, rank evidence, memory baselines and client accounting. Successful
sharding requires distinct startup ranks **and** owned compute processes on the
allocated physical GPUs. Memory allocation alone does not establish sharding.
Engine logs with unrecognized rank syntax fail explicitly until the adapter's
rank parser is updated. TRT's incompatible engine telemetry is disabled; client
measurements and external monitoring remain available.

GPU memory after shutdown must return within `memory_tolerance_mib` (default
256 MiB) of its pre-launch baseline; zero memory use is not required. Studies,
validation and held-out evaluation all use the worker's configured inference
port, including readiness, requests and metrics. Attempt timestamps in
`*-attempts/<attempt_id>/execution.json` correlate with the monitoring time axis.

## Monitoring

Deploy `monitoring/compose.yaml` once per VM, separately from workers. Set
`GRAFANA_ADMIN_PASSWORD` privately, then run from `monitoring`:

```sh
docker compose up -d
```

The stack persists Prometheus and Grafana data in named volumes. It exposes
localhost ports 9400 (DCGM), 9100 (Node Exporter), 9090 (Prometheus), and 3000
(Grafana). Its collector list contains utilization, framebuffer memory,
temperature and power; no advanced profiling counters are enabled. Container
image references are configurable through the Compose environment. Review image
versions according to the VM's installed driver/container runtime.

Set `scrape_interval` and `evaluation_interval` in
`monitoring/prometheus/prometheus.yml` (default five seconds); coordinate
`DCGM_INTERVAL_MS` and dashboard refresh when changing the cadence. Generate the
physical UUID-to-worker mapping from the configured allocation:

```sh
python monitoring/tools.py mapping config/multi_gpu_workers.json
```

Node Exporter's textfile collector supplies these labels; recording rules and
the provisioned Grafana dashboard show individual GPUs, worker pairs, CPU, RAM,
disk capacity and disk IO. Optional compatible engine endpoints can be listed
in `monitoring/prometheus/engines.json` as Prometheus file-discovery target groups.
Those endpoints must be reachable from the Prometheus container; localhost inside
a container is not the VM host. Engine metrics remain optional and are separate
from benchmark request accounting.

## VM acceptance (execution deferred)

The repository CPU tests do not establish GPU correctness or benchmark quality.
Run acceptance on the VM in this order:

1. Run one TP=2 worker for each engine; retain smoke and attempt artifacts.
2. Check ranks and UUIDs, quality, completed/failed request counts, TTFT,
   end-to-end latency, throughput and baseline-relative cleanup.
3. Start all four workers and repeat the same frozen benchmark configurations.
4. Stop/restart one worker during the other three runs; verify their process
   identities, request accounting and attempt timelines continue independently.
5. Compare matched isolated/concurrent repetitions with identical workloads,
   seeds, native settings and completed request counts.
6. Alternate monitoring-off/on repetitions under the same conditions. Stop/start
   only the monitoring Compose stack for this comparison; retain worker identities.

Quantify both comparisons with `python monitoring/tools.py compare measurements.json`.
Input is a JSON list of rows with `campaign_configuration`, `workload_signature`,
`repetition`, `condition` (`baseline` or `comparison`), and numeric `metrics`
(e.g. throughput, p95 latency, CPU seconds). It rejects unmatched repetitions and
reports every percentage change plus the median. Keep engine/workload identity
constant; use the condition field to distinguish isolation or monitoring state.
Report dispersion and the chosen quality/SLO criteria with the raw measurements.
No monitoring overhead or concurrency slowdown is assumed negligible.
