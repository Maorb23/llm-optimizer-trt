"""Build the opt-in AutomationBench notebook from the current multi-GPU V4 book."""

# ruff: noqa: E501 -- preserve source notebook cell text in the code templates.

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/phase1_vllm_datasets_v4_multi_gpu.ipynb"
TARGET = ROOT / "docs/phase1_vllm_datasets_v4_multi_gpu_auto.ipynb"


def cell(kind, identifier, text):
    result = {
        "cell_type": kind,
        "id": identifier,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    book = copy.deepcopy(json.loads(SOURCE.read_text()))
    # Model-specific GPQA/HumanEval recipe cells belong to the original notebook.
    book["cells"] = [
        c for c in book["cells"] if not c.get("id", "").startswith("gemma26-")
    ]
    for c in book["cells"]:
        identifier = c.get("id")
        text = "".join(c["source"])
        if c["cell_type"] == "code":
            c.update(execution_count=None, outputs=[])
        if identifier == "phase1-00":
            text = """# Phase 1: vLLM V4 multi-GPU AutomationBench

Opt-in `simple` / `limited_zapier` tasks with the existing engine lifecycle,
worker allocation, samplers, search spaces, scalar/Pareto objectives and SQLite
resume logic. Concurrency counts active agents. Objective E2E/TTFT remain
**per inference request**; task latency and correctness are separate artifacts.
ITL is measured between streamed chunks, not asserted to be token-level timing.

GPU execution, model downloads and optimization are disabled by default.
Live agent pruning is disabled: request checkpoints do not describe equal task
progress. Existing non-pruned objective cells remain available unchanged.
"""
        elif identifier == "phase1-02":
            text += "\nfrom llm_optimizer.experiment.v4.automationbench import (\n    AutomationSettings, AutomationWorkloads, BENCHMARK_REVISION,\n)\n"
        elif identifier == "phase1-04":
            text = text.replace(
                'CAMPAIGN = "phase1-vllm-datasets-v4-multi-gpu"',
                'CAMPAIGN = "phase1-vllm-datasets-v4-multi-gpu-auto"',
            )
            text = text.replace(
                'RUN_NAME = "fp8-clean-retry-01"', 'RUN_NAME = "auto-baseline-01"'
            )
            text = text.replace(
                "CONCURRENCIES = [1, 8, 16, 32, 128]", "CONCURRENCIES = [1, 8]"
            )
            text = text.replace(
                "REQUESTS_BY_CONCURRENCY = {1: 32, 8: 62, 16: 125, 32: 250, 128: 1000}",
                "REQUESTS_BY_CONCURRENCY = {1: 32, 8: 32}",
            )
            text = text.replace(
                'DATA_SOURCE = "fixture"', 'DATA_SOURCE = "automationbench"'
            )
            text = text.replace(
                'GENERATION = Generation(output_tokens=256, eos="stop", thinking="default")',
                'GENERATION = Generation(output_tokens=1024, eos="stop", thinking="default", seed=2026)',
            )
            text = text.replace("HELD_OUT_COUNT = 32", "HELD_OUT_COUNT = 40")
            text = text.replace(
                "DATASET_REPEAT_REQUESTS = 1000", "DATASET_REPEAT_REQUESTS = 32"
            )
            text = text.replace("VALIDATION_REPEATS = 5", "VALIDATION_REPEATS = 3")
            text += """

# Install upstream separately; never install its dependencies in the vLLM environment.
AUTO_CONFIG = {
    "checkout": "/workspace/AutomationBench",
    "python": "/workspace/AutomationBench/.venv/bin/python",
    "revision": BENCHMARK_REVISION,
    "tool_call_parser": "REPLACE_WITH_VERIFIED_PARSER",
    "max_turns": 8,
    "task_timeout_s": 300,
    "request_timeout_s": 120,
    "worker_timeout_s": 7200,
    "clock": "2026-02-20T12:00:00+00:00",
    "seed": 2026,
    "warmup_tasks": 1,
}
AUTO_TOOL_CALLING_VERIFIED = False  # set only after the tool-calling smoke succeeds
AUTO_MIN_ACCURACY = None  # set a baseline-derived quality floor before optimization
RUN_AUTO_SMOKE = False
RUN_AUTO_BASELINE = False
"""
        elif identifier == "phase1-11":
            # The original notebook has independent FP8 axes. Start the new book at BF16.
            text = text.replace('["bf16", "fp8"]', '["bf16"]')
        elif identifier == "phase1-12":
            text = text.replace(
                'settings["base_workload"]["dataset_name"] = "frozen_chat_v4"',
                'settings["base_workload"]["dataset_name"] = (\n'
                '                "automationbench_simple" if DATA_SOURCE == "automationbench"\n'
                '                else "frozen_chat_v4")',
            )
            text = text.replace(
                "    runner = VLLMRunnerV3(",
                """    if DATA_SOURCE == "automationbench" and RUN_REAL_GPU:
        # Positive placeholder required by shared validation; task prompts come from the harness.
        settings["base_workload"].update(random_input_len=1,
                                         random_output_len=GENERATION.output_tokens)
        if AUTO_CONFIG["tool_call_parser"].startswith("REPLACE"):
            raise ValueError("Select the parser for the pinned checkpoint before native audit")
        if not for_model_setup and (RUN_STUDIES or RUN_VALIDATION or RUN_HELD_OUT):
            if not AUTO_TOOL_CALLING_VERIFIED or AUTO_MIN_ACCURACY is None:
                raise ValueError("Run smoke/baseline, then set parser verification and accuracy floor")
        for preflight in settings["real_preflight"].values():
            fixed = preflight["vllm"].setdefault("fixed_server", {})
            fixed.update(enable_auto_tool_choice=True,
                         tool_call_parser=AUTO_CONFIG["tool_call_parser"])
    runner = VLLMRunnerV3(""",
            )
        elif identifier == "v4-preparation":
            text = text.replace(
                "        MODEL, MODEL_REVISION, MODEL_SNAPSHOT, PHASE_B_MODEL, PHASE_B_SNAPSHOT,",
                "        MODEL, MODEL_REVISION, MODEL_SNAPSHOT, PHASE_B_MODEL, PHASE_B_SNAPSHOT,\n        AUTO_CONFIG, AUTO_MIN_ACCURACY,",
            )
            needle = 'if DATA_SOURCE != "legacy_random":\n'
            assert needle in text
            text = text.replace(
                needle,
                """if DATA_SOURCE == "automationbench":
    if TOKEN_BUCKETS_BY_CONCURRENCY:
        raise ValueError("Live trajectories use natural task sampling, not token buckets")
    if not SCORE_QUALITY:
        raise ValueError("AutomationBench always evaluates deterministic task correctness")
    if RUN_REAL_GPU:
        DATASETS = AutomationWorkloads(
            settings=AutomationSettings(**AUTO_CONFIG), generation=GENERATION,
            models={"A": MODEL, "B": PHASE_B_MODEL or MODEL},
            revisions={p: MODEL_REVISION for p in ("A", "B")},
            requests=REQUESTS_BY_CONCURRENCY, repeat_count=DATASET_REPEAT_REQUESTS,
            repeat_seeds=range(VALIDATION_SEED, VALIDATION_SEED + VALIDATION_REPEATS),
            held_out_count=HELD_OUT_COUNT, sampling_seed=SAMPLING_SEED,
            thresholds=QUALITY_THRESHOLDS + (() if AUTO_MIN_ACCURACY is None
                                            else (("accuracy", AUTO_MIN_ACCURACY),)),
            thinking_verified=THINKING_TEMPLATE_VERIFIED,
        )
    else:
        DATASETS = None
        print("AutomationBench preparation deferred: GPU execution is disabled.")
elif DATA_SOURCE != "legacy_random":
""",
                1,
            )
        elif identifier in {"phase1-31", "2314dc4e", "74624732"}:
            text = text.replace(
                "if RUN_REAL_GPU and RUN_STUDIES:",
                'if RUN_REAL_GPU and RUN_STUDIES and DATA_SOURCE != "automationbench":',
            )
        c["source"] = text.splitlines(keepends=True)

    setup = cell(
        "markdown",
        "auto-install",
        """## CPU harness setup

Run these commands separately on the GPU node (once per checkout). The GPU
notebook keeps its current Python environment; the harness uses Python 3.13.

```sh
git clone https://github.com/zapier/AutomationBench.git /workspace/AutomationBench
git -C /workspace/AutomationBench checkout --detach 4a8e1061254004d9dac807054eed33fad7d1ff14
cd /workspace/AutomationBench
uv sync --frozen --no-dev --python 3.13
```

Set the worker paths and the checkpoint's tool parser in `AUTO_CONFIG`, then
follow the existing model setup/native audit and frozen preparation cells.
Run the smoke and baseline cells before enabling studies. Set an accuracy floor
from the baseline, update `AUTO_MIN_ACCURACY`, and rerun preparation.

The worker requires a clean pinned checkout and the reviewed verifiers 0.2.1
lock. Each attempt validates the worker identity. Simulation RNG/UUID/clock
controls are task-local; model trajectories can still vary with batching.
The 8-turn cap is an experimental setting, not the upstream 50-step default.
Compare it with 50 before freezing the campaign if tasks hit the cap.

The existing samplers/search menus remain available. Precision defaults to BF16
in this book. Keep engine parallelism fixed for a baseline. Allocate separate
GPU sets through the existing worker configuration for simultaneous studies.
The CPU harness adds host load; measure it before co-locating studies.
""",
    )
    position = next(
        i for i, c in enumerate(book["cells"]) if c.get("id") == "phase1-05"
    )
    book["cells"].insert(position, setup)
    position = next(
        i for i, c in enumerate(book["cells"]) if c.get("id") == "phase1-13"
    )
    book["cells"][position:position] = [
        cell(
            "markdown",
            "auto-smoke-heading",
            """## Tool-calling smoke and controlled baseline

Smoke runs four frozen tuning tasks at concurrency one through the managed
server and original assertion checkers. Inspect trajectories and assertion
failures before declaring tool-calling verified. Baseline runs the same frozen
task subset three times at each configured concurrency without Optuna search.
Neither cell enables optimization or sets verification declarations for you.

`*.trajectories.jsonl` contains every measured request/response (warmup excluded).
`*.quality.jsonl` contains task accuracy, partial credit, tool timing, final
states, task/request metrics and attempt IDs. Scoring follows server cleanup.
These artifacts may contain task data and model output; use private run storage.
""",
        ),
        cell(
            "code",
            "auto-smoke",
            """if RUN_REAL_GPU and RUN_AUTO_SMOKE and DATA_SOURCE == "automationbench":
    runner = get_runner()
    with runner.lock():
        benchmark = runner.lab.benchmark_for("A", "vllm", 1, "auto-smoke", num_prompts=4)
        space = runner.lab.SPACES[runner.lab.regime_key(1)]["vllm"]
        midpoint = {name: values[len(values) // 2] for name, values in space.items()}
        config = runner.lab.render_engine_config("vllm", 1, midpoint)
        smoke = benchmark.measure("vllm", config, 1)
    print(smoke.execution["dataset_v4"])
""",
        ),
        cell(
            "code",
            "auto-baseline",
            """if RUN_REAL_GPU and RUN_AUTO_BASELINE and DATA_SOURCE == "automationbench":
    runner = get_runner()
    baseline_results = []
    with runner.lock():
        for concurrency in CONCURRENCIES:
            for repetition in range(3):
                benchmark = runner.lab.benchmark_for(
                    "A", "vllm", concurrency, f"auto-baseline-{repetition}")
                space = runner.lab.SPACES[runner.lab.regime_key(concurrency)]["vllm"]
                midpoint = {name: values[len(values) // 2] for name, values in space.items()}
                config = runner.lab.render_engine_config("vllm", concurrency, midpoint)
                measured = benchmark.measure("vllm", config, concurrency)
                baseline_results.append({"concurrency": concurrency,
                                         "repeat": repetition,
                                         **measured.execution["dataset_v4"]})
    display(baseline_results)
""",
        ),
    ]
    TARGET.write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    build()
