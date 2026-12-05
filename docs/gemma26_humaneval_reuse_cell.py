# Paste into one vLLM dataset v4 notebook cell after Gemma DSpark setup
# and HumanEval dataset preparation. The cell imports history without
# starting a benchmark. Launch the studies with humaneval_runner afterward.
import json
import math
import re
from contextlib import contextmanager

import optuna
import wandb

from llm_optimizer.experiment.v4.datasets import digest

PROJECT = "maorblumberg-tel-aviv-university/inference-optimization"
SOURCE_IDS = {
    (8, 11): "fhza0f5c",
    (8, 29): "67x899t4",
    (8, 47): "2hbnf2e2",
    (16, 11): "626e5ufz",
    (16, 29): "ztwglwuv",
    (16, 47): "6cfnyypf",
}
HUMANEVAL_CONCURRENCIES = [8, 16]
HUMANEVAL_SEEDS = [11, 29, 47]
HUMANEVAL_SAMPLERS = ["tpe", "tpe_multivariate"]
TARGET_MODEL = "google/gemma-4-26B-A4B-it"
TARGET_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DRAFT_MODEL = "sambanovasystems/gemma4-26b-a4b-dspark-b16"
DRAFT_REVISION = "d8ff4ddd4dc90123d39c3d1dce4c4e4156345a99"
METRIC = "p95_e2e_latency_ms"
BATCH_PARAM = "max_num_batched_tokens"
STARTUP_COUNT = 10
COMPLETE = optuna.trial.TrialState.COMPLETE

# Manifest metadata from the archived Gemma 26B HumanEval startup runs.
ARCHIVED_HUMANEVAL_MANIFEST_FIELDS = {'dataset_config': None,
 'dataset_id': 'openai/openai_humaneval',
 'evaluation': {'code_mode': 'auto',
                'image': 'sha256:96240fd9dac8595b327126dc344a4b1a9562129d26f3f17720647714b769470c',
                'jsonschema_version': '4.26.0',
                'schema_draft': '2020-12',
                'timeout_s': 30,
                'version': 'scorers-v4.1'},
 'generation': {'eos': 'stop',
                'output_tokens': 15000,
                'reasoning_tokens': None,
                'seed': 2026,
                'stop': [],
                'temperature': 0.0,
                'thinking': 'off',
                'top_p': 1.0},
 'model': 'google/gemma-4-26B-A4B-it',
 'model_revision': '4d7ae4984b7db7de8f8457170b3f1a419ee76d52',
 'revision': '7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544',
 'role': 'train',
 'source_format': 'humaneval',
 'split': 'test',
 'task': 'humaneval',
 'tokenizer_id': 'google/gemma-4-26B-A4B-it',
 'tokenizer_revision': '4d7ae4984b7db7de8f8457170b3f1a419ee76d52',
 'tokenizer_settings': {'add_generation_prompt': True,
                        'chat_template_sha256': '1ae50c25a46588b30b82c4d519360cb8e8184b621b32213710ee40e600bea5b5',
                        'thinking': 'off',
                        'transformers_version': '5.20.2'},
 'version': 'datasets-v4.1'}
ARCHIVED_HUMANEVAL_FIELDS_BY_CONCURRENCY = {8: {'examples_sha256': '1a2dff348759b422356efd26fbe8d5738ccb93679d214646d9728969529dc19c',
     'references_sha256': 'ef353c85a0a2dfa1d40f8d7d86f26416f72509361c904edf7b0eebf490a11ba4',
     'sampling': {'buckets': [], 'count': 24, 'mode': 'natural', 'seed': 2026}},
 16: {'examples_sha256': 'acbd9ca8fc5fa06cb03a9188ab729eaebfa58ccf41a8e37ace075eb8cc1963ff',
      'references_sha256': '11be344f052cea440b8a71c7652f3aa4a5ab1d4724dfa3589605d6ce2c3e96cf',
      'sampling': {'buckets': [], 'count': 48, 'mode': 'natural', 'seed': 2026}}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(value):
    if isinstance(value, dict):
        return {key: normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalized(item) for item in value]
    if isinstance(value, str):
        snapshot = re.fullmatch(
            r".*/(models--[^/]+/snapshots/[a-fA-F0-9]{40})", value
        )
        if snapshot:
            return snapshot.group(1)
    if type(value) is float and value.is_integer():
        return int(value)
    return value


def same(left, right):
    return json.dumps(normalized(left), sort_keys=True) == json.dumps(
        normalized(right), sort_keys=True
    )


def history_fields(row, prefix):
    nested = row.get(prefix)
    if isinstance(nested, str):
        nested = json.loads(nested)
    result = dict(nested) if isinstance(nested, dict) else {}
    for key, value in row.items():
        if value is None:
            continue
        if key.startswith(prefix + "/"):
            result[key[len(prefix) + 1:]] = value
        elif key.startswith(prefix + "."):
            *parents, leaf = key[len(prefix) + 1:].split(".")
            target = result
            for part in parents:
                target = target.setdefault(part, {})
            target[leaf] = value
    return result


@contextmanager
def startup_campaign_group():
    global WANDB_GROUP
    previous = WANDB_GROUP
    WANDB_GROUP = f"{CAMPAIGN}-shared-startup-e2e-wandb"
    try:
        yield
    finally:
        WANDB_GROUP = previous


def destination_contract(lab, concurrency, choices):
    benchmark = lab.benchmark_for(
        "B", "vllm", concurrency, f"humaneval-startup-check-c{concurrency}"
    )
    return {
        "framework": "vllm",
        "phase": "B",
        "target_model": TARGET_MODEL,
        "concurrency": concurrency,
        "target": "e2e",
        "metrics": [METRIC],
        "directions": ["MINIMIZE"],
        "constrained": False,
        "space_kind": "expanded",
        "workload": lab.artifact_value(lab.workload_for(concurrency, "B")),
        "sampling_menu": lab.sampling_menu("vllm", concurrency, "expanded", choices),
        "environment": benchmark.environment,
    }


def humaneval_manifest_differences(document, concurrency):
    expected = {
        **ARCHIVED_HUMANEVAL_MANIFEST_FIELDS,
        **ARCHIVED_HUMANEVAL_FIELDS_BY_CONCURRENCY[concurrency],
    }
    actual = dict(document)
    actual["examples_sha256"] = digest(actual.pop("examples"))
    differences = []

    def compare(expected, actual, path):
        if isinstance(expected, dict) and isinstance(actual, dict):
            for key in sorted(expected.keys() | actual.keys()):
                field = f"{path}.{key}" if path else key
                if key not in expected:
                    differences.append(f"{field}: unexpected value {actual[key]!r}")
                elif key not in actual:
                    differences.append(f"{field}: missing, archived={expected[key]!r}")
                else:
                    compare(expected[key], actual[key], field)
        elif expected != actual:
            differences.append(f"{path}: archived={expected!r}, current={actual!r}")

    compare(expected, actual, "")
    return differences


def check_source(run, current, concurrency, seed, manifest):
    source = dict(run.config)
    label = f"{run.id} (C{concurrency}, seed {seed})"
    require(
        source.get("study_name") == f"B-vllm-c{concurrency}-e2e-tpe-median-s{seed}",
        f"{label}: unexpected source study",
    )
    settings = source.get("sampler_settings", {})
    require(
        settings.get("seed") == seed and settings.get("n_startup_trials") == STARTUP_COUNT,
        f"{label}: unexpected source seed or startup count",
    )
    for key in current.keys() - {"environment", "sampling_menu"}:
        require(same(source.get(key), current[key]), f"{label}: {key} differs")

    old_menu = dict(source["sampling_menu"])
    new_menu = dict(current["sampling_menu"])
    old_batch = old_menu.pop(BATCH_PARAM)
    new_batch = new_menu.pop(BATCH_PARAM)
    require(
        old_batch == list(range(1024, 32769, 256))
        and new_batch == list(range(2560, 32769, 256)),
        f"{label}: expected the original and corrected batch-token grids",
    )
    require(same(old_menu, new_menu), f"{label}: another search parameter differs")

    historical = source["environment"]
    destination = current["environment"]

    old_signature = historical.get("evaluation_manifest")
    new_signature = destination.get("evaluation_manifest")
    if not old_signature or old_signature != new_signature:
        changes = humaneval_manifest_differences(manifest.document, concurrency)
        detail = "\n".join(changes) or "No differences from the local archived manifest."
        raise ValueError(
            f"{label}: environment.evaluation_manifest differs "
            f"(source={old_signature}, current={new_signature}).\n{detail}"
        )
    for key in (
        "evaluation_manifest", "requests_sha256", "gpu_type", "gpu_count",
        "framework_version", "cuda_version", "driver_version", "model_revision",
        "draft_model_id", "draft_revision", "fixed_server", "vllm_v3",
    ):
        require(
            key in historical and key in destination
            and same(historical[key], destination[key]),
            f"{label}: environment.{key} differs",
        )
    return label


def rebuild_startup(run, lab, current, choices, concurrency, seed, manifest):
    label = check_source(run, current, concurrency, seed, manifest)
    history = {}
    for row in run.scan_history(page_size=1000):
        number = row.get("trial/number")
        if number is not None and 0 <= int(number) < STARTUP_COUNT:
            history.setdefault(int(number), {}).update(
                {key: value for key, value in row.items() if value is not None}
            )

    trials = []
    for number in range(STARTUP_COUNT):
        row = history.get(number, {})
        require(
            row.get("trial/state") == "COMPLETE",
            f"{label}: W&B is missing completed startup trial {number}",
        )
        params = history_fields(row, "parameters")
        for name, raw in params.items():
            if isinstance(raw, dict) and set(raw) == {"_type_float64", "_type_utf8"}:
                values = [value for value in raw.values() if value is not None]
                require(len(values) == 1, f"{label}: invalid typed parameter {name}")
                params[name] = values[0]
        require(
            params.get(BATCH_PARAM) in current["sampling_menu"][BATCH_PARAM],
            f"{label}: trial {number} is outside the corrected batch-token grid",
        )
        value = history_fields(row, "objective").get(METRIC)
        require(
            type(value) in (float, int) and math.isfinite(value) and value > 0,
            f"{label}: trial {number} has no valid E2E objective",
        )

        replay = optuna.trial.FixedTrial(params, number=number)
        rendered = lab.suggest_config(replay, "vllm", concurrency, "expanded", choices)
        for name, distribution in replay.distributions.items():
            if isinstance(distribution, optuna.distributions.CategoricalDistribution):
                matches = [
                    choice for choice in distribution.choices
                    if type(choice) in (int, float)
                    and type(params[name]) in (int, float)
                    and choice == params[name]
                ]
                if len(matches) == 1:
                    params[name] = matches[0]
        replay = optuna.trial.FixedTrial(params, number=number)
        rendered = lab.suggest_config(replay, "vllm", concurrency, "expanded", choices)
        require(same(replay.params, params), f"{label}: trial {number} parameters differ")

        config_id = lab.config_fingerprint("vllm", concurrency, rendered, "B")
        logged_config = history_fields(row, "trial/config")
        matches = (
            same(logged_config, rendered) if logged_config
            else row.get("trial/config_id") == config_id
        )
        require(matches, f"{label}: trial {number} rendered server config differs")

        attrs = {
            "config": rendered,
            "config_id": config_id,
            "phase": "B",
            "concurrency": concurrency,
            "slo_feasible": row.get("trial/slo_feasible"),
            "gpu_seconds": 0.0,
            "orchestrator_wall_seconds": 0.0,
            "benchmark_executed": False,
            "startup_reuse": {
                "run": f"{PROJECT}/{run.id}",
                "source_trial": number,
                "historical_gpu_seconds": row.get("trial/gpu_seconds"),
            },
        }
        pass_at_1 = row.get("benchmark/quality/pass@1")
        if type(pass_at_1) in (int, float) and 0 <= pass_at_1 <= 1:
            attrs["measurement"] = {"quality/pass@1": pass_at_1}
        trials.append(optuna.trial.create_trial(
            state=COMPLETE,
            value=float(value),
            params=replay.params,
            distributions=replay.distributions,
            user_attrs=attrs,
        ))

    print(f"{label}: verified {len(trials)} completed startup trials", flush=True)
    return trials


def import_startup(study, expected):
    existing = study.get_trials(deepcopy=False)
    provenance = [trial.user_attrs["startup_reuse"] for trial in expected]
    marker = study.user_attrs.get("startup_reuse")
    require(
        marker == provenance or (marker is None and not existing),
        f"{study.study_name}: existing startup provenance differs",
    )
    for actual, trial in zip(existing, expected):
        require(
            actual.state == COMPLETE
            and actual.params == trial.params
            and actual.distributions == trial.distributions
            and actual.values == trial.values
            and actual.user_attrs.get("startup_reuse") == trial.user_attrs["startup_reuse"],
            f"{study.study_name}: existing startup trial {actual.number} differs",
        )
    if marker is None:
        study.set_user_attr("startup_reuse", provenance)
    study.add_trials(expected[len(existing):])


require(
    DATA_SOURCE == "hf" and SOURCE_FORMAT == "humaneval"
    and DATASET_ID == "openai/openai_humaneval",
    "Run the HumanEval controls and dataset preparation first.",
)
require(
    GENERATION.output_tokens == 15000,
    "Set HumanEval GENERATION.output_tokens=15000 and rerun dataset preparation "
    "to match the source runs.",
)
require(
    RUN_REAL_GPU and FRAMEWORKS == ["vllm"] and not CONSTRAINED
    and set(HUMANEVAL_CONCURRENCIES) <= set(CONCURRENCIES),
    "Expected unconstrained vLLM GPU controls with C8 and C16.",
)
profile = MODEL_PROFILES["vllm"]
spec = profile["fixed_server"]["speculative_config"]
require(
    PHASE_B_MODEL == TARGET_MODEL
    and profile.get("model_revision") == TARGET_REVISION
    and profile.get("draft_model_id") == DRAFT_MODEL
    and profile.get("draft_revision") == DRAFT_REVISION
    and spec.get("method") == "dspark"
    and spec.get("num_speculative_tokens") == 7
    and spec.get("dspark_draft_topk") == 64,
    "Run the pinned Gemma 26B + SambaNova DSpark setup first.",
)
precision = PRECISION_CHOICES.get("vllm", {})
require(
    precision.get("weight_precision") == ["fp8"]
    and precision.get("kv_cache_precision") == ["fp8"],
    "Set both vLLM precision domains to ['fp8'] to match the source runs.",
)

with startup_campaign_group():
    humaneval_runner = make_runner()
lab = humaneval_runner.lab
require(
    lab.SAMPLER_SETTINGS["startup_multi"] == STARTUP_COUNT,
    "The destination samplers must use ten startup trials.",
)
choices = lab.expanded_choices(
    "vllm", lab.REAL_PREFLIGHT["B", "vllm"].get("expanded_choices")
)
require(
    all(lab.trial_budget("B", c) > STARTUP_COUNT for c in HUMANEVAL_CONCURRENCIES),
    "The trial budget must exceed the ten imported observations.",
)

api = wandb.Api(timeout=120)
with humaneval_runner.lock():
    current = {
        c: destination_contract(lab, c, choices) for c in HUMANEVAL_CONCURRENCIES
    }
    startup = {
        (c, seed): rebuild_startup(
            api.run(f"{PROJECT}/{run_id}"), lab, current[c], choices, c, seed,
            humaneval_runner.dataset_workloads.training["B", c],
        )
        for (c, seed), run_id in SOURCE_IDS.items()
    }
    for (c, seed), trials in startup.items():
        for sampler in HUMANEVAL_SAMPLERS:
            study = optuna.create_study(
                study_name=f"B-vllm-c{c}-e2e-{sampler}-nop-s{seed}",
                storage=lab.STORAGE,
                direction="minimize",
                load_if_exists=True,
            )
            import_startup(study, trials)

lab.ACTIVE_SEEDS = HUMANEVAL_SEEDS.copy()
LAST_RUN_DIR = humaneval_runner.run_dir
print(f"Prepared {len(startup)} startup sets for {LAST_RUN_DIR}", flush=True)
