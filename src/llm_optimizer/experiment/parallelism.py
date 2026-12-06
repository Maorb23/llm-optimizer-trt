"""Engine-independent, fixed parallelism and discovery records."""

from dataclasses import asdict, dataclass, field
from typing import Any


class UnsupportedParallelism(ValueError):
    """The installed interface cannot establish the requested semantics."""


@dataclass(frozen=True)
class ParallelismConfig:
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    cp: int = 1

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise UnsupportedParallelism("Parallelism sizes must be positive integers")


@dataclass(frozen=True)
class NativeParameter:
    name: str
    kind: str
    default: Any = None
    default_known: bool = False
    choices: tuple = ()
    cli_available: bool = True


@dataclass(frozen=True)
class Capabilities:
    engine: str
    version: str
    location: str
    executable: tuple
    parameters: dict[str, NativeParameter]
    help_text: str = ""
    evidence: tuple = ()


@dataclass(frozen=True)
class ParallelismResolution:
    requested: ParallelismConfig
    native: dict
    gpu_count: int
    capabilities: Capabilities
    adapter_revision: str
    telemetry: dict = field(default_factory=dict)

    def identity(self):
        result = asdict(self)
        # CLI output is evidence, not a stable identity (terminal width varies).
        result["capabilities"].pop("help_text")
        return result


def resolve_native(
    config, capabilities, aliases, *, allocation, revision, telemetry=None
):
    """Resolve only typed, advertised fields; missing evidence fails closed."""
    native = {}
    for dimension, size in asdict(config).items():
        candidates = aliases[dimension]
        parameter = next(
            (
                capabilities.parameters[n]
                for n in candidates
                if n in capabilities.parameters
            ),
            None,
        )
        if parameter is None:
            raise UnsupportedParallelism(
                f"{capabilities.engine}: cannot establish {dimension} "
                "interface/default; "
                f"inspect installed adapter fields {candidates}"
            )
        expected_type = {"int": int, "bool": bool}.get(parameter.kind)
        if (
            parameter.default_known
            and parameter.default is not None
            and type(parameter.default) is not expected_type
        ):
            raise UnsupportedParallelism(
                f"Invalid discovered default for {parameter.name}"
            )
        if parameter.kind == "bool":
            # Boolean EP redistributes the existing TP/DP ranks, never adds GPUs.
            if not (
                dimension == "ep"
                and size in (1, config.tp * config.dp)
                or dimension == "dp"
                and size == 1
            ):
                raise UnsupportedParallelism("Boolean EP must be 1 or TP × DP")
            value = size != 1
        elif parameter.kind == "int":
            value = size
        else:
            raise UnsupportedParallelism(f"Unsupported type for {parameter.name}")
        if parameter.choices and value not in parameter.choices:
            raise UnsupportedParallelism(f"{parameter.name} rejects {value}")
        if size == 1 and parameter.default_known and parameter.default == value:
            continue
        if not parameter.cli_available:
            raise UnsupportedParallelism(
                f"{parameter.name} has no advertised CLI option"
            )
        if value is False:
            raise UnsupportedParallelism(
                f"Cannot serialize explicit false for {parameter.name}"
            )
        native[parameter.name] = value
    return ParallelismResolution(
        config, native, allocation(config), capabilities, revision, telemetry or {}
    )


def reject_parallelism_overrides(config, aliases, reserved=()):
    controlled = {name for values in aliases.values() for name in values}
    controlled |= {
        "tensor_parallel",
        "parallelism",
        "gpus_per_node",
        "host",
        "port",
        *reserved,
    }
    for key, value in config.items():
        if key in controlled:
            raise UnsupportedParallelism(
                f"Parallelism is fixed outside search/model profiles: {key}"
            )
        if isinstance(value, dict):
            reject_parallelism_overrides(value, aliases, reserved)


def validate_transformer_partition(model_path, parallelism):
    """Conservative model preflight; startup smoke confirms the native partition."""
    import json
    from pathlib import Path

    model = json.loads((Path(model_path) / "config.json").read_text())
    text = model.get("text_config", model)
    heads = text.get("num_attention_heads")
    if parallelism.tp > 1 and (type(heads) is not int or heads % parallelism.tp):
        raise UnsupportedParallelism(
            "Cannot partition model attention heads across requested TP ranks"
        )
    if parallelism.pp > 1:
        layers = text.get("num_hidden_layers")
        if type(layers) is not int or layers < parallelism.pp:
            raise UnsupportedParallelism("Cannot establish model pipeline partition")
    experts = text.get("num_local_experts", text.get("num_experts"))
    if parallelism.ep > 1 and (type(experts) is not int or experts % parallelism.ep):
        raise UnsupportedParallelism(
            "Expert parallelism requires divisible model expert count"
        )


def adapter_revision(adapter_file):
    """Fingerprint the opt-in execution contract without changing legacy hashes."""
    import hashlib
    from pathlib import Path

    path = Path(adapter_file)
    engine = path.stem.split("_policy")[0]
    files = (
        path,
        path.with_name(f"runtime_{engine}_v3.py"),
        Path(__file__),
        path.with_name("parallelism_discovery.py"),
        path.with_name("multi_gpu.py"),
        path.with_name("multi_gpu_checks.py"),
    )
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:16]
    return f"{engine}-multi-gpu-1:{digest}"
