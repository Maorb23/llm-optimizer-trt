"""Small installation-scoped interface probe used by the existing adapters.

Only parallelism declarations are inspected. Unknown expressions are deliberately
not evaluated. CLI advertisement alone does not establish a type or default.
"""

import ast
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .parallelism import Capabilities, NativeParameter, UnsupportedParallelism


def literal(node):
    try:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"Field", "field"}
        ):
            value = next(
                (k.value for k in node.keywords if k.arg == "default"),
                node.args[0] if node.args else None,
            )
            return literal(value)
        return ast.literal_eval(node), True
    except (ValueError, TypeError):
        return None, False


def merge_parameter(found, parameter):
    previous = found.get(parameter.name)
    if previous is None:
        found[parameter.name] = parameter
        return
    if previous.kind != parameter.kind:
        raise UnsupportedParallelism(f"Conflicting types for {parameter.name}")
    # An unresolved reference is not evidence against a literal declaration.
    # Reject actual disagreements immediately so a later declaration cannot
    # accidentally restore an omission-safe default after a conflict.
    if previous.default_known and parameter.default_known and (
        type(previous.default) is not type(parameter.default)
        or previous.default != parameter.default
    ):
        raise UnsupportedParallelism(f"Conflicting defaults for {parameter.name}")
    default_source = previous if previous.default_known else parameter
    if previous.choices and parameter.choices and previous.choices != parameter.choices:
        raise UnsupportedParallelism(f"Conflicting choices for {parameter.name}")
    found[parameter.name] = replace(
        parameter,
        default=default_source.default,
        default_known=default_source.default_known,
        choices=parameter.choices or previous.choices,
    )


def source_parameters(source, names):
    tree = ast.parse(source)
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            kind = ast.unparse(node.annotation)
            kind = {
                "Optional[int]": "int",
                "int | None": "int",
                "Optional[bool]": "bool",
                "bool | None": "bool",
            }.get(kind, kind)
            if name in names and kind in {"int", "bool"}:
                value, known = literal(node.value)
                merge_parameter(found, NativeParameter(name, kind, value, known))
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in {"add_argument", "option"}:
            continue
        options = [
            v.value
            for v in node.args
            if isinstance(v, ast.Constant) and isinstance(v.value, str)
        ]
        kw = {v.arg: v.value for v in node.keywords}
        kind = ast.unparse(kw["type"]) if "type" in kw else None
        action, _ = literal(kw.get("action"))
        is_flag, _ = literal(kw.get("is_flag"))
        if is_flag:
            kind = "bool"
        if action in {"store_true", "store_false"}:
            kind = "bool"
        default, known = literal(kw.get("default"))
        if "default" not in kw and (action in {"store_true", "store_false"} or is_flag):
            default, known = action == "store_false", True
        choices, _ = literal(kw.get("choices"))
        for option in options:
            name = option.removeprefix("--").replace("-", "_")
            if name in names and kind in {"int", "bool"}:
                merge_parameter(
                    found,
                    NativeParameter(name, kind, default, known, tuple(choices or ())),
                )
    return found


def discover(engine, aliases):
    package = "tensorrt_llm" if engine == "trtllm" else engine
    dist = importlib.metadata.distribution(package)
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        raise UnsupportedParallelism(f"Cannot locate {package}")
    location = str(Path(spec.origin).resolve())
    # Environment and installation metadata participate in the cache key.
    return _discover(
        engine,
        dist.version,
        location,
        sys.executable,
        os.environ.get("PATH", ""),
        tuple(
            sorted(
                (k, v)
                for k, v in os.environ.items()
                if k.startswith(("CUDA_", "VLLM_", "SGLANG_", "TLLM_", "PYTHONPATH"))
            )
        ),
        tuple(sorted(set(aliases))),
        tuple(
            (str(f), f.stat().st_mtime_ns, f.stat().st_size)
            for filename in (
                "server_args.py",
                "arg_utils.py",
                "parallel.py",
                "llm_args.py",
                "serve.py",
            )
            for f in sorted(Path(location).parent.rglob(filename))
        ),
    )


@lru_cache(maxsize=16)
def _discover(engine, version, location, python, path, visibility, names, stamp):
    if engine == "vllm":
        command = (python, "-m", "vllm.entrypoints.cli.main", "serve")
        help_args = ("--help=all",)
    elif engine == "sglang":
        command = (python, "-m", "sglang.launch_server")
        help_args = ("--help",)
    else:
        cli = shutil.which("trtllm-serve")
        if not cli:
            raise UnsupportedParallelism("trtllm-serve is absent from PATH")
        # A different CLI interpreter can load a different engine installation.
        first = Path(cli).read_text().splitlines()[0]
        if (
            first != "#!" + python
            and Path(first.removeprefix("#!")).resolve() != Path(python).resolve()
        ):
            raise UnsupportedParallelism("TRT CLI must use the notebook interpreter")
        command, help_args = (cli, "serve"), ("--help",)
    result = subprocess.run(
        (*command, *help_args), capture_output=True, text=True, timeout=120, check=True
    )
    help_text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", result.stdout + result.stderr)
    advertised = {
        n.replace("-", "_") for n in re.findall(r"--([a-z][a-z0-9_-]*)", help_text)
    }
    root = Path(location).parent
    parameters, evidence = {}, []
    # Inspect only argument/configuration definitions, without importing them.
    for filename in (
        "server_args.py",
        "arg_utils.py",
        "parallel.py",
        "llm_args.py",
        "serve.py",
    ):
        for source in sorted(root.rglob(filename)):
            parsed = source_parameters(source.read_text(), set(names))
            if parsed:
                for parameter in parsed.values():
                    merge_parameter(parameters, parameter)
                evidence.append(str(source))
    parameters = {
        k: replace(v, cli_available=k in advertised) for k, v in parameters.items()
    }
    return Capabilities(
        engine, version, location, command, parameters, help_text, tuple(evidence)
    )
