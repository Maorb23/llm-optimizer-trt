#!/usr/bin/env python3
"""Watch W&B GPQA trials and rescore saved answers with the current scorer.

Run from the repository, preferably on the GPU VM:
    python tools/watch_gpqa_rescored_vm.py --run-name ENTITY/PROJECT/RUN_ID --once

Reads local artifacts and W&B history. Does not modify either.
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import wandb


# Support saving this script in either the repository root or tools/.
ROOT = next(
    (
        p for p in [Path(__file__).resolve().parent,
                    *Path(__file__).resolve().parents,
                    Path.cwd(), *Path.cwd().parents]
        if (p / "src" / "llm_optimizer").is_dir()
    ),
    None,
)
if ROOT is None:
    raise SystemExit("Save this script inside the llm-optimizer-trt repository.")

sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.experiment.v4.datasets import FrozenManifest

# Bundle the corrected parser so an older VM checkout cannot silently use v4.1.
SCORER_VERSION = "scorers-v4.2 GPQA parser (bundled)"


def gpqa_score(text, reference):
    text = text.replace("**", "").replace("__", "").rstrip()
    answer = r"(?:\([ABCD]\)|<[ABCD]>|[ABCD])"
    matches = list(
        re.finditer(
            rf"(?im)^[ \t]*(?:\#{{1,6}}[ \t]+)?Final answer"
            rf"[ \t]*(?::[ \t]*(?:\n(?:[ \t]*\n)*[ \t]*)?|\n(?:[ \t]*\n)*[ \t]*)"
            rf"({answer})[. \t]*$", text
        )
    )
    if matches and matches[-1].end() != len(text):
        return {"accuracy": 0.0, "predicted": None}
    matches = [m.group(1).strip("()<>").upper() for m in matches]
    if not matches and re.fullmatch(rf"\s*{answer}[.\s]*", text):
        matches = re.findall("[ABCD]", text)
    predicted = matches[0] if len(set(matches)) == 1 else None
    return {"accuracy": float(predicted == reference["answer"]), "predicted": predicted}


PROJECT = "maorblumberg-tel-aviv-university/inference-optimization"
TERMINAL = {"finished", "failed", "crashed", "killed"}
SKIP_DIRS = {
    ".git", ".cache", ".venv", "venv", "node_modules",
    "__pycache__", ".local", ".npm", ".conda",
}


def resolve_run_path(api, name):
    if "/" in name:
        return name

    if re.fullmatch(r"[a-z0-9]{8}", name):
        return f"{PROJECT}/{name}"

    matches = list(api.runs(PROJECT, filters={"display_name": name}))
    if len(matches) == 1:
        return f"{PROJECT}/{matches[0].id}"

    if not matches:
        raise SystemExit(f"No W&B run found named {name!r}.")

    ids = ", ".join(run.id for run in matches)
    raise SystemExit(f"Multiple runs named {name!r}; use a run ID: {ids}")


def study_name(run):
    name = run.config.get("study_name")
    if not isinstance(name, str) or not name:
        raise SystemExit("This W&B run has no study_name in its configuration.")
    return name


def study_log(path, study):
    return (
        path.name.startswith(f"{study}-")
        and path.name.endswith("-measured.jsonl")
    )


def walk_files(roots):
    """Search without following symlinks or scanning the same directory twice."""
    visited = set()

    for root in roots:
        root = root.expanduser()
        try:
            exists = root.is_dir()
        except OSError:
            continue
        if not exists:
            continue

        for directory, dirs, files in os.walk(root, followlinks=False):
            try:
                resolved = Path(directory).resolve()
            except OSError:
                dirs[:] = []
                continue
            if resolved in visited:
                dirs[:] = []
                continue
            visited.add(resolved)
            dirs[:] = [name for name in dirs if name not in SKIP_DIRS]

            for name in files:
                yield Path(directory) / name


def find_logs_dir(run):
    study = study_name(run)
    print(f"Searching local logs for study: {study} (W&B run {run.id})", flush=True)

    roots = [ROOT, Path.cwd(), Path("/workspace"), Path.home()]
    matches = {
        path.resolve().parent
        for path in walk_files(roots)
        if study_log(path, study)
    }

    if not matches:
        raise SystemExit(
            f"No local measured logs found for {study!r}.\n"
            "Run this on the GPU VM, or pass --logs-dir PATH."
        )

    verified = set()
    # Each wandb.init(dir=RUN_DIR) leaves a run folder in this campaign.
    # This survives study restarts that overwrite the SQLite `wandb` attribute.
    for directory in matches:
        try:
            entries = list((directory / "wandb").iterdir())
        except OSError:
            continue
        if any(
            re.fullmatch(
                rf"(?:offline-)?run-\d{{8}}_\d{{6}}-{re.escape(run.id)}",
                entry.name,
            )
            for entry in entries
        ):
            verified.add(directory)

    if len(verified) == 1:
        directory = next(iter(verified))
        print(f"Found campaign by local W&B run folder: {directory}", flush=True)
        return directory

    for directory in matches:
        for database in walk_files([directory]):
            # Filter names before touching the filesystem: unrelated W&B
            # logs can be unreadable on shared VMs.
            if database.suffix not in {
                ".db", ".sqlite", ".sqlite3"
            }:
                continue
            try:
                if not database.is_file():
                    continue
                # Read-only access also prevents accidentally creating a DB.
                uri = database.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection:
                    rows = connection.execute(
                        """
                        SELECT a.value_json
                        FROM study_user_attributes AS a
                        JOIN studies AS s ON s.study_id = a.study_id
                        WHERE s.study_name = ? AND a.key = ?
                        """,
                        (study, "wandb"),
                    ).fetchall()
                for (value_json,) in rows:
                    value = json.loads(value_json)
                    if isinstance(value, dict) and value.get("id") == run.id:
                        verified.add(directory)
            except (sqlite3.Error, OSError, ValueError):
                continue

    if len(verified) == 1:
        directory = verified.pop()
        print(f"Found campaign by W&B run ID: {directory}", flush=True)
        return directory

    if not verified and len(matches) == 1:
        directory = next(iter(matches))
        print(f"Found unique study directory: {directory}", flush=True)
        return directory

    paths = "\n".join(f"  {path}" for path in sorted(verified or matches))
    reason = (
        "Multiple campaigns reference this W&B run."
        if verified else
        "Could not resolve the W&B run ID from local W&B folders or Optuna databases."
    )
    raise SystemExit(
        f"{reason}\nSelect a directory with --logs-dir:\n{paths}"
    )


def read_trials(run):
    trials = {}

    for row in run.scan_history(page_size=1000):
        number = row.get("trial/number")
        if number is not None:
            trials.setdefault(int(number), {}).update(
                {key: value for key, value in row.items()
                 if value is not None}
            )

    return trials


def read_jsonl(path):
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # A live writer may still be writing the last line.
                if line.endswith("\n"):
                    raise ValueError(f"Invalid JSON at {path}:{number}")


def config_key(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def attach_local_trial_links(trials, directory, study):
    """Recover trial-to-attempt links omitted from W&B's structured history."""
    attributes = {}
    for database in walk_files([directory]):
        if database.suffix not in {".db", ".sqlite", ".sqlite3"}:
            continue
        try:
            uri = database.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection:
                rows = connection.execute(
                    """
                    SELECT t.number, a.key, a.value_json
                    FROM trials AS t
                    JOIN studies AS s ON s.study_id = t.study_id
                    JOIN trial_user_attributes AS a ON a.trial_id = t.trial_id
                    WHERE s.study_name = ?
                      AND a.key IN ('config', 'measurement', 'execution')
                    """,
                    (study,),
                ).fetchall()
        except (sqlite3.Error, OSError):
            continue
        for number, key, raw in rows:
            try:
                value = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(value, dict):
                continue
            target = attributes.setdefault(number, {})
            if key in target and target[key] != value:
                raise SystemExit(
                    f"Conflicting local databases for trial {number}; "
                    "select the exact campaign with --logs-dir."
                )
            target[key] = value

    for number, row in trials.items():
        attrs = attributes.get(number, {})
        if not isinstance(row.get("trial/config"), dict) and "config" in attrs:
            row["trial/config"] = attrs["config"]
        measurement = attrs.get("measurement", {})
        execution = attrs.get("execution") or measurement.get("execution") or {}
        if isinstance(execution, dict) and execution.get("attempt_id"):
            row.setdefault("benchmark/execution/attempt_id", execution["attempt_id"])


def local_records(directory, study):
    """Read only this study's measured logs, avoiding other studies/repeats."""
    measured_paths = sorted(
        path for path in directory.rglob("*-measured.jsonl")
        if study_log(path, study)
    )

    if not measured_paths:
        raise SystemExit(
            f"No measured logs for {study!r} under {directory}."
        )

    quality = {}
    for path in measured_paths:
        quality_path = path.with_suffix(".quality.jsonl")
        if quality_path.exists():
            for record in read_jsonl(quality_path):
                attempt = record.get("attempt")
                if attempt:
                    quality[attempt] = record

    manifest_dirs = {
        path.parent.name: path.parent
        for path in directory.rglob("manifest.json")
        if path.with_name("references.json").exists()
    }

    manifests = {}
    records = {}

    for path in measured_paths:
        for record in read_jsonl(path):
            metadata = record.get("metadata") or {}
            execution = metadata.get("execution") or {}
            attempt = execution.get("attempt_id")
            if not attempt:
                continue

            q = quality.get(attempt, {})
            signature = (
                metadata.get("evaluation_manifest")
                or (q.get("evaluation") or {}).get("manifest")
            )

            manifest = None
            if signature in manifest_dirs:
                if signature not in manifests:
                    # Verify frozen content and reference hashes.
                    manifests[signature] = FrozenManifest.load(
                        manifest_dirs[signature]
                    )
                manifest = manifests[signature]

            records[attempt] = {
                "record": record,
                "manifest": manifest,
                "config": execution.get("sampled_config", q.get("config")),
            }

    return records


def match_record(row, records):
    execution = row.get("benchmark/execution")
    attempt = (
        execution.get("attempt_id")
        if isinstance(execution, dict)
        else None
    )
    attempt = attempt or row.get("benchmark/execution/attempt_id")

    if attempt:
        item = records.get(attempt)
        return item, "" if item else "missing artifact"

    # Some older histories omit execution metadata. Match only a unique,
    # exact configuration within this study, never by file/trial order.
    config = row.get("trial/config")
    if not isinstance(config, dict):
        return None, "no attempt/config link"

    matches = [
        item for item in records.values()
        if item["config"] is not None
        and config_key(item["config"]) == config_key(config)
    ]
    if len(matches) == 1:
        return matches[0], ""

    return None, "ambiguous config" if matches else "missing artifact"


def rescore(item):
    manifest = item["manifest"]
    if manifest is None:
        return None, None, "missing frozen manifest"

    doc = manifest.document
    if doc["task"] != "gpqa_diamond":
        return None, None, "not a GPQA workload"

    values = item["record"]["results"]
    texts = values.get("generated_texts")
    errors = values.get("errors")
    examples = doc["examples"]

    if not isinstance(texts, list):
        return None, None, "responses not saved"
    if len(texts) != len(examples):
        return None, None, "response count mismatch"
    if not isinstance(errors, list) or len(errors) != len(texts):
        return None, None, "missing error accounting"
    if not examples:
        return None, None, "empty workload"

    references = manifest.references
    correct = parsed = 0

    for text, error, example in zip(texts, errors, examples):
        if error:
            continue  # Failed requests count as incorrect.
        if not isinstance(text, str):
            return None, None, "invalid response text"

        result = gpqa_score(text, references[example["example_id"]])
        correct += result["accuracy"]
        parsed += result["predicted"] is not None

    count = len(examples)
    return correct / count, parsed, f"{correct:.0f}/{count}"


def fmt(value, scale=1):
    return "—" if value is None else f"{value * scale:.2f}"


def display(run, trials, records, directory):
    if sys.stdout.isatty():
        print("\033[2J\033[H", end="")

    print(
        f"{run.name} [{run.state}] | "
        f"{datetime.now(timezone.utc):%H:%M:%S UTC}"
    )
    print(run.url)
    print("Study:", study_name(run))
    print("Logs:", directory)
    print("Scorer:", SCORER_VERSION)
    print()
    print(
        f"{'Trial':>5} {'State':<9} {'Logged %':>8} {'Fixed %':>8} "
        f"{'Parsed':>7} {'Tok/s':>9} {'TTFT ms':>9} "
        f"{'E2E ms':>10}  Result"
    )

    for number, row in sorted(trials.items()):
        item, note = match_record(row, records)
        accuracy = parsed = None

        if item is not None:
            accuracy, parsed, note = rescore(item)

        parsed_text = str(parsed) if parsed is not None else "—"
        print(
            f"{number:>5} {row.get('trial/state', '—'):<9} "
            f"{fmt(row.get('benchmark/quality/accuracy'), 100):>8} "
            f"{fmt(accuracy, 100):>8} "
            f"{parsed_text:>7} "
            f"{fmt(row.get('benchmark/output_throughput')):>9} "
            f"{fmt(row.get('benchmark/p95_ttft_ms')):>9} "
            f"{fmt(row.get('benchmark/p95_e2e_latency_ms')):>10}  "
            f"{note}"
        )

    print(f"\n{len(trials)} trials reported.")
    print(
        "Fixed % uses the current local GPQA scorer. "
        "Failed requests remain in the denominator."
    )
    print(
        "Parsed counts recognized answers. "
        "Unavailable or ambiguous matches appear as —.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-name", required=True,
        help="W&B run ID, entity/project/run_id, or display name",
    )
    parser.add_argument(
        "--logs-dir", type=Path,
        help="Optional campaign directory; otherwise discovered automatically",
    )
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument(
        "--once", action="store_true",
        help="Print one snapshot and exit",
    )
    args = parser.parse_args()

    if not args.interval > 0:
        parser.error("--interval must be positive")

    if args.logs_dir is not None:
        args.logs_dir = args.logs_dir.expanduser().resolve()
        if not args.logs_dir.is_dir():
            parser.error("--logs-dir must be an existing directory")

    api = wandb.Api(timeout=30)
    path = resolve_run_path(api, args.run_name)

    try:
        while True:
            api.flush()
            run = api.run(path)

            if args.logs_dir is None:
                args.logs_dir = find_logs_dir(run)

            records = local_records(args.logs_dir, study_name(run))
            trials = read_trials(run)
            attach_local_trial_links(trials, args.logs_dir, study_name(run))
            display(run, trials, records, args.logs_dir)

            if args.once or run.state.lower() in TERMINAL:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped watching.")


if __name__ == "__main__":
    main()

