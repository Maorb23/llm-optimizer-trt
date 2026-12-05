"""Preview or apply W&B-style names to individual archived W&B run directories."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .rename_wandb_runs import get_target_model, renamed
else:
    from rename_wandb_runs import get_target_model, renamed


RUN_DIRECTORY = re.compile(r"(?:offline-)?run-\d{8}_\d{6}-([A-Za-z0-9]+)")


def find_runs(root):
    for folder in sorted(root.rglob("*run-*")):
        if folder.is_symlink() or not folder.is_dir() or folder.parent.name != "wandb":
            continue
        original = folder.name.split("__", 1)[0]
        match = RUN_DIRECTORY.fullmatch(original)
        if match:
            yield folder, original, match[1]


def run_metadata(folder, run_id):
    import yaml
    from wandb.proto.wandb_internal_pb2 import Record
    from wandb.sdk.internal.datastore import DataStore

    name = ""
    config = {}
    log = folder / f"run-{run_id}.wandb"
    if log.is_file():
        store = DataStore()
        try:
            store.open_for_scan(str(log))
            while (data := store.scan_data()) is not None:
                record = Record.FromString(data)
                if record.HasField("run") and record.run.run_id == run_id:
                    name = record.run.display_name
                    config = {
                        item.key: json.loads(item.value_json)
                        for item in record.run.config.update
                        if item.key and item.value_json
                    }
                    break
        finally:
            if store._fp is not None:
                store._fp.close()

    path = folder / "files" / "config.yaml"
    if path.is_file():
        values = yaml.safe_load(path.read_text()) or {}
        config.update({
            key: entry["value"]
            for key, entry in values.items()
            if isinstance(entry, dict) and "value" in entry
        })

    return name or config.get("study_name"), config


def replace_symlink(link, target):
    with TemporaryDirectory(dir=link.parent) as staging:
        pending = Path(staging) / link.name
        pending.symlink_to(target)
        pending.replace(link)


def rename_run(source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)

    links = []
    for link in source.parent.iterdir():
        if not link.is_symlink():
            continue
        raw = Path(os.readlink(link))
        absolute = Path(os.path.abspath(link.parent / raw))
        if absolute.is_relative_to(source):
            target = destination / absolute.relative_to(source)
            if not raw.is_absolute():
                target = Path(os.path.relpath(target, link.parent))
            links.append((link, raw, target))

    source.rename(destination)
    updated = []
    try:
        for link, old_target, target in links:
            replace_symlink(link, target)
            updated.append((link, old_target))
    except OSError:
        destination.rename(source)
        for link, old_target in updated:
            replace_symlink(link, old_target)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Downloaded runs or snapshot directory")
    parser.add_argument("--apply", action="store_true", help="Rename runs after previewing")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Directory does not exist: {root}")

    from google.protobuf.message import DecodeError
    from yaml import YAMLError

    planned = []
    destinations = set()
    skipped = 0
    for folder, original, run_id in find_runs(root):
        try:
            name, config = run_metadata(folder, run_id)
            model = get_target_model(config)
            if not isinstance(name, str) or not name.strip() or not model:
                raise ValueError("missing run name or target model")
            new_name = renamed(name.strip(), model, config.get("environment") or {})
            safe_name = re.sub(r'[/\\:*?"<>|\x00-\x1f]', "-", new_name)
            destination = folder.with_name(f"{original}__{safe_name}")
            if destination == folder:
                continue
            if destination.exists() or destination.is_symlink() or destination in destinations:
                raise FileExistsError(destination)
            planned.append((folder, destination))
            destinations.add(destination)
            print(f"{folder} -> {destination.name}")
        except (OSError, ValueError, AttributeError, AssertionError, DecodeError, YAMLError) as error:
            skipped += 1
            print(f"SKIP {folder}: {error}")

    print(f"\nPlanned: {len(planned)}; skipped: {skipped}")
    if not args.apply:
        print("Preview only. Add --apply to rename.")
        return

    failures = 0
    for source, destination in planned:
        try:
            rename_run(source, destination)
            print(f"RENAMED {destination}")
        except OSError as error:
            failures += 1
            print(f"FAILED {source}: {error}")

    print(f"\nRenamed: {len(planned) - failures}; failed: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
