"""Preview or apply model suffixes to W&B run names."""

import argparse
import re
from datetime import datetime, timezone

PREFIXES = ("fp8", "bf16", "trtl40rc3","gemma4-26b")
INCLUDED_MODEL = "openai/gpt-oss-20b"
OPT_SUFFIX = "@opt"


def model_suffix(model):
    base_model = model.split("@", 1)[0].strip().rsplit("/", 1)[-1]
    suffix = re.sub(r"[^A-Za-z0-9._-]+", "-", base_model).strip("-")
    if not suffix:
        raise ValueError(f"Invalid target_model: {model!r}")
    return suffix


def get_target_model(config):
    for key in ("target_model", "TARGET_MODEL", "TAGET_MODEL"):
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def renamed(name, model, environment):
    model_part = f"-{model_suffix(model)}"
    stem = name.removesuffix(OPT_SUFFIX)
    existing_suffixes = tuple(
        f"{model_part}{ending}".casefold() for ending in ("", "-d", "-mtp", "-d-mtp")
    )
    if stem.casefold().endswith(existing_suffixes):
        return name

    suffix = model_part
    if environment.get("draft_model_id"):
        suffix += "-d"

    speculative = environment.get("speculative_decoding") or {}
    fixed_server = environment.get("fixed_server") or {}
    algorithm = str(speculative.get("algorithm")).casefold()
    fixed_algorithm = str(fixed_server.get("speculative_algorithm")).casefold()
    if algorithm == "mtp" or fixed_algorithm == "nextn":
        suffix += "-mtp"

    marker = name[len(stem):]
    return f"{stem}{suffix}{marker}"


def utc_cutoff(value):
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        cutoff = datetime.fromisoformat(value)
        if cutoff.utcoffset() is not None:
            cutoff = cutoff.astimezone(timezone.utc)
        else:
            cutoff = cutoff.replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError("use an ISO 8601 date or timestamp") from error
    return cutoff.isoformat().replace("+00:00", "Z")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        default=(
            "maorblumberg-tel-aviv-university/"
            "inference-optimization"
        ),
        help="W&B entity/project",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--since",
        type=utc_cutoff,
        metavar="DATE_OR_TIMESTAMP",
        help="Select runs created at or after this ISO 8601 cutoff (defaults to UTC)",
    )
    scope.add_argument(
        "--run-id",
        action="append",
        metavar="ID",
        help="Select a specific W&B run ID. Repeat for multiple runs.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply changes; otherwise only preview",
    )
    args = parser.parse_args()

    import wandb

    api = wandb.Api(timeout=60)
    if args.run_id:
        filters = {"name": {"$in": list(dict.fromkeys(args.run_id))}}
    elif args.since:
        filters = {"createdAt": {"$gte": args.since}}
    else:
        filters = {}
    planned = []
    skipped = 0
    found_ids = set()

    for run in api.runs(args.project, filters=filters):
        found_ids.add(run.id)
        old_name = run.name or ""
        config = run.config
        model = get_target_model(config)
        if not old_name.lower().startswith(PREFIXES) and model != INCLUDED_MODEL:
            continue

        if not model:
            print(f"SKIP {run.id}: missing target_model ({old_name})")
            skipped += 1
            continue

        try:
            new_name = renamed(old_name, model, config.get("environment") or {})
        except ValueError as error:
            print(f"SKIP {run.id}: {error} ({old_name})")
            skipped += 1
            continue
        if new_name == old_name:
            continue

        planned.append((run, old_name, new_name))
        print(f"\nRun ID: {run.id}")
        print(f"Model:  {model}")
        print(f"Before: {old_name}")
        print(f"After:  {new_name}")

    print(f"\nPlanned: {len(planned)}; skipped: {skipped}")
    missing_ids = sorted(set(args.run_id or ()) - found_ids)
    if missing_ids:
        parser.exit(1, f"Run IDs not found in {args.project}: {', '.join(missing_ids)}\n")

    if not args.apply:
        print("Preview only. Add --apply to rename.")
        return

    failures = 0
    for run, old_name, new_name in planned:
        try:
            run.name = new_name
            run.update()
            print(f"RENAMED {run.id}: {new_name}")
        except Exception as error:
            failures += 1
            print(f"FAILED {run.id}: {error}")

    print(f"\nRenamed: {len(planned) - failures}; failed: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
