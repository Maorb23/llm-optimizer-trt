"""Download W&B run metadata, history, and result artifacts from a cutoff."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from rename_wandb_runs import utc_cutoff


def encode_wandb_value(value):
    from wandb.apis.public.summary import SummarySubDict

    if isinstance(value, SummarySubDict):
        return dict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def archived_run_ids(root, project):
    ids = set()
    for database in root.rglob("*"):
        if database.suffix not in {".db", ".sqlite", ".sqlite3"}:
            continue
        if "wandb_export" in database.relative_to(root).parts or not database.is_file():
            continue
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'study_user_attributes'"
            ).fetchone()
            if not table:
                continue
            for (value,) in db.execute(
                "SELECT value_json FROM study_user_attributes WHERE key = 'wandb'"
            ):
                tracking = json.loads(value)
                if not isinstance(tracking, dict) or not tracking.get("id"):
                    continue
                url = tracking.get("url")
                if not url or f"/{project}/runs/" in url:
                    ids.add(tracking["id"])
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True, type=utc_cutoff,
                        help="Inclusive creation cutoff (ISO 8601, UTC by default)")
    parser.add_argument("--project", help="W&B entity/project", default=(
        "maorblumberg-tel-aviv-university/inference-optimization"
    ))
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "runs",
                        help="Local runs directory (defaults to the repository's runs/)")
    args = parser.parse_args()

    import wandb

    api = wandb.Api(timeout=60)
    runs = api.runs(args.project, filters={"createdAt": {"$gte": args.since}})
    archived = archived_run_ids(args.output, args.project)
    count = 0
    skipped = 0
    for run in runs:
        if run.id in archived:
            skipped += 1
            continue
        directory = args.output.joinpath("wandb_export", *args.project.split("/"), run.id)
        directory.mkdir(parents=True, exist_ok=True)
        metadata = {
            "id": run.id,
            "name": run.name,
            "url": run.url,
            "created_at": run.created_at,
            "state": run.state,
            "config": dict(run.config),
            "summary": dict(run.summary),
        }
        metadata_json = json.dumps(metadata, indent=2, default=encode_wandb_value)
        (directory / "run.json").write_text(metadata_json + "\n", encoding="utf-8")
        history = directory / "history.jsonl"
        pending_history = history.with_suffix(".jsonl.tmp")
        with pending_history.open("w", encoding="utf-8") as output:
            for row in run.scan_history():
                output.write(json.dumps(row, default=encode_wandb_value) + "\n")
        pending_history.replace(history)
        for artifact in run.logged_artifacts():
            if artifact.type == "optimization-results":
                artifact.download(root=str(directory / "artifacts" / artifact.name))
        count += 1
        print(f"Downloaded {run.id} to {directory}")

    print(f"Downloaded {count} run(s) created since {args.since}.")
    print(f"Skipped {skipped} run(s) already present in the VM archive.")


if __name__ == "__main__":
    main()
