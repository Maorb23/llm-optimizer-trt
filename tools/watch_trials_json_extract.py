import argparse
import re
import time
from datetime import datetime, timezone

import wandb

PROJECT = "maorblumberg-tel-aviv-university/inference-optimization"
TERMINAL_STATES = {"finished", "failed", "crashed", "killed"}


def resolve_run_path(api, name):
    if "/" in name:
        return name

    if re.fullmatch(r"[a-z0-9]{8}", name):
        return f"{PROJECT}/{name}"

    matches = list(api.runs(PROJECT, filters={"display_name": name}))
    if len(matches) == 1:
        return f"{PROJECT}/{matches[0].id}"
    if not matches:
        raise SystemExit(f"No W&B run found with display name {name!r}.")

    ids = ", ".join(run.id for run in matches)
    raise SystemExit(f"Multiple runs named {name!r}. Rerun with a run ID: {ids}")


def read_trials(run):
    trials = {}
    for row in run.scan_history(page_size=1000):
        number = row.get("trial/number")
        if number is not None:
            trials.setdefault(int(number), {}).update(
                {key: value for key, value in row.items() if value is not None}
            )
    return trials


def fmt(value, scale=1, decimals=2):
    if value is None:
        return "—"
    return f"{value * scale:.{decimals}f}"


def print_trials(run, trials):
    objectives = run.config.get("metrics") or sorted({
        key.removeprefix("objective/")
        for row in trials.values()
        for key in row
        if key.startswith("objective/")
    })

    print("\033[2J\033[H", end="")
    print(f"{run.name} [{run.state}] | {datetime.now(timezone.utc):%H:%M:%S UTC}")
    print(run.url)
    print("Study:", run.config.get("study_name"))
    print("Objectives:", ", ".join(objectives) or "—",
          "| Directions:", run.config.get("directions"))
    print()
    print(f"{'Trial':>5}  {'State':<9} {'Field %':>8} {'JSON %':>8} {'Schema %':>8} {'Capped':>7} "
          f"{'Tok/s':>9} {'TTFT ms':>9} {'E2E ms':>10}  Objective")

    for number, row in sorted(trials.items()):
        objective_values = ", ".join(
            fmt(row.get(f"objective/{key}")) for key in objectives
        )
        print(
            f"{number:>5}  {row.get('trial/state', '—'):<9} "
            f"{fmt(row.get('benchmark/quality/field_accuracy'), scale=100):>8} "
            f"{fmt(row.get('benchmark/quality/json_validity'), scale=100):>8} "
            f"{fmt(row.get('benchmark/quality/schema_compliance'), scale=100):>8} "
            f"{fmt(row.get('benchmark/quality/truncated'), decimals=0):>7} "
            f"{fmt(row.get('benchmark/output_throughput')):>9} "
            f"{fmt(row.get('benchmark/p95_ttft_ms')):>9} "
            f"{fmt(row.get('benchmark/p95_e2e_latency_ms')):>10}  "
            f"{objective_values or '—'}"
        )

    print(f"\n{len(trials)} trials reported to this W&B run.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Watch JSON extraction trial results in W&B.")
    parser.add_argument("--run-name", required=True, help="Run ID, path, or display name")
    parser.add_argument("--interval", type=float, default=30, help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit")
    args = parser.parse_args()
    if not args.interval > 0:
        parser.error("--interval must be positive")

    api = wandb.Api(timeout=30)
    path = resolve_run_path(api, args.run_name)

    try:
        while True:
            api.flush()
            run = api.run(path)
            print_trials(run, read_trials(run))
            if args.once or run.state.lower() in TERMINAL_STATES:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped watching.")


if __name__ == "__main__":
    main()
