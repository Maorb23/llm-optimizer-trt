"""Export physical allocation labels and compare measured benchmark conditions."""

import argparse
import json
import statistics
from pathlib import Path

from llm_optimizer.experiment.multi_gpu import load_workers
from llm_optimizer.experiment.multi_gpu_checks import allocation


def export_mapping(config, output):
    rows = []
    for worker in load_workers(config):
        for gpu in allocation(worker):
            labels = {
                "worker": worker.name,
                "UUID": gpu["uuid"],
                "gpu": gpu["index"],
                "local_device": str(gpu["local_device"]),
            }
            rows.append(
                "llm_worker_gpu_info{"
                + ",".join(f"{k}={json.dumps(v)}" for k, v in labels.items())
                + "} 1"
            )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("\n".join(rows) + "\n")
    temporary.replace(destination)


def compare_measurements(rows):
    """Input matched repetitions, collected with identical frozen workload/config.

    Pairing by repetition reduces drift; report all observations and sample count.
    This quantifies measured overhead without imposing an invented acceptance SLA.
    """
    pairs = {}
    for row in rows:
        key = (
            row["campaign_configuration"],
            row["workload_signature"],
            row["repetition"],
        )
        condition = row["condition"]
        if condition in pairs.setdefault(key, {}):
            raise ValueError("Duplicate condition/repetition")
        pairs[key][condition] = row
    changes = []
    for key, pair in pairs.items():
        if set(pair) != {"baseline", "comparison"}:
            raise ValueError(f"Unmatched measurement: {key}")
        base, measured = pair["baseline"]["metrics"], pair["comparison"]["metrics"]
        if set(base) != set(measured):
            raise ValueError("Metric sets differ")
        if any(v <= 0 for v in base.values()):
            raise ValueError("Positive baseline metrics required")
        changes.append(
            {
                metric: (measured[metric] / value - 1) * 100
                for metric, value in base.items()
            }
        )
    if not changes:
        raise ValueError("No matched repetitions")
    return {
        "pairs": len(changes),
        "percent_changes": changes,
        "median_percent_change": {
            metric: statistics.median(row[metric] for row in changes)
            for metric in changes[0]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    mapping = sub.add_parser("mapping")
    mapping.add_argument("config")
    mapping.add_argument("--output", default="monitoring/textfile/workers.prom")
    compare = sub.add_parser("compare")
    compare.add_argument("measurements", help="JSON list of paired conditions")
    args = parser.parse_args()
    if args.command == "mapping":
        export_mapping(args.config, args.output)
    else:
        print(
            json.dumps(
                compare_measurements(json.loads(Path(args.measurements).read_text())),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
