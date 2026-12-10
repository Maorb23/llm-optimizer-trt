"""Snapshot the last week's W&B runs whose display names start with auto."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from fetch_wandb_runs import encode_wandb_value


def main():
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/autobench_wandb'))
    args = parser.parse_args()
    until = datetime.now(timezone.utc)
    since = until - timedelta(days=7)
    project = 'maorblumberg-tel-aviv-university/inference-optimization'
    api = wandb.Api(timeout=90)
    filters = {'createdAt': {'$gte': since.isoformat(), '$lte': until.isoformat()},
               'displayName': {'$regex': '^auto'}}
    args.output.mkdir(parents=True, exist_ok=True)
    runs = list(api.runs(project, filters=filters, order='+createdAt'))
    inventory = {'project': project, 'since': since.isoformat(), 'until': until.isoformat(),
                 'name_prefix': 'auto', 'run_ids': [run.id for run in runs], 'runs': []}
    (args.output / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    print(f'Found {len(runs)} runs from {since.isoformat()} through {until.isoformat()}', flush=True)
    for index, run in enumerate(runs, 1):
        directory = args.output / 'wandb_export' / run.id
        directory.mkdir(parents=True, exist_ok=True)
        metadata = dict(id=run.id, name=run.name, url=run.url, created_at=run.created_at,
                        state=run.state, config=dict(run.config), summary=dict(run.summary))
        (directory / 'run.json').write_text(json.dumps(metadata, indent=2, default=encode_wandb_value) + '\n')
        history = directory / 'history.jsonl'
        pending = directory / 'history.jsonl.tmp'
        count = 0
        with pending.open('w') as output:
            for row in run.scan_history(page_size=1000):
                output.write(json.dumps(row, default=encode_wandb_value) + '\n')
                count += 1
        pending.replace(history)
        artifacts = []
        for artifact in run.logged_artifacts():
            if artifact.type == 'optimization-results':
                artifact.download(root=str(directory / 'artifacts' / artifact.name))
                artifacts.append(artifact.name)
        worker = metadata['config'].get('environment', {}).get('multi_gpu', {}).get('worker', {}).get('name')
        inventory['runs'].append(dict(id=run.id, name=run.name, worker=worker,
                                      state=run.state, history_rows=count, artifacts=artifacts))
        (args.output / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
        print(f'{index}/{len(runs)} {run.id} worker={worker} rows={count}', flush=True)


if __name__ == '__main__':
    main()
