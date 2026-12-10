"""Select two local W&B studies and replay their saved task states with the pinned scorer."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import sqlite3
import sys

REVISION = '4a8e1061254004d9dac807054eed33fad7d1ff14'
SEED = 20261208


def source_hash(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts:
            digest.update(path.relative_to(root).as_posix().encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / 'runs/autobench_wandb/scorer_audit'
    output.mkdir(parents=True, exist_ok=True)
    pinned = output / f'AutomationBench-{REVISION}'
    shutil.copytree(args.source, pinned, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    digest = source_hash(pinned)
    sys.path.insert(0, str(pinned))
    from automationbench.rubric import partial_credit, task_completed_correctly
    from automationbench.schema.world import WorldState

    rng = random.Random(SEED)
    candidates = []
    for database in sorted((root / 'runs/vm-89.169.126.10/runs').glob('*/*/studies.sqlite3')):
        with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as connection:
            attrs = {}
            names = dict(connection.execute('SELECT study_id,study_name FROM studies'))
            for sid, key, value in connection.execute(
                    "SELECT study_id,key,value_json FROM study_user_attributes WHERE key IN ('contract','wandb')"):
                attrs.setdefault(sid, {})[key] = json.loads(value)
        for sid, values in attrs.items():
            contract = values.get('contract', {})
            if contract.get('workload', {}).get('dataset_name') != 'automationbench_simple':
                continue
            run = values.get('wandb', {})
            if not run.get('id'):
                continue
            contract = dict(contract, study_name=names[sid])
            for quality in sorted(database.parent.glob(contract['study_name'] + '-*measured.quality.jsonl')):
                if quality.with_name(quality.name.replace('.quality.jsonl', '.trajectories.jsonl')).exists():
                    candidates.append((run, contract, quality))
    # Random studies first. Then choose a random usable trial with both outcome classes.
    selected = rng.sample(candidates, 2)
    examples, run_audits = [], []
    for run_index, (run, contract, quality_path) in enumerate(selected):
        usable = []
        with quality_path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                record = json.loads(line)
                scores = record.get('scores', [])
                clean = [s for s in scores if not s.get('error') and not s.get('scorer_error')
                         and s.get('end_state') is not None and s.get('assertions')]
                counts = Counter(s['task_completed_correctly'] for s in clean)
                if counts[1.0] >= 2 and counts[0.0] >= 1:
                    usable.append((line_number, record, clean))
        if not usable:
            raise ValueError(f'Selected study {run["id"]} has no scored trial with both outcome classes')
        line_number, record, clean = rng.choice(usable)
        manifest = record['evaluation']['manifest']
        refs_path = quality_path.parent / 'workloads' / manifest / 'references.json'
        refs = json.loads(refs_path.read_text())
        manifest_path = refs_path.with_name('manifest.json')
        doc = json.loads(manifest_path.read_text())
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
        assert hashlib.sha256(canonical(refs).encode()).hexdigest() == doc['references_sha256']
        assert hashlib.sha256(canonical(doc).encode()).hexdigest() == manifest
        expected_hash = record['evaluation']['evaluation']['benchmark']['source_sha256']
        assert digest == expected_hash, 'Pinned scorer source differs from benchmark source'
        replayed = {}
        for score in record['scores']:
            if score.get('scorer_error') or score.get('end_state') is None:
                raise ValueError('Selected trial contains an unreplayable scorer failure')
            reference = refs[score['example_id']]
            info = json.loads(reference['info'])
            frozen = next(e for e in doc['examples'] if e['example_id'] == score['example_id'])
            assert hashlib.sha256(canonical(reference).encode()).hexdigest() == frozen['task_sha256']
            state = dict(info=info, initial_state=info['initial_state'], world=WorldState(**score['end_state']))
            credit = partial_credit(state)
            success = 0.0 if score.get('error') else task_completed_correctly(state)
            assert credit == score['partial_credit'], (run['id'], score['example_id'], 'partial credit mismatch')
            assert success == score['task_completed_correctly'], (run['id'], score['example_id'], 'binary mismatch')
            assert state['_assertion_results'] == score['assertions'], 'Assertion replay mismatch'
            replayed[score['example_id']] = dict(partial_credit=credit, task_completed_correctly=success,
                                                assertions=state['_assertion_results'])
        expected = record['evaluation']['quality']
        assert sum(s['partial_credit'] for s in record['scores']) / len(record['scores']) == expected['partial_credit']
        assert sum(s['task_completed_correctly'] for s in record['scores']) / len(record['scores']) == expected['accuracy']
        chosen = rng.sample([s for s in clean if s['task_completed_correctly'] == 1], 2 if run_index == 0 else 1)
        chosen += rng.sample([s for s in clean if s['task_completed_correctly'] == 0], 1)
        worker = contract['environment']['multi_gpu']['worker']['name']
        for score in chosen:
            turns = []
            for i, inference in enumerate(score['inference'], 1):
                # Tool results appear in the next request's conversation. Keep the
                # full conversation but omit repeated tool schemas and timing arrays.
                turns.append(dict(turn=i, response=inference.get('response'),
                                  finish_reason=inference.get('finish_reason'),
                                  error=inference.get('error')))
            history = score['inference'][-1]['request']['messages'] if score['inference'] else []
            if score['inference']:
                history = [*history, score['inference'][-1]['response']]
            examples.append(dict(run_id=run['id'], run_url=run.get('url'), worker=worker,
                study=contract['study_name'], attempt=record['attempt'], example_id=score['example_id'],
                task_name=score['task_name'], outcome='Correct' if score['task_completed_correctly'] else 'Wrong',
                quality_source=str(quality_path.relative_to(root)), quality_line=line_number,
                references_source=str(refs_path.relative_to(root)), manifest=manifest,
                partial_credit=score['partial_credit'], task_completed_correctly=score['task_completed_correctly'],
                error=score['error'], scorer_error=score['scorer_error'], truncated=score['truncated'],
                assertions=score['assertions'], replay=replayed[score['example_id']],
                prompt=refs[score['example_id']]['prompt'], conversation=history, turns=turns,
                initial_state=json.loads(refs[score['example_id']]['info'])['initial_state'],
                end_state=score['end_state']))
        run_audits.append(dict(run_id=run['id'], url=run.get('url'), worker=worker, study=contract['study_name'],
                              attempt=record['attempt'], quality_source=str(quality_path.relative_to(root)),
                              quality_line=line_number, tasks_replayed=len(replayed),
                              accuracy=expected['accuracy'], partial_credit=expected['partial_credit']))
    assert Counter(e['outcome'] for e in examples) == {'Correct': 3, 'Wrong': 2}
    audit = dict(seed=SEED, eligible_local_studies=len(candidates), scorer_revision=REVISION,
                 scorer_source_sha256=digest, source_tree=str(pinned.relative_to(root)), runs=run_audits,
                 selection='Uniform sample of two sorted local W&B studies with quality and trajectory files; '
                           'then a random trial with both outcome classes; stratified random tasks (3 correct, 2 wrong).',
                 scope='Replays assertions against saved final simulator states and frozen initial states. '
                       'Does not rerun model inference or replay tool execution.')
    (output / 'examples.json').write_text(json.dumps(examples, indent=2) + '\n')
    (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
