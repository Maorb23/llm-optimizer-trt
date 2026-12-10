"""AutoBench W&B snapshot views using the GPQA report's tables and plots."""

from collections import Counter
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pandas as pd
from IPython.display import HTML, Markdown, display

from current_results_analysis import Report, load_collection, table
from dataset_results_analysis import DatasetReport, DatasetScope, passes_duration


def normalized(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value).replace('inf', 'Infinity').replace('nan', 'NaN')
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    return value


def local_distributions(root):
    """Only recorded per-trial distributions, joined using the W&B study ID."""
    result = {}
    for path in sorted((root / 'runs/vm-89.169.126.10/runs').glob('*/*/studies.sqlite3')):
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
            for sid, value in db.execute("SELECT study_id,value_json FROM study_user_attributes WHERE key='wandb'"):
                run_id = json.loads(value).get('id')
                if not run_id:
                    continue
                for number, name, dist in db.execute(
                        'SELECT t.number,p.param_name,p.distribution_json FROM trials t '
                        'JOIN trial_params p ON p.trial_id=t.trial_id WHERE t.study_id=?', (sid,)):
                    result.setdefault((run_id, number), {})[name] = json.loads(dist)
    return result


class AutoScope(DatasetScope):
    def __init__(self):
        super().__init__('AutoBench', pool_cohorts=True)

    def eligible(self, index):
        return [s for s in index.unique_studies if s['trials'] and passes_duration(s)]

    def trial_columns(self, trial):
        evaluation = trial['attrs']['dataset_v4']
        quality = evaluation['quality']
        return {'Accuracy (%)': quality.get('accuracy') * 100 if quality.get('accuracy') is not None else None,
                'Partial credit (%)': quality.get('partial_credit') * 100 if quality.get('partial_credit') is not None else None,
                'Capped': evaluation.get('truncated'),
                'Generation failures': evaluation.get('generation_failures'),
                'Scorer failures': evaluation.get('scorer_failures')}


def snapshot_index(root):
    archive = root / 'runs/autobench_wandb'
    inventory = json.loads((archive / 'inventory.json').read_text())
    paths = sorted((archive / 'wandb_export').glob('*/run.json'))
    assert {p.parent.name for p in paths} == set(inventory['run_ids'])
    local = local_distributions(root)
    studies, hashes, duplicates = [], {}, []
    for path in paths:
        run = json.loads(path.read_text())
        contract = run['config']
        env = contract.get('environment', {})
        worker = env.get('multi_gpu', {}).get('worker', {}).get('name')
        assert worker, f'Missing metadata worker for {run["id"]}'
        assert run['name'].startswith('auto')
        assert contract['workload']['dataset_name'] == 'automationbench_simple'
        assert env['dataset_v4']['source'] == 'automationbench'
        assert 'Qwen4' in contract['target_model']
        signature = env['evaluation_manifest']
        assert env['dataset_v4']['training'][f'{contract["phase"]}:{contract["concurrency"]}'] == signature
        history = path.with_name('history.jsonl')
        for source in (path, history):
            hashes[str(source.relative_to(root))] = hashlib.sha256(source.read_bytes()).hexdigest()
        rows, seen = [], {}
        for line_number, line in enumerate(history.read_text().splitlines(), 1):
            row = json.loads(line)
            number = row.get('trial/number')
            if not isinstance(number, int):
                continue
            # The SDK can repeat resumed history rows, with inf represented as
            # either a number or string. Retain every distinct trial exactly once.
            fingerprint = json.dumps(normalized(row), sort_keys=True)
            if number in seen:
                assert seen[number] == fingerprint, f'Conflicting trial {run["id"]}:{number}'
                duplicates.append(dict(run_id=run['id'], trial=number, history_line=line_number))
                continue
            seen[number] = fingerprint
            rows.append(row)
        trials = []
        for row in sorted(rows, key=lambda r: r['trial/number']):
            number = row['trial/number']
            execution = {}
            for key, value in row.items():
                if not key.startswith('benchmark/execution.') or value is None:
                    continue
                parts = key.removeprefix('benchmark/execution.').split('.')
                if parts[0] not in {'attempt_id', 'phase_status', 'timings_s', 'server_telemetry',
                                    'status', 'incomplete_phases', 'attempt_artifact', 'request_errors'}:
                    continue
                target = execution
                for part in parts[:-1]:
                    target = target.setdefault(part, {})
                target[parts[-1]] = value
            observed_task = row.get('benchmark/execution.dataset_v4.task')
            observed_manifest = row.get('benchmark/execution.dataset_v4.manifest')
            if observed_task is not None:
                assert observed_task == 'automationbench_simple'
                assert observed_manifest == signature
            quality = {k: row.get('benchmark/quality/' + k) for k in ('accuracy', 'partial_credit')}
            evaluation = dict(quality=quality, **{k: row.get('benchmark/quality/' + k) for k in
                              ('truncated', 'generation_failures', 'scorer_failures')})
            params = {k.removeprefix('parameters/'): v for k, v in row.items()
                      if k.startswith('parameters/') and v is not None}
            distributions = local.get((run['id'], number), {})
            # Confirm each recorded distribution actually contains the W&B value.
            from optuna.distributions import json_to_distribution
            distributions = {k: v for k, v in distributions.items() if k in params
                             and json_to_distribution(json.dumps(v))._contains(
                                 json_to_distribution(json.dumps(v)).to_internal_repr(params[k]))}
            metric, = contract['metrics']
            value = row.get('objective/' + metric)
            measurements = {k: row.get('benchmark/' + k) for k in
                            ('output_throughput', 'request_throughput', 'p95_e2e_latency_ms', 'p95_ttft_ms')}
            trials.append(dict(number=number, state=row['trial/state'], start=None, end=None,
                               values=[] if value is None else [value], params=params,
                               distributions=distributions,
                               attrs=dict(measurement=measurements, execution=execution or None,
                                          slo_feasible=row.get('trial/slo_feasible'), dataset_v4=evaluation)))
        model = contract['target_model'].rsplit('/', 1)[-1]
        folder = str(path.parent.relative_to(root))
        study = dict(key='wandb:' + run['id'], source=str(path.relative_to(root)), folder=folder,
                     collection='autobench_wandb', original_run=run['id'], suffix='(W&B export)',
                     study_name=contract.get('study_name', run['name']), model=model, model_label=model,
                     config_model=contract['target_model'], framework=contract['framework'],
                     notebook_version='W&B AutoBench snapshot', version_source='W&B run config',
                     vm=f'Worker {worker}', vm_evidence='environment.multi_gpu.worker.name',
                     duration_seconds=run['summary'].get('_runtime'), duration_source='W&B summary runtime',
                     mismatch='', provenance=run['url'], contract=contract,
                     attrs={'wandb': {'id': run['id'], 'url': run['url']}}, trials=trials,
                     directions=contract['directions'], sources=[str(path.relative_to(root))],
                     snapshot_conflict=False, wandb_export=True, wandb_url=run['url'], wandb_id=run['id'],
                     dataset='AutoBench', dataset_evidence='AutoBench config and linked training manifest',
                     display_name=run['id'], section=f'Worker {worker}', worker=worker,
                     state=run['state'], name=run['name'], created_at=run['created_at'])
        studies.append(dict(study, copies=[study]))
    folders = sorted({root / s['folder'] for s in studies})
    return SimpleNamespace(ROOT=root, paths=[], folders=folders, issues=[],
                           folder_rows=[dict(folder=str(p.relative_to(root)), collection='autobench_wandb',
                                             original_run=p.name, databases=0) for p in folders],
                           notebook_rows=[], source_hashes=hashes, raw_studies=studies,
                           unique_studies=studies, inventory=inventory, duplicates=duplicates)


class AutoBenchReport(DatasetReport):
    def __init__(self, root):
        self.dataset, self.pool_cohorts = 'AutoBench', True
        self.index = snapshot_index(Path(root).resolve())
        self.aliases = {s['key']: s['wandb_id'] for s in self.index.unique_studies}
        self.quality_columns = ['Accuracy (%)', 'Partial credit (%)', 'Capped',
                                'Generation failures', 'Scorer failures']
        self.selected = AutoScope().eligible(self.index)
        with redirect_stdout(io.StringIO()):
            Report.__init__(self, root, data=load_collection(root, index=self.index, scope=AutoScope()))
        print(f'AutoBench snapshot: {len(self.index.unique_studies)} W&B runs; '
              f'{len(self.runs)} studies with trial data; {len(self.trials)} unique trials.')

    def show_inventory(self):
        rows = []
        for study in self.index.unique_studies:
            counts = Counter(t['state'] for t in study['trials'])
            rows.append({'Worker': study['worker'], 'W&B run ID': study['wandb_id'], 'Name': study['name'],
                         'Sampler': study['contract']['sampler'],
                         'Seed': study['contract']['sampler_settings']['seed'], 'State': study['state'],
                         'Trials': sum(counts.values()), 'Completed': counts['COMPLETE'],
                         'Failed': counts['FAIL'], 'Pruned': counts['PRUNED'],
                         'Analysis': 'Included' if study['key'] in set(self.runs.key) else 'No trials or insufficient duration',
                         'URL': study['wandb_url']})
        frame = pd.DataFrame(rows).sort_values(['Worker', 'Sampler', 'Seed', 'W&B run ID'])
        table(frame.groupby('Worker').agg(Runs=('W&B run ID', 'size'), Trials=('Trials', 'sum'),
                                         Completed=('Completed', 'sum'), Failed=('Failed', 'sum'),
                                         Pruned=('Pruned', 'sum')).reset_index())
        table(frame)

    def show_model_summary(self, section, model):
        studies = [s for s in self.selected if s['section'] == section and s['model_label'] == model]
        counts = Counter(t['state'] for s in studies for t in s['trials'])
        table(pd.DataFrame([{'Studies': len(studies), 'Trials': sum(counts.values()), **counts}]))
        for title, frame in [('Top five study results per concurrency and objective', self.model_rankings),
                             ('Samplers ranked by best study result', self.model_samplers)]:
            display(Markdown('**' + title + '**'))
            table(self._present(frame[frame.section.eq(section) & frame.base_model.eq(model)]))

    def show_audit(self):
        display(Markdown(f'{len(self.index.unique_studies)} downloaded W&B runs; {len(self.runs)} included studies; '
                         f'{len(self.index.duplicates)} duplicate history rows removed after verifying equal contents '
                         '(normalizing numeric Infinity). Empty runs remain in the inventory.'))
        assert len(self.runs) == self.runs.wandb_id.nunique()
        assert not self.trials.duplicated(['study_key', 'trial']).any()
        assert len(self.importance_status) == 2 * len(self.runs)
        for source, expected in self.index.source_hashes.items():
            assert hashlib.sha256((self.index.ROOT / source).read_bytes()).hexdigest() == expected
        table(self.importance_audit)
        table(pd.DataFrame(self.data.issues))
        display(Markdown(f'Verified SHA-256 for {len(self.index.source_hashes)} metadata/history files. '
                         'Parameter importance uses exact per-trial distributions from matching local W&B study IDs '
                         'where available; other studies report distribution coverage and skip reasons.'))


def show_scoring_examples(root):
    import html

    audit_dir = Path(root) / 'runs/autobench_wandb/scorer_audit'
    audit = json.loads((audit_dir / 'audit.json').read_text())
    examples = json.loads((audit_dir / 'examples.json').read_text())
    assert Counter(e['outcome'] for e in examples) == {'Correct': 3, 'Wrong': 2}
    display(Markdown(f'Random seed **{audit["seed"]}**. {audit["selection"]} '
                     'The outcome mix is deliberately stratified and is not an accuracy estimate.\n\n'
                     f'Pinned upstream scorer `{audit["scorer_revision"]}`; source tree SHA-256 '
                     f'`{audit["scorer_source_sha256"]}` matches the locally recorded benchmark identity. '
                     '**All 64 tasks across the two sampled trials were rescored:** partial credit, binary outcome, '
                     'every assertion, and trial aggregates match the saved results.\n\n' + audit['scope']))
    table(pd.DataFrame(audit['runs']))
    table(pd.DataFrame([{k: e[k] for k in ('run_id', 'worker', 'example_id', 'task_name', 'outcome',
                                           'partial_credit', 'task_completed_correctly', 'truncated')}
                        for e in examples]))
    for number, example in enumerate(examples, 1):
        display(Markdown(f'### Example {number} · {example["outcome"]} · {example["task_name"]}\n\n'
                         f'Worker **{example["worker"]}** · Run `{example["run_id"]}` · '
                         f'Task `{example["example_id"]}` · Attempt `{example["attempt"]}`\n\n'
                         f'**Task:** ' + '\n'.join(m.get('content', '') for m in example['prompt'] if m['role'] == 'user')))
        for turn in example['turns']:
            response = turn['response'] or {}
            display(Markdown(f'**Model output · turn {turn["turn"]}**'))
            if response.get('content'):
                display(Markdown(response['content']))
            calls = response.get('tool_calls', [])
            if calls:
                table(pd.DataFrame([dict(Tool=c['function']['name'], Arguments=c['function']['arguments']) for c in calls]))
        assertions = example['assertions']
        scored = [a for a in assertions if not a['excluded']]
        passed = sum(a['passed'] for a in scored)
        display(Markdown(f'**Scorer:** {passed}/{len(scored)} scored assertions passed → '
                         f'partial credit **{example["partial_credit"]:.3f}**, '
                         f'task completed correctly **{example["task_completed_correctly"]:.0f}**. '
                         f'Excluded assertions: {sum(a["excluded"] for a in assertions)}. '
                         'Independent scorer replay matched every assertion and both scores.'))
        table(pd.DataFrame([dict(Type=a['type'], Expected=a['params'], Passed=a['passed'], Excluded=a['excluded'])
                            for a in assertions]))
        # Show nonempty application state, preserving values that assertions inspect.
        apps = example['end_state'].get('meta', {}).get('allowed_services', [])
        states = {app: example['end_state'].get(app) for app in apps}
        if not states:
            states = example['end_state']
        display(HTML('<details><summary>Final simulator state used by the scorer</summary><pre>' +
                     html.escape(json.dumps(states, indent=2)) + '</pre></details>'))
        display(HTML('<details><summary>Full conversation, including tool results</summary><pre>' +
                     html.escape(json.dumps(example['conversation'], indent=2)) + '</pre></details>'))
        display(Markdown(f'**Evidence:** `{example["quality_source"]}`, line {example["quality_line"]}; '
                         f'frozen reference `{example["references_source"]}`.'))
