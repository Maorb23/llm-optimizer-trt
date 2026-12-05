"""Dataset-scoped views of the November 17 archive."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

import pandas as pd
from IPython.display import Markdown, display

from current_results_analysis import (
    Report, canonical, group_rows, heading, index_collection,
    load_collection, model_summary_tables, objective_heading, table,
)

DATASETS = ('ShareGPT', 'HumanEval', 'JSON extraction', 'GPQA')
MIN_NEW_RUN_SECONDS = 7
# Runs already in the published summaries with a short or unrecorded duration.
LEGACY_DURATION_EXCEPTIONS = frozenset({
    'kevx3j0g', 'f7an1v7a', '9ethqcx5', 'x678z1cd', 'jo3meix6', 'yagquswe', '8rczf8z1',
})
QUALITY = {
    'GPQA': {'accuracy': 'Accuracy (%)'},
    'HumanEval': {'pass@1': 'Pass@1 (%)'},
    'JSON extraction': {'field_accuracy': 'Field accuracy (%)', 'json_validity': 'JSON validity (%)',
                        'schema_compliance': 'Schema compliance (%)'},
}


def read_metadata(path):
    with path.open() as stream:
        return json.load(stream)


def wandb_run_id(study):
    wandb = study['attrs'].get('wandb') or {}
    return wandb.get('id') or (wandb.get('url') or '').rstrip('/').rsplit('/', 1)[-1] or None


def verified_runtime(study):
    if study['duration_seconds'] is not None:
        return study['duration_seconds']
    # A finished trial proves a lower bound on runtime even if the study is still running.
    return max(
        ((pd.Timestamp(trial['end']) - pd.Timestamp(trial['start'])).total_seconds()
         for trial in study['trials'] if trial['start'] and trial['end']
         and trial['state'] in {'COMPLETE', 'FAIL', 'PRUNED'}),
        default=None,
    )


def passes_duration(study):
    duration = verified_runtime(study)
    return (wandb_run_id(study) in LEGACY_DURATION_EXCEPTIONS
            or (duration is not None and duration > MIN_NEW_RUN_SECONDS))


def classify_dataset(study, manifests):
    contract = study['contract']
    env = contract.get('environment', {})
    workload = contract.get('workload') or {}
    mode = workload.get('dataset_name')
    folder = Path(study['folder'])
    if mode == 'frozen_chat_v4':
        signature = env.get('evaluation_manifest')
        training = (env.get('dataset_v4') or {}).get('training', {})
        expected = training.get(f"{contract.get('phase')}:{contract.get('concurrency')}")
        if not signature or (expected and expected != signature):
            return None, 'Missing or conflicting training manifest link'
        data = manifests.get(folder / 'workloads' / signature / 'manifest.json', {})
        identity, task = data.get('dataset_id', ''), data.get('task')
        if data.get('role') == 'train':
            if identity == 'Idavidrein/gpqa' and task == 'gpqa_diamond':
                return 'GPQA', 'Linked GPQA Diamond training manifest'
            if identity == 'openai/openai_humaneval' and task == 'humaneval':
                return 'HumanEval', 'Linked HumanEval training manifest'
            if Path(identity).name.startswith('llmstructbench2-') and task == 'extraction':
                return 'JSON extraction', 'Linked LLMStructBench extraction training manifest'
        return None, 'Missing or unrecognized frozen training manifest'

    if mode in {'random', 'sharegpt'}:
        env_workload = env.get('dataset') or {}
        paths = [workload.get('dataset_path'), env_workload.get('dataset_path')]
        if env_workload.get('dataset_name', mode) != mode:
            return None, 'Workload and environment dataset modes conflict'
        legacy = manifests.get((folder, env.get('workload_sha256')))
        if legacy:
            if legacy.get('dataset_name') != mode:
                return None, 'Workload and request manifest dataset modes conflict'
            paths.append(legacy.get('dataset_path'))
        if any(path and 'sharegpt' not in Path(path).name.lower() for path in paths):
            return None, 'Custom workload source could not be verified'
        if not legacy and not env_workload and mode == 'random':
            measurement = env.get('measurement')
            if measurement == 'SYNTHETIC':
                return None, 'Synthetic study with no linked request manifest or verifiable dataset source'
            return None, 'Random mode lacks linked manifest and dataset-path metadata'
        evidence = 'Linked request manifest' if legacy else 'Study workload metadata'
        sampling = 'random-length sampler seeded with ShareGPT text' if mode == 'random' else 'ShareGPT sampler'
        return 'ShareGPT', f'{evidence} and {sampling}'
    return None, 'Unrecognized workload dataset mode'


def classify_variant(study):
    env = study['contract'].get('environment', {})
    spec = env.get('speculative_decoding') or {}
    fixed = env.get('fixed_server') or {}
    native = fixed.get('speculative_config') or {}
    if isinstance(native, str):
        try:
            native = json.loads(native)
        except ValueError:
            return 'Unknown variant', 'Unreadable native speculative configuration'
    algorithm = str(spec.get('algorithm') or '').upper()
    serving = str(fixed.get('speculative_algorithm') or native.get('method') or
                  native.get('decoding_type') or '').upper()
    drafts = {draft for draft in (env.get('draft_model_id'), spec.get('draft_model_id')) if draft}
    native_path = fixed.get('speculative_draft_model_path') or native.get('model') or native.get('speculative_model')
    native_repo = re.search(r'models--([^/]+)--([^/]+)', native_path or '')
    if native_repo:
        drafts.add('/'.join(native_repo.groups()))
    methods = {method for method in (algorithm, serving) if method}
    has_draft = bool(drafts or native_path)
    built_in = spec.get('draft_source') == 'built_in_mtp'
    if len(drafts) > 1 or ((built_in or 'MTP' in methods) and has_draft):
        return 'Conflicting variant', 'Serving algorithm and draft configuration conflict'
    if methods and methods <= {'MTP', 'EAGLE', 'NEXTN'} and not has_draft:
        return 'MTP', None
    if methods <= {'DSPARK'} and ('DSPARK' in methods or any('dspark' in draft.lower() for draft in drafts)):
        return 'dSpark', None
    if methods <= {'NEXTN', 'EAGLE3'} and 'EAGLE3' in methods and has_draft:
        return 'EAGLE3', None
    if methods == {'DFLASH'} and has_draft:
        return 'DFlash', None
    if len(methods) > 1:
        return 'Conflicting variant', 'Study and native serving algorithms disagree'
    if not spec and not has_draft and not any('speculat' in key or 'draft' in key for key in fixed):
        return 'Base', None
    return 'Unknown variant', 'Speculative serving configuration could not be classified'


def exported_studies(index, archive):
    tasks = {'gpqa_diamond': 'GPQA', 'humaneval': 'HumanEval'}
    archived_ids = {wandb_run_id(study) for study in index.unique_studies}
    for path in sorted((archive / 'wandb_export').rglob('run.json')):
        source = str(path.relative_to(index.ROOT))
        try:
            run = read_metadata(path)
            identity = run['id']
            if identity in archived_ids:
                continue
            contract = run['config']
            env = contract.get('environment', {})
            folder = str(Path(source).parent)
            mode = contract.get('workload', {}).get('dataset_name')
            manifest = env.get('evaluation_manifest')
            if mode == 'frozen_chat_v4':
                training = (env.get('dataset_v4') or {}).get('training', {})
                if not manifest or training.get(f"{contract.get('phase')}:{contract.get('concurrency')}") != manifest:
                    continue
            with path.with_name('history.jsonl').open() as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            if mode == 'frozen_chat_v4':
                observed = {row['benchmark/execution.dataset_v4.task'] for row in rows
                            if row.get('benchmark/execution.dataset_v4.manifest') == manifest
                            and row.get('benchmark/execution.dataset_v4.task')}
                dataset = tasks.get(next(iter(observed))) if len(observed) == 1 else None
                evidence = 'W&B trial task linked to training manifest signature'
            else:
                dataset, evidence = classify_dataset({'contract': contract, 'folder': folder}, {})
                evidence = f'W&B export: {evidence}'
            if not dataset:
                continue
            metrics, directions = contract['metrics'], contract['directions']
            if len(metrics) != 1 or len(directions) != 1:
                continue
            trials = {}
            for row in rows:
                number, state = row.get('trial/number'), row.get('trial/state')
                if not isinstance(number, int) or state not in {'COMPLETE', 'PRUNED', 'FAIL', 'RUNNING', 'WAITING'}:
                    continue
                if number in trials:
                    raise ValueError(f'multiple logged terminal or state records for trial {number}')
                value = row.get(f'objective/{metrics[0]}')
                quality = {key: row[f'benchmark/quality/{key}'] for key in QUALITY.get(dataset, {})
                           if row.get(f'benchmark/quality/{key}') is not None}
                execution = {}
                prefix = 'benchmark/execution.'
                for key, item in row.items():
                    if not key.startswith(prefix) or item is None:
                        continue
                    parts = key[len(prefix):].split('.')
                    if parts[0] not in {'attempt_id', 'phase_status', 'timings_s', 'server_telemetry'}:
                        continue
                    target = execution
                    for part in parts[:-1]:
                        target = target.setdefault(part, {})
                    target[parts[-1]] = item
                measurements = {key: row[f'benchmark/{key}'] for key in (
                    'output_throughput', 'request_throughput', 'p95_e2e_latency_ms', 'p95_ttft_ms',
                ) if row.get(f'benchmark/{key}') is not None}
                trials[number] = dict(number=number, state=state, start=None, end=None,
                    values=[] if value is None else [value], distributions={},
                    params={k.removeprefix('parameters/'): v for k, v in row.items()
                            if k.startswith('parameters/') and v is not None},
                    attrs=dict(measurement=measurements, execution=execution or None,
                               slo_feasible=row.get('trial/slo_feasible'),
                               dataset_v4=dict(quality=quality, truncated=row.get('benchmark/quality/truncated'))))
            if not trials:
                continue
            model, framework = contract['target_model'], contract['framework']
            duration = run.get('summary', {}).get('_runtime')
            study = dict(key=f'wandb:{identity}', source=source, folder=folder,
                collection='wandb_export', original_run=identity, suffix='(W&B export)',
                study_name=contract.get('study_name') or run['name'], model=model, config_model=model,
                framework=framework, notebook_version='W&B export', version_source='W&B run config',
                vm='unknown VM (unverified)', vm_evidence='W&B export', duration_seconds=duration,
                duration_source='W&B summary runtime', mismatch='', provenance=run['url'],
                contract=contract, attrs={'wandb': {'id': identity, 'url': run['url']}},
                trials=[trials[number] for number in sorted(trials)], directions=directions,
                sources=[source], snapshot_conflict=False, wandb_export=True, wandb_url=run['url'],
                dataset=dataset, dataset_evidence=evidence)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            index.issues.append({'source': source, 'issue': str(exc)})
            continue
        archived_ids.add(identity)
        yield study


@lru_cache(maxsize=1)
def archive_index(root):
    index = index_collection(root)
    manifests = {}
    archive = index.ROOT / 'runs/20261117-143416'
    paths = sorted([*archive.glob('*/*/workloads/*/manifest.json'), *archive.glob('*/*/*-workload.json')])
    for path in paths:
        try:
            data = read_metadata(path)
            relative = path.relative_to(index.ROOT)
            if path.name == 'manifest.json':
                manifests[relative] = {key: data.get(key) for key in ('dataset_id', 'task', 'role')}
            elif data.get('sha256') and isinstance(data.get('workload'), dict):
                manifests[(relative.parent, data['sha256'])] = data['workload']
        except (OSError, ValueError) as exc:
            index.issues.append({'source': str(path.relative_to(index.ROOT)), 'issue': type(exc).__name__})

    local_logs = {path.stem.removeprefix('run-') for path in archive.rglob('*.wandb')}
    for study in exported_studies(index, archive):
        index.raw_studies.append(study)
        index.unique_studies.append(dict(study, copies=[study]))
        index.folder_rows.append({'folder': study['folder'], 'collection': study['collection'],
                                  'original_run': study['original_run'], 'databases': 0})
    for number, study in enumerate(index.unique_studies, 1):
        if study.get('wandb_export'):
            dataset, evidence = study['dataset'], study['dataset_evidence']
        else:
            dataset, evidence = classify_dataset(study, manifests)
        variant, variant_issue = classify_variant(study)
        base = study['model'].split('@', 1)[0].rsplit('/', 1)[-1]
        if base.casefold() == 'qwen3-8b':
            base = 'Qwen3-8B'
        label = base if variant == 'Base' else f'{base} {variant}'
        run_id = wandb_run_id(study)
        study.update(dataset=dataset, dataset_evidence=evidence, variant=variant, variant_issue=variant_issue,
                     display_name=f'Study {number:04d}', section=dataset, model_label=label,
                     wandb_id=run_id, local_wandb=run_id in local_logs)

    # Snapshot keys describe contents. W&B run IDs identify the underlying studies.
    by_run = defaultdict(list)
    for study in index.unique_studies:
        identity = ('wandb', study['wandb_id']) if study['wandb_id'] else ('snapshot', study['key'])
        by_run[identity].append(study)
    index.unique_studies = [
        max(studies, key=lambda study: (
            study['dataset'] is not None, not study['mismatch'],
            sum(trial['state'] in {'COMPLETE', 'FAIL', 'PRUNED'} for trial in study['trials']),
            len(study['trials']),
        ))
        for studies in by_run.values()
    ]
    return index


class DatasetScope:
    def __init__(self, dataset, *, pool_cohorts=False):
        self.dataset = dataset
        self.pool_cohorts = pool_cohorts
        self.workloads = defaultdict(dict)
        self.cohorts = defaultdict(dict)

    def eligible(self, index):
        return [r for r in index.unique_studies if r['dataset'] == self.dataset and passes_duration(r)]

    def select(self, index):
        unique = [dict(r, model=r['model_label']) for r in self.eligible(index)]
        keys = {r['key'] for r in unique}
        return [r for r in index.raw_studies if r['key'] in keys], unique

    def group(self, study, context):
        c = study['contract']
        e = c['environment']
        metric, = c['metrics']
        direction, = study['directions']
        base = (study['section'], study['model'], study['framework'], c['concurrency'])
        if self.pool_cohorts:
            return (*base, direction, metric)
        # Exact request and model identity survive even when labels and revisions are hidden.
        workload = canonical([
            study['copies'][0]['model'], c['workload'], e.get('requests_sha256'), e.get('evaluation_manifest'),
            e.get('model_revision'), e.get('tokenizer_revision'), e.get('draft_model_id'), e.get('draft_revision'),
            e.get('gpu_type'), e.get('gpu_count'), c.get('constrained'),
            c.get('ttft_limit_ms'), c.get('e2e_limit_ms'), direction,
        ])
        model_scope = (study['model'], c['concurrency'], metric)
        workload_number = self.workloads[model_scope].setdefault(workload, len(self.workloads[model_scope]) + 1)
        cohort = canonical([workload_number, study['vm'], context['unknown_vm_isolation'],
                            e.get('framework_version'), e.get('cuda_version'), e.get('driver_version'),
                            e.get('fixed_server'), e.get('speculative_decoding'), e.get('weight_artifact')])
        cohorts = self.cohorts[(*base, metric)]
        cohort_number = cohorts.setdefault(cohort, len(cohorts) + 1)
        return (*base, workload_number, cohort_number, direction, metric)

    def trial_columns(self, trial):
        attrs = trial['attrs']
        reuse = attrs.get('startup_reuse') or {}
        evaluation = attrs.get('dataset_v4') or {}
        quality = evaluation.get('quality') or {}
        row = {'Imported startup': 'Yes' if reuse else '', 'Source trial': reuse.get('source_trial')}
        if self.dataset in QUALITY:
            for key, label in QUALITY[self.dataset].items():
                value = quality.get(key)
                row[label] = round(value * 100, 2) if value is not None else None
            row['Capped'] = evaluation.get('truncated')
        return row


class DatasetReport(Report):
    def __init__(self, root, dataset, *, pool_cohorts=False):
        self.dataset = dataset
        self.pool_cohorts = pool_cohorts
        self.index = archive_index(Path(root).resolve())
        self.aliases = {r['key']: r['display_name'] for r in self.index.unique_studies}
        self.quality_columns = [*QUALITY[dataset].values(), 'Capped'] if dataset in QUALITY else []
        scope = DatasetScope(dataset, pool_cohorts=pool_cohorts)
        self.selected = scope.eligible(self.index)
        if self.selected:
            super().__init__(root, data=load_collection(root, index=self.index, scope=scope))

    def _model_tables(self):
        rankings, samplers = [], []
        groups = [self.trials.context.map(lambda c: c[-2]).rename('direction')]
        split_workloads = self.dataset == 'ShareGPT' and not self.pool_cohorts
        if split_workloads:
            groups.append(self.trials.context.map(lambda c: c[4]).rename('workload'))

        for keys, frame in self.trials.groupby(groups):
            direction = keys[0]
            top, summary = model_summary_tables(frame, direction=direction, result_columns=self.quality_columns)
            labels = {'direction': direction.lower()}
            if split_workloads:
                labels['workload'] = keys[1]
            rankings.append(top.assign(**labels))
            samplers.append(summary.assign(**labels))
        return pd.concat(rankings, ignore_index=True), pd.concat(samplers, ignore_index=True)

    def _present(self, frame):
        if self.quality_columns and {'rank', 'study_key', 'trial'} <= set(frame) and 'Capped' not in frame:
            keys = ['study_key', 'trial']
            frame = frame.merge(self.trials[[*keys, *self.quality_columns]], on=keys,
                                how='left', validate='many_to_one')
        if 'Capped' in frame:
            frame = frame.assign(Capped=frame['Capped'].astype('Int64'))
        frame = frame.drop(columns=[
            'key', 'contract', 'study', 'study_name', 'suffix', 'config', 'source', 'sources', 'attempt_id',
            'attempt_artifact', 'sampled_config', 'samples', 'request_errors', 'wandb_url',
            'name_source', 'name_evidence', 'wandb_id', 'vm_evidence',
        ], errors='ignore').copy()
        if 'study_key' in frame:
            frame['study_key'] = frame['study_key'].map(self.aliases)
            if 'display_name' in frame:
                frame = frame.drop(columns='study_key')
        frame = frame.rename(columns={'study_key': 'Study', 'display_name': 'Study'})
        for column in frame:
            if frame[column].dtype == 'object':
                frame[column] = frame[column].map(clean_label)
        return frame.astype(object).where(frame.notna(), '')

    def show_model_summary(self, section, model):
        studies = [r for r in self.selected if r['model_label'] == model]
        counts = Counter(t['state'] for r in studies for t in r['trials'])
        table(pd.DataFrame([{'Studies': len(studies), 'Trials': sum(counts.values()), **dict(sorted(counts.items()))}]))
        workload_columns = ['workload'] if self.dataset == 'ShareGPT' and not self.pool_cohorts else []
        group_label = 'workload, concurrency and objective' if workload_columns else 'concurrency and objective'
        for title, frame, columns in [
            (f'Top five study results per {group_label}', self.model_rankings,
             ['rank', 'objective', 'unit', 'framework', 'sampler', 'display_name', 'trial']),
            ('Samplers ranked by best study result', self.model_samplers,
             ['sampler', 'runs', 'runs_with_result', 'best_result', 'unit', 'framework', 'display_name']),
        ]:
            selected = frame.loc[frame.section.eq(section) & frame.base_model.eq(model),
                                 ['concurrency', *workload_columns, 'metric', 'direction', *columns, *self.quality_columns]].copy()
            selected['metric'] = selected['metric'].map(metric_label)
            selected = selected.sort_values(['concurrency', 'metric', *workload_columns], kind='stable')
            display(Markdown(f'**{title}**'))
            with pd.option_context('display.max_rows', None):
                table(self._present(selected))

    def show_objective(self, selection):
        if not hasattr(self, 'runs'):
            return
        groups = sorted(context for context in set(self.runs.context)
                        if (*context[:4], *context[-2:]) == selection)
        for group in groups:
            if not self.pool_cohorts:
                runs = self.runs[self.runs.context.map(lambda context: context == group)]
                vm = clean_label(runs.vm.iloc[0])
                heading(6, f'Workload {group[4]} · Cohort {group[5]} · {vm}')
            super().show_objective(group)

    def show_study_table(self, group):
        trials = group_rows(self.trials, group)
        studies = trials.groupby('study_key').agg(
            sampler=('sampler', 'first'), seed=('seed', 'first'),
            trials=('trial', 'size'), eligible_completed=('candidate', 'sum'),
        ).reset_index()
        table(self._present(studies).sort_values('Study'))

    def show_importance_table(self, group, name):
        frame = group_rows(getattr(self, name), group).drop(columns='context')
        if frame.empty:
            table(frame)
            return
        studies = self.runs.set_index('key')[['wandb_id', 'sampler', 'seed']].rename(columns={
            'wandb_id': 'W&B run ID', 'sampler': 'Sampler', 'seed': 'Seed',
        })
        rows = frame.join(studies, on='study_key', validate='many_to_one')
        columns = ['study_key', *studies.columns]
        rows = rows[[*columns, *[column for column in frame if column != 'study_key']]]
        with pd.option_context('display.max_rows', None):
            table(self._present(rows).sort_values('Study', kind='stable'))

    def show_details(self, group):
        if self.pool_cohorts:
            display(Markdown('**Studies in this objective**'))
            self.show_study_table(group)
        for label, name in [
            ('fANOVA and PED-ANOVA status and skip reasons', 'importance_reasons'),
            ('fANOVA and PED-ANOVA estimates', 'importance_pairs'),
        ]:
            display(Markdown(f'**{label}**'))
            self.show_group_table(group, name)

    def show_audit(self, include_heading=True):
        if include_heading:
            heading(2, 'Audit and provenance')
        coverage = Counter((r['model_label'], r['dataset_evidence']) for r in self.selected)
        table(pd.DataFrame([{'Model variant': model, 'Dataset evidence': evidence, 'Studies': count}
                            for (model, evidence), count in sorted(coverage.items())]))
        selected_keys = {r['key'] for r in self.selected}
        selected_ids = [r['wandb_id'] for r in self.selected if r['wandb_id']]
        assert len(selected_ids) == len(set(selected_ids))
        assert all(passes_duration(r) for r in self.selected)
        exports = sum(bool(r.get('wandb_export')) for r in self.selected)
        display(Markdown(f'{len(self.selected)} unique study snapshots, including {exports} W&B exports. '
                         f'{sum(not r["local_wandb"] for r in self.selected)} lack a local W&B log.'))
        skipped = sum(r['dataset'] == self.dataset and not passes_duration(r)
                      for r in self.index.unique_studies)
        if skipped:
            display(Markdown(f'{skipped} new studies lacked evidence of a runtime greater than 7 seconds.'))
        unresolved = [
            {'Study': r['display_name'], 'Model': r['model_label'],
             'Issue': r['variant_issue'] or r['dataset_evidence']}
            for r in self.index.unique_studies
            if r['dataset'] is None or (r['dataset'] == self.dataset and r['variant_issue'])
        ]
        exclusions = [{'Study': r['display_name'], 'Model': r['model'], 'Issue': ', '.join(r['exclusions'])}
                      for r in self.data.excluded] if hasattr(self, 'data') else []
        display(Markdown('**Unresolved metadata and analysis exclusions**'))
        table(pd.DataFrame([*unresolved, *exclusions]))
        if hasattr(self, 'data'):
            assert set(r['dataset'] for r in self.data.main_studies) == {self.dataset}
            assert set(self.data.unique_attempts.study_key.dropna()) <= selected_keys
            issues = self.data.issues
        else:
            issues = self.index.issues
        if issues:
            display(Markdown('**Archive read and linkage issues**'))
            table(pd.DataFrame(Counter(issue['issue'] for issue in issues).most_common(),
                               columns=['Issue', 'Count']))


def clean_label(value):
    if isinstance(value, dict):
        return {k: clean_label(v) for k, v in value.items()
                if not re.search(r'revision|sha256|commit|artifact|fingerprint', k, re.I)}
    if isinstance(value, (list, tuple)):
        return [clean_label(v) for v in value]
    if isinstance(value, str):
        return re.sub(r'(?i)[0-9a-f]{16,}', '[identifier]', value)
    return value


def metric_label(metric):
    return objective_heading(metric).split(' (', 1)[0]
