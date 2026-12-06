#!/usr/bin/env python3
"""Rescore downloaded Qwen4 GPQA trials without modifying original evidence.

Usage: ~/.venvs/venvm/bin/python tools/rescore_phase2_gpqa.py
Writes CSV/HTML tables per study plus an HTML index under runs/phase2/rescoring.
"""

import argparse
import csv
import html
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from watch_gpqa_rescored_vm import (
    FrozenManifest, SCORER_VERSION, match_record, read_jsonl, rescore,
    study_log,
)


COLUMNS = ['trial', 'bad_score', 'fixed_score', 'params', 'p95e2e_latency_ms']


def load_trials(campaign):
    with closing(sqlite3.connect(
        (campaign / 'studies.sqlite3').resolve().as_uri() + '?mode=ro', uri=True
    )) as db:
        studies = dict(db.execute('SELECT study_id, study_name FROM studies'))
        trials = {
            tid: dict(study=studies[sid], trial=number, state=state, attrs={})
            for tid, sid, number, state in db.execute(
                'SELECT trial_id, study_id, number, state FROM trials ORDER BY study_id, number'
            )
        }
        for tid, key, raw in db.execute(
            'SELECT trial_id, key, value_json FROM trial_user_attributes'
        ):
            trials[tid]['attrs'][key] = json.loads(raw)
    return list(trials.values())


def records_for_study(campaign, study):
    """Keep only scoring evidence in memory, dropping large token timing arrays."""
    paths = sorted(p for p in campaign.glob('*-measured.jsonl') if study_log(p, study))
    quality = {}
    for p in paths:
        qp = p.with_suffix('.quality.jsonl')
        if qp.exists():
            for record in read_jsonl(qp):
                if record.get('attempt'):
                    quality[record['attempt']] = record
    manifests, records = {}, {}
    for p in paths:
        for record in read_jsonl(p):
            metadata = record.get('metadata') or {}
            execution = metadata.get('execution') or {}
            attempt = execution.get('attempt_id')
            if not attempt:
                continue
            q = quality.get(attempt, {})
            signature = metadata.get('evaluation_manifest') or (q.get('evaluation') or {}).get('manifest')
            if signature and signature not in manifests:
                path = campaign / 'workloads' / signature
                manifests[signature] = FrozenManifest.load(path) if path.is_dir() else None
            values = record.get('results') or {}
            item = {
                'record': {'results': {k: values.get(k) for k in ['generated_texts', 'errors']}},
                'manifest': manifests.get(signature),
                'config': execution.get('sampled_config', q.get('config')),
                'latency': values.get('p95_e2e_latency_ms'),
                'old_accuracy': ((q.get('evaluation') or {}).get('quality') or {}).get('accuracy'),
            }
            if attempt in records and records[attempt] != item:
                raise ValueError(f'Conflicting evidence for attempt {attempt}')
            records[attempt] = item
    return records


def score_trial(trial, records):
    attrs = trial['attrs']
    measurement = attrs.get('measurement') or {}
    execution = attrs.get('execution') or measurement.get('execution') or {}
    link = {'trial/config': attrs.get('config')}
    if execution.get('attempt_id'):
        link['benchmark/execution/attempt_id'] = execution['attempt_id']
    item, reason = match_record(link, records)
    fixed, parsed, detail = rescore(item) if item else (None, None, reason)
    old = ((attrs.get('dataset_v4') or {}).get('quality') or {}).get('accuracy')
    if old is None and item:
        old = item['old_accuracy']
    latency = measurement.get('p95_e2e_latency_ms')
    if latency is None and item:
        latency = item['latency']
    return {
        'trial': trial['trial'], 'bad_score': old, 'fixed_score': fixed,
        'params': attrs.get('config'), 'p95e2e_latency_ms': latency,
        'state': trial['state'], 'note': detail, 'parsed': parsed,
        'attempt_id': execution.get('attempt_id'),
    }


def table_html(rows):
    def cell(row, key):
        value = row[key]
        if value is None:
            text = '—'
        elif key == 'params':
            text = json.dumps(value, sort_keys=True)
        elif isinstance(value, float):
            text = f'{value:.6f}'
        else:
            text = str(value)
        return f'<td title="{html.escape(row["state"] + ": " + row["note"], quote=True)}">{html.escape(text)}</td>'
    return '<table><thead><tr>' + ''.join(f'<th>{k}</th>' for k in COLUMNS) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(cell(row, key) for key in COLUMNS) + '</tr>' for row in rows
    ) + '</tbody></table>'


def page(title, body):
    return ('<!doctype html><meta charset="utf-8"><title>' + html.escape(title)
            + '</title><style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse;width:100%}'
            'td,th{border:1px solid #ccc;padding:8px;text-align:left;vertical-align:top}'
            'th{position:sticky;top:0;background:#eee}td:nth-child(4){min-width:400px;overflow-wrap:anywhere}'
            '</style><h1>' + html.escape(title) + '</h1>' + body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'runs/phase2')
    args = parser.parse_args()
    output = args.root / 'rescoring'
    output.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).isoformat()
    index, audit, totals = [], [], Counter()
    campaigns = sorted(p.parent for p in args.root.glob('phase1_*/*qwen4*/studies.sqlite3'))
    for campaign in campaigns:
        trials = load_trials(campaign)
        gpqa_studies = {t['study'] for t in trials if (t['attrs'].get('dataset_v4') or {}).get('task') == 'gpqa_diamond'}
        # Also report studies that failed before writing any dataset_v4 attribute.
        tasks = {json.loads(p.read_text()).get('task') for p in campaign.glob('workloads/*/manifest.json')}
        if tasks == {'gpqa_diamond'}:
            gpqa_studies = {t['study'] for t in trials}
        if not gpqa_studies:
            continue
        dest = output / campaign.parent.name / campaign.name
        dest.mkdir(parents=True, exist_ok=True)
        totals['campaigns'] += 1
        for study in sorted(gpqa_studies):
            records = records_for_study(campaign, study)
            rows = [score_trial(t, records) for t in trials if t['study'] == study]
            with (dest / (study + '.csv')).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows({k: json.dumps(r[k], sort_keys=True) if k == 'params' and r[k] is not None else r[k] for k in COLUMNS} for r in rows)
            scored = sum(r['fixed_score'] is not None for r in rows)
            changed = sum(r['fixed_score'] is not None and r['bad_score'] is not None and abs(r['fixed_score'] - r['bad_score']) > 1e-12 for r in rows)
            unavailable = Counter(r['note'] for r in rows if r['fixed_score'] is None)
            title = f'{campaign.parent.name} / {campaign.name} / {study}'
            info = (f'<p>Scorer: {html.escape(SCORER_VERSION)}. Scores are fractions from 0 to 1; latency is milliseconds. '
                    f'{scored}/{len(rows)} trials rescored; {changed} scores changed. '
                    'Unavailable values are shown as —. Hover a cell for trial state and scoring details.</p>'
                    f'<p>Unavailable: {html.escape(json.dumps(unavailable))}</p><p>Generated: {generated}</p>')
            (dest / (study + '.html')).write_text(page(title, info + table_html(rows)))
            relative = (dest / (study + '.html')).relative_to(output)
            index.append(f'<li><a href="{quote(str(relative))}">{html.escape(title)}</a>: {scored}/{len(rows)} rescored; {changed} changed</li>')
            audit.append(dict(campaign=str(campaign.relative_to(args.root)), study=study, rows=rows))
            totals.update(studies=1, trials=len(rows), rescored=scored, changed=changed)
            print(f'{campaign.parent.name}/{campaign.name}/{study}: {scored}/{len(rows)} rescored', flush=True)
    (output / 'audit.json').write_text(json.dumps(dict(generated=generated, scorer=SCORER_VERSION, totals=dict(totals), runs=audit), indent=2) + '\n')
    (output / 'index.html').write_text(page('Phase 2 Qwen4 GPQA rescoring', f'<p>{html.escape(json.dumps(dict(totals)))}</p><p>Original files and databases are unchanged. Each fetched VM copy is reported separately.</p><ul>' + ''.join(index) + '</ul>'))
    print(json.dumps(dict(totals)))
    print(output / 'index.html')


if __name__ == '__main__':
    main()
