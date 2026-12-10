#!/usr/bin/env python3
"""Build a provenance-preserving Confiron SQLite catalog from saved Optuna runs.

Uses only the Python standard library. Source databases are opened read-only.
Rebuilds the destination atomically so repeated imports cannot accumulate rows.
"""
import argparse
import hashlib
import html
import json
import math
import os
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE import_metadata(key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
CREATE TABLE campaigns(campaign_id TEXT PRIMARY KEY, name TEXT NOT NULL, config_json TEXT);
CREATE TABLE sources(source_id TEXT PRIMARY KEY, path TEXT UNIQUE NOT NULL, campaign_id TEXT REFERENCES campaigns, status TEXT NOT NULL);
CREATE TABLE workloads(workload_id TEXT PRIMARY KEY, dataset TEXT, manifest_hash TEXT, metadata_json TEXT NOT NULL);
CREATE TABLE runs(run_id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL REFERENCES campaigns, study_name TEXT NOT NULL, framework TEXT, model TEXT, dataset TEXT, sampler TEXT, seed INTEGER, concurrency INTEGER, phase TEXT, target TEXT, started_at TEXT, contract_json TEXT NOT NULL);
CREATE TABLE run_sources(run_id TEXT NOT NULL REFERENCES runs, source_id TEXT NOT NULL REFERENCES sources, source_study_id INTEGER NOT NULL, PRIMARY KEY(run_id,source_id));
CREATE TABLE configurations(configuration_id TEXT PRIMARY KEY, sampled_parameters_json TEXT NOT NULL, effective_parameters_json TEXT, fixed_server_json TEXT);
CREATE TABLE trials(trial_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, configuration_id TEXT REFERENCES configurations, workload_id TEXT REFERENCES workloads, number INTEGER NOT NULL, status TEXT NOT NULL, started_at TEXT, completed_at TEXT, objective_values_json TEXT NOT NULL, attributes_json TEXT NOT NULL, UNIQUE(run_id,number));
CREATE TABLE trial_sources(trial_id TEXT NOT NULL REFERENCES trials, source_id TEXT NOT NULL REFERENCES sources, source_trial_id INTEGER NOT NULL, attributes_json TEXT NOT NULL, PRIMARY KEY(trial_id,source_id));
CREATE TABLE attempts(attempt_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, trial_id TEXT REFERENCES trials, native_attempt_id TEXT, status TEXT, started_at TEXT, finished_at TEXT, execution_json TEXT NOT NULL);
CREATE TABLE errors(error_id TEXT PRIMARY KEY, trial_id TEXT REFERENCES trials, attempt_id TEXT REFERENCES attempts, category TEXT NOT NULL, message TEXT NOT NULL);
CREATE TABLE evaluations(evaluation_id TEXT PRIMARY KEY, trial_id TEXT REFERENCES trials, attempt_id TEXT REFERENCES attempts, source_id TEXT NOT NULL REFERENCES sources, source_path TEXT NOT NULL, source_line INTEGER, scorer_version TEXT, evaluation_json TEXT NOT NULL);
CREATE TABLE artifacts(artifact_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources, run_id TEXT REFERENCES runs, trial_id TEXT REFERENCES trials, attempt_id TEXT REFERENCES attempts, kind TEXT NOT NULL, path TEXT NOT NULL, source_line INTEGER);
CREATE TABLE metrics(trial_id TEXT NOT NULL REFERENCES trials, name TEXT NOT NULL, value REAL NOT NULL, unit TEXT, PRIMARY KEY(trial_id,name));
CREATE TABLE exclusions(source_id TEXT NOT NULL REFERENCES sources, study_name TEXT NOT NULL, dataset TEXT, started_at TEXT, reason TEXT NOT NULL, trial_count INTEGER NOT NULL, PRIMARY KEY(source_id,study_name));
CREATE TABLE import_issues(issue_id TEXT PRIMARY KEY, source_path TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
CREATE INDEX runs_dataset ON runs(dataset,started_at);
CREATE INDEX trials_status ON trials(status);
CREATE INDEX attempts_trial ON attempts(trial_id);
CREATE INDEX artifacts_run ON artifacts(run_id);
CREATE VIEW trial_summary AS SELECT r.study_name,r.framework,r.model,r.dataset,r.sampler,r.seed,r.concurrency,r.phase,r.target,t.* FROM trials t JOIN runs r USING(run_id);
"""


def clean(value):
    """Keep structured metadata, leaving generated response bodies in artifacts."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k not in {
            'generated_texts', 'reasoning_texts', 'output_texts', 'responses',
            'examples', 'requests', 'prompt', 'messages',
        }}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite': str(value)}
    return value


def dump(value):
    return json.dumps(clean(value), sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def uid(*values):
    return hashlib.sha256(dump(values).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def attrs(db, table, id_column):
    result = defaultdict(dict)
    for row in db.execute(f'SELECT {id_column},key,value_json FROM {table}'):
        result[row[0]][row[1]] = json.loads(row[2])
    return result


def decode_param(value, distribution):
    d = json.loads(distribution)
    if 'Categorical' in d.get('name', ''):
        return d['attributes']['choices'][int(value)]
    if 'Int' in d.get('name', ''):
        return int(value)
    return value


def dataset_label(manifest, contract, campaign):
    # Content is authoritative; paths are only an explicitly flagged fallback.
    identity = ' '.join(str(manifest.get(k, '')) for k in ('task','dataset_id','source_format'))
    if 'gpqa' in identity.lower():
        return 'gpqa', 'manifest'
    if 'humaneval' in identity.lower():
        return 'humaneval', 'manifest'
    if identity.strip():
        return manifest.get('dataset_id') or manifest.get('task') or identity, 'manifest'
    workload = contract.get('workload', {})
    name = workload.get('dataset_name', '')
    if 'gpqa' in name.lower():
        return 'gpqa', 'contract'
    if 'humaneval' in name.lower():
        return 'humaneval', 'contract'
    if 'gpqa' in campaign.lower():
        return 'gpqa', 'directory_fallback'
    if 'humaneval' in campaign.lower():
        return 'humaneval', 'directory_fallback'
    if name and name != 'frozen_chat_v4':
        return name, 'contract'
    return None, 'unknown'


def exclude_reason(dataset, started, cutoff):
    if dataset != 'gpqa':
        return None
    if not started:
        return 'gpqa_missing_recorded_start'
    # Optuna timestamps in these snapshots are naive: compare recorded calendar
    # dates without inventing a timezone conversion.
    try:
        day = datetime.fromisoformat(started).date().isoformat()
    except ValueError:
        return 'gpqa_invalid_recorded_start'
    return 'gpqa_before_cutoff' if day < cutoff else None


class Importer:
    def __init__(self, db, cutoff):
        self.db, self.cutoff = db, cutoff
        self.stats = Counter()

    def put(self, table, **row):
        keys = ','.join(row)
        self.db.execute(f'INSERT OR IGNORE INTO {table}({keys}) VALUES ({",".join("?" for _ in row)})', tuple(row.values()))

    def issue(self, path, kind, detail):
        self.put('import_issues', issue_id=uid(str(path),kind,detail), source_path=str(path),kind=kind,detail=detail)

    def artifact(self, source, path, kind, run=None, trial=None, attempt=None, line=None):
        self.put('artifacts', artifact_id=uid(source,str(path),line,run,trial,attempt), source_id=source, path=str(path), kind=kind,run_id=run,trial_id=trial,attempt_id=attempt,source_line=line)

    def execution(self, run, trial, record, source, path):
        if not record:
            return None
        native = record.get('attempt_id')
        aid = uid(run,native) if native else uid(run,trial,record)
        prior = self.db.execute('SELECT trial_id FROM attempts WHERE attempt_id=?',(aid,)).fetchone()
        if prior and prior[0] and trial and prior[0] != trial:
            self.issue(path,'attempt_trial_conflict',native or aid)
            trial = None
        self.put('attempts',attempt_id=aid,run_id=run,trial_id=trial,native_attempt_id=native,status=record.get('status'),started_at=record.get('started_at'),finished_at=record.get('finished_at'),execution_json=dump(record))
        if trial:
            self.db.execute('UPDATE attempts SET trial_id=COALESCE(trial_id,?) WHERE attempt_id=?',(trial,aid))
        for key in ['error','startup_error','cleanup_error','original_error']:
            if record.get(key):
                self.put('errors',error_id=uid(aid,key,record[key]),trial_id=trial,attempt_id=aid,category=key,message=str(record[key]))
        self.artifact(source,path,'execution',run,trial,aid)
        return aid

    def evaluation(self, run, trial, aid, record, source, path, line=None):
        self.put('evaluations',evaluation_id=uid(source,str(path),line,trial,record),trial_id=trial,attempt_id=aid,source_id=source,source_path=str(path),source_line=line,scorer_version=(record.get('evaluation') or {}).get('version'),evaluation_json=dump(record))
        self.artifact(source,path,'evaluation',run,trial,aid,line)

    def import_database(self, path):
        source = uid(str(path))
        self.stats['source_databases'] += 1
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as src:
            src.row_factory = sqlite3.Row
            src.execute('BEGIN')
            config = {}
            cfg = path.parent/'config.json'
            if cfg.exists():
                try:
                    config = read_json(cfg)
                except (ValueError,OSError) as exc:
                    self.issue(cfg,'invalid_config',str(exc))
            # Preserve logical campaign labels across __model-* archive renames.
            campaign_name = path.parent.name.split('__model-')[0]
            campaign = uid(campaign_name,config)
            self.put('campaigns',campaign_id=campaign,name=campaign_name,config_json=dump(config))
            self.put('sources',source_id=source,path=str(path),campaign_id=campaign,status='read')
            sa = attrs(src,'study_user_attributes','study_id')
            ta = attrs(src,'trial_user_attributes','trial_id')
            trial_rows = defaultdict(list)
            for row in src.execute('SELECT * FROM trials ORDER BY number,trial_id'):
                trial_rows[row['study_id']].append(dict(row))
            params = defaultdict(dict)
            for row in src.execute('SELECT trial_id,param_name,param_value,distribution_json FROM trial_params'):
                params[row[0]][row[1]] = decode_param(row[2],row[3])
            values = defaultdict(list)
            for row in src.execute('SELECT trial_id,objective,value,value_type FROM trial_values ORDER BY objective'):
                values[row[0]].append(dict(objective=row[1],value=row[2],value_type=row[3]))
            # Only manifests referenced by a contract identify that study's dataset.
            manifests = {}
            accepted = {}
            for study in src.execute('SELECT * FROM studies ORDER BY study_id'):
                sid,name = study['study_id'],study['study_name']
                contract = sa[sid].get('contract',{})
                env = contract.get('environment',{})
                mh = env.get('evaluation_manifest')
                manifest = {}
                if mh:
                    mf = path.parent/'workloads'/str(mh)/'manifest.json'
                    if mf.exists():
                        try:
                            manifest = manifests.setdefault(mh,read_json(mf))
                        except (ValueError,OSError) as exc:
                            self.issue(mf,'invalid_manifest',str(exc))
                # Old contracts sometimes only retain a phase/concurrency hash.
                if not mh:
                    mh = env.get('dataset_v4',{}).get('training',{}).get(f"{contract.get('phase')}:{contract.get('concurrency')}")
                    mf = path.parent/'workloads'/str(mh)/'manifest.json'
                    if mh and mf.exists():
                        manifest = read_json(mf)
                dataset,basis = dataset_label(manifest,contract,str(path.parent))
                trials = trial_rows[sid]
                starts = [t['datetime_start'] for t in trials if t['datetime_start']]
                start = min(starts) if starts else None
                self.stats['source_studies'] += 1
                self.stats['source_trials'] += len(trials)
                reason = exclude_reason(dataset,start,self.cutoff)
                if dataset is None and env.get('dataset_v4'):
                    # Unidentified frozen workloads cannot safely pass a GPQA-only filter.
                    reason = 'unidentified_frozen_dataset'
                if reason:
                    self.put('exclusions',source_id=source,study_name=name,dataset=dataset,started_at=start,reason=reason,trial_count=len(trials))
                    self.stats['excluded_source_studies'] += 1
                    self.stats['excluded_source_trials'] += len(trials)
                    continue
                if basis in {'directory_fallback','unknown'}:
                    self.issue(path,'dataset_'+basis,name)
                if not contract:
                    self.issue(path,'missing_contract',name)
                # Shared first trial timestamps distinguish copies from independent reruns.
                # With no timestamp there is insufficient evidence to merge across sources.
                run = uid(campaign,name,contract,start or source)
                self.put('runs',run_id=run,campaign_id=campaign,study_name=name,framework=contract.get('framework'),model=contract.get('target_model'),dataset=dataset,sampler=contract.get('sampler'),seed=contract.get('sampler_settings',{}).get('seed'),concurrency=contract.get('concurrency'),phase=contract.get('phase'),target=contract.get('target'),started_at=start,contract_json=dump(contract))
                self.put('run_sources',run_id=run,source_id=source,source_study_id=sid)
                wid = uid(mh or contract.get('workload'),dataset,manifest)
                self.put('workloads',workload_id=wid,dataset=dataset,manifest_hash=mh,metadata_json=dump(manifest or contract.get('workload',{})))
                if manifest:
                    self.artifact(source,path.parent/'workloads'/str(mh)/'manifest.json','workload_manifest',run)
                by_native,by_number = {},{}
                for t in trials:
                    self.stats['included_source_trials'] += 1
                    tid = uid(run,t['number'])
                    a = ta[t['trial_id']]
                    conf = uid(params[t['trial_id']],a.get('config'),env.get('fixed_server'))
                    self.put('configurations',configuration_id=conf,sampled_parameters_json=dump(params[t['trial_id']]),effective_parameters_json=dump(a.get('config')) if 'config' in a else None,fixed_server_json=dump(env.get('fixed_server')) if 'fixed_server' in env else None)
                    old = self.db.execute('SELECT status,objective_values_json,configuration_id FROM trials WHERE trial_id=?',(tid,)).fetchone()
                    signature = (t['state'],dump(values[t['trial_id']]),conf)
                    if old and tuple(old) != signature:
                        self.issue(path,'duplicate_trial_conflict',f'{name} trial {t["number"]}; source variant retained in trial_sources')
                    self.put('trials',trial_id=tid,run_id=run,configuration_id=conf,workload_id=wid,number=t['number'],status=t['state'],started_at=t['datetime_start'],completed_at=t['datetime_complete'],objective_values_json=dump(values[t['trial_id']]),attributes_json=dump(a))
                    # Source variants preserve objective/state/config alongside attributes.
                    variant = dict(attributes=a,state=t['state'],values=values[t['trial_id']],sampled_parameters=params[t['trial_id']])
                    self.put('trial_sources',trial_id=tid,source_id=source,source_trial_id=t['trial_id'],attributes_json=dump(variant))
                    by_number[t['number']] = tid
                    measurement = a.get('measurement',{})
                    execution = a.get('execution') or measurement.get('execution')
                    aid = self.execution(run,tid,execution,source,path)
                    if execution and execution.get('attempt_id'):
                        by_native[execution['attempt_id']] = tid
                    for key,value in measurement.items():
                        if type(value) in (int,float) and math.isfinite(value):
                            unit = 'ms' if key.endswith('_ms') else 'seconds' if key.endswith('_seconds') else None
                            self.put('metrics',trial_id=tid,name=key,value=value,unit=unit)
                    if a.get('failure_reason'):
                        self.put('errors',error_id=uid(tid,'failure_reason',a['failure_reason']),trial_id=tid,attempt_id=aid,category='failure_reason',message=str(a['failure_reason']))
                    if a.get('dataset_v4'):
                        self.evaluation(run,tid,aid,a['dataset_v4'],source,path)
                    self.artifact(source,path,'optuna_trial',run,tid)
                accepted[name] = (run,by_native,by_number)
            self.import_sidecars(path.parent,source,accepted)
            self.db.commit()

    def import_sidecars(self, directory, source, accepted):
        # Study filenames carry an exact study-name prefix; never infer the engine
        # or dataset from a campaign directory label.
        def match(filename):
            matches = [name for name in accepted if filename.startswith(name+'-') or filename==name+'.json']
            return max(matches,key=len) if matches else None
        for entry in sorted(directory.iterdir()):
            if entry.name in {'config.json','environment.json'}:
                self.artifact(source,entry,'campaign_metadata')
            name = match(entry.name)
            if not name:
                continue
            run,by_native,by_number = accepted[name]
            if entry.is_dir() and entry.name.endswith('-attempts'):
                for execution_file in sorted(entry.glob('*/execution.json')):
                    try:
                        record = read_json(execution_file)
                        tid = by_native.get(record.get('attempt_id'))
                        if tid is None and record.get('trial_number') is not None:
                            tid = by_number.get(record['trial_number'])
                        aid = self.execution(run,tid,record,source,execution_file)
                        if tid is None:
                            self.issue(execution_file,'unlinked_attempt','No explicit trial/attempt identity match')
                        for child in execution_file.parent.iterdir():
                            if child.is_file() and child != execution_file:
                                self.artifact(source,child,'attempt_file',run,tid,aid)
                    except (ValueError,OSError) as exc:
                        self.issue(execution_file,'invalid_execution',str(exc))
            elif entry.is_file():
                self.artifact(source,entry,'quality_jsonl' if '.quality.' in entry.name else 'study_artifact',run)
                if entry.name.endswith('.quality.jsonl'):
                    try:
                        with entry.open() as stream:
                            for line_no,line in enumerate(stream,1):
                                if not line.strip():
                                    continue
                                try:
                                    record = json.loads(line)
                                except ValueError as exc:
                                    self.issue(entry,'invalid_quality_line',f'{line_no}: {exc}')
                                    continue
                                native = record.get('attempt')
                                tid = by_native.get(native)
                                aid = uid(run,native) if native else None
                                if aid and not self.db.execute('SELECT 1 FROM attempts WHERE attempt_id=?',(aid,)).fetchone():
                                    execution = record.get('measurement',{}).get('execution') or record.get('execution')
                                    aid = self.execution(run,tid,execution,source,entry) if execution else None
                                self.evaluation(run,tid,aid,record.get('evaluation',{}),source,entry,line_no)
                                if tid is None:
                                    self.issue(entry,'unlinked_evaluation',f'line {line_no}; native attempt {native}')
                    except OSError as exc:
                        self.issue(entry,'unreadable_quality',str(exc))


def build(roots,output,cutoff):
    datetime.strptime(cutoff,'%Y-%m-%d')
    roots = [Path(p).resolve() for p in roots]
    for root in roots:
        if not root.is_dir():
            raise ValueError(f'Missing source root: {root}')
    output = Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    if any(output.is_relative_to(r) for r in roots):
        raise ValueError('Output must be outside source run trees')
    import tempfile
    with tempfile.NamedTemporaryFile(prefix=output.stem+'-',suffix='.tmp.sqlite',dir=output.parent,delete=False) as f:
        temp = Path(f.name)
    try:
        db = sqlite3.connect(temp)
        db.executescript(SCHEMA)
        importer = Importer(db,cutoff)
        importer.put('import_metadata',key='policy',value_json=dump(dict(roots=[str(r) for r in roots],gpqa_started_on_or_after=cutoff,date_basis='earliest recorded trial start per study; recorded calendar date',generated_responses='external file references',duplicate_policy='same campaign/config, study contract and first start; variants retained')))
        paths = sorted({p.resolve() for root in roots for p in root.glob('**/studies.sqlite3')})
        for index,path in enumerate(paths,1):
            importer.import_database(path)
            if index%25==0 or index==len(paths):
                print(f'Imported {index}/{len(paths)} source databases',flush=True)
        checks = db.execute('PRAGMA integrity_check').fetchall()
        foreign_keys = db.execute('PRAGMA foreign_key_check').fetchall()
        if checks != [('ok',)] or foreign_keys:
            raise RuntimeError(f'Database validation failed: {checks}; {foreign_keys[:5]}')
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        counts = {t:db.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in tables}
        included = db.execute('SELECT count(*) FROM trial_sources').fetchone()[0]
        if included != importer.stats['included_source_trials']:
            raise RuntimeError('Source trial reconciliation failed')
        gpqa_bad = db.execute("SELECT count(*) FROM runs WHERE dataset='gpqa' AND (started_at IS NULL OR substr(started_at,1,10)<?)",(cutoff,)).fetchone()[0]
        if gpqa_bad:
            raise RuntimeError('GPQA cutoff validation failed')
        issues = dict(db.execute('SELECT kind,count(*) FROM import_issues GROUP BY kind'))
        exclusions = [dict(reason=r[0],studies=r[1],trials=r[2]) for r in db.execute('SELECT reason,count(*),sum(trial_count) FROM exclusions GROUP BY reason')]
        report = dict(database=str(output),policy=json.loads(db.execute("SELECT value_json FROM import_metadata WHERE key='policy'").fetchone()[0]),source_counts=dict(importer.stats),table_counts=counts,issues=issues,exclusions=exclusions,validation=dict(integrity='ok',foreign_key_violations=0,source_trial_reconciliation='ok',gpqa_cutoff_violations=0))
        db.commit()
        db.close()
        os.replace(temp,output)
        output.with_suffix('.import-report.json').write_text(json.dumps(report,indent=2)+'\n')
        output.with_suffix('.schema.sql').write_text(SCHEMA)
        report_html = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Confiron import report</title><style>body{font:15px/1.6 system-ui;max-width:1000px;margin:40px auto;padding:20px;color:#24324a}pre{background:#f3f5fa;padding:24px;white-space:pre-wrap;overflow-wrap:anywhere}h1{letter-spacing:-1px}</style><h1>Confiron import report</h1><p>Source files were read without modification. See import_issues and exclusions in the database for individual records.</p><pre>'+html.escape(json.dumps(report,indent=2))+'</pre></html>'
        output.with_suffix('.import-report.html').write_text(report_html)
        print(json.dumps(report,indent=2),flush=True)
        return report
    finally:
        if temp.exists():
            temp.unlink()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots',nargs='+',default=['runs/phase2','runs/20261117-143416'])
    parser.add_argument('--output',default='outputs/confiron.sqlite')
    parser.add_argument('--gpqa-since',default='2026-11-30')
    args=parser.parse_args()
    build(args.roots,args.output,args.gpqa_since)
