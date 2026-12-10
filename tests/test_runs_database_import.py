"""Importer acceptance checks with small, real SQLite source databases."""
import importlib.util
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('runs_import', Path(__file__).resolve().parents[1]/'tools/import_runs_database.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_source(root, label, dataset, started):
    campaign = root/'engine'/label
    campaign.mkdir(parents=True)
    db = sqlite3.connect(campaign/'studies.sqlite3')
    db.executescript('''
    CREATE TABLE studies(study_id INTEGER,study_name TEXT);
    CREATE TABLE trials(trial_id INTEGER,study_id INTEGER,number INTEGER,state TEXT,datetime_start TEXT,datetime_complete TEXT);
    CREATE TABLE study_user_attributes(study_id INTEGER,key TEXT,value_json TEXT);
    CREATE TABLE trial_user_attributes(trial_id INTEGER,key TEXT,value_json TEXT);
    CREATE TABLE trial_params(trial_id INTEGER,param_name TEXT,param_value FLOAT,distribution_json TEXT);
    CREATE TABLE trial_values(trial_id INTEGER,objective INTEGER,value FLOAT,value_type TEXT);
    INSERT INTO studies VALUES(1,'B-vllm-c8-e2e-tpe-nop-s11');
    ''')
    contract = dict(environment=dict(evaluation_manifest='manifest'),framework='vllm',target_model='model',sampler='tpe',sampler_settings=dict(seed=11),concurrency=8,phase='B',target='e2e',workload={})
    db.execute('INSERT INTO study_user_attributes VALUES(1,?,?)',('contract',json.dumps(contract)))
    db.execute('INSERT INTO trials VALUES(1,1,0,?,?,?)',('COMPLETE',started,started))
    measurement = dict(p95_e2e_latency_ms=100,generated_texts=['response body'])
    for key,value in [('measurement',measurement),('config',dict(enabled=False))]:
        db.execute('INSERT INTO trial_user_attributes VALUES(1,?,?)',(key,json.dumps(value)))
    distribution = dict(name='CategoricalDistribution',attributes=dict(choices=[True,False]))
    db.execute('INSERT INTO trial_params VALUES(1,?,?,?)',('enabled',1,json.dumps(distribution)))
    db.execute("INSERT INTO trial_values VALUES(1,0,100,'FINITE')")
    db.commit();db.close()
    manifest = campaign/'workloads'/'manifest'
    manifest.mkdir(parents=True)
    (manifest/'manifest.json').write_text(json.dumps(dict(task=dataset,dataset_id=dataset)))
    return campaign/'studies.sqlite3'


class RunsImportTests(unittest.TestCase):
    def test_cutoff_duplicates_response_references_and_repeat_build(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);a=base/'a';b=base/'b';b.mkdir()
            old=make_source(a,'old-gpqa','gpqa_diamond','2026-11-29 23:59:59')
            recent=make_source(a,'new-gpqa','gpqa_diamond','2026-11-30 00:00:00')
            other=make_source(a,'old-humaneval','humaneval','2026-11-01 12:00:00')
            missing=make_source(a,'undated-gpqa','gpqa_diamond',None)
            shutil.copytree(recent.parent,b/'engine'/recent.parent.name)
            original={p:p.read_bytes() for p in [old,recent,other,missing]}
            output=base/'output'/'confiron.sqlite'
            reports=[module.build([a,b],output,'2026-11-30') for _ in range(2)]
            self.assertEqual(reports[0]['table_counts'],reports[1]['table_counts'])
            with sqlite3.connect(output) as db:
                self.assertEqual(db.execute('SELECT dataset,count(*) FROM runs GROUP BY dataset ORDER BY dataset').fetchall(),[('gpqa',1),('humaneval',1)])
                self.assertEqual(db.execute('SELECT count(*) FROM trials').fetchone()[0],2)
                self.assertEqual(db.execute('SELECT count(*) FROM trial_sources').fetchone()[0],3)
                self.assertEqual(db.execute('SELECT count(*) FROM exclusions').fetchone()[0],2)
                sample=json.loads(db.execute('SELECT sampled_parameters_json FROM configurations LIMIT 1').fetchone()[0])
                self.assertIs(sample['enabled'],False)
                self.assertNotIn('response body',db.execute('SELECT attributes_json FROM trials LIMIT 1').fetchone()[0])
                self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(),[])
            for p,content in original.items():
                self.assertEqual(p.read_bytes(),content)

    def test_same_name_different_start_keeps_independent_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);a=base/'a';b=base/'b'
            make_source(a,'same-campaign','gpqa','2026-12-01 12:00:00')
            make_source(b,'same-campaign','gpqa','2026-12-02 12:00:00')
            report=module.build([a,b],base/'result.sqlite','2026-11-30')
            self.assertEqual(report['table_counts']['runs'],2)


if __name__ == '__main__':
    unittest.main()
