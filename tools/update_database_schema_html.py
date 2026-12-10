#!/usr/bin/env python3
"""Add the imported database's actual schema to the local HTML schema viewer."""
import argparse
import json
import sqlite3
from pathlib import Path


def update(database, page):
    database, page = Path(database).resolve(), Path(page)
    text = page.read_text()
    begin = text.index('const schemas=') + len('const schemas=')
    end = text.index(';\nlet mode=', begin)
    schemas = json.loads(text[begin:end])
    tables = []
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
        for name, sql in db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name"):
            columns = [dict(name=r[1],type=r[2],required=bool(r[3]),pk=bool(r[5])) for r in db.execute(f'PRAGMA table_info("{name}")')]
            fks = [dict(column=r[3],table=r[2],target=r[4] or db.execute(f'PRAGMA table_info("{r[2]}")').fetchone()[1]) for r in db.execute(f'PRAGMA foreign_key_list("{name}")')]
            count = db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            tables.append(dict(name=name,columns=columns,fks=fks,sql=sql,description=f'{count:,} imported records.'))
    schemas = dict(imported=dict(label='Imported Confiron',note='Actual schema of the imported database. GPQA studies start on or after November 30, 2026; other datasets retain their full history. Select a table for its SQL definition and record count.',source=str(database),tables=tables),**{k:v for k,v in schemas.items() if k!='imported'})
    text = text[:begin]+json.dumps(schemas).replace('<','\\u003c')+text[end:]
    text = text.replace("let mode='proposed'", "let mode='imported'")
    if "mode==='imported')groups=" not in text:
        text = text.replace("if(mode==='proposed')groups=", "if(mode==='imported')groups=[['campaigns','import_metadata','import_issues'],['sources','workloads','exclusions'],['runs','configurations','run_sources'],['trials','trial_sources','metrics'],['attempts','evaluations'],['errors','artifacts']];\n else if(mode==='proposed')groups=")
    page.write_text(text)
    print(page.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',default='outputs/confiron.sqlite')
    parser.add_argument('--page',default='outputs/database-schema.html')
    args=parser.parse_args()
    update(args.database,args.page)
