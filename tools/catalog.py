"""Regenerate the GitHub-readable index, with no network calls."""
import csv
from pathlib import Path

from algorithm_tables import ROOT as root, read, status
with (root/'mvslib/catalog.csv').open(encoding='utf8') as f:
    reader=csv.DictReader(f)
    rows=list(reader)
    fields=reader.fieldnames
methods={m['name']:m for m in read()['methods']}
for row in rows:
    if row['name'] in methods:
        method=methods[row['name']]
        row.update(paper=method['paper'],code=method['code'],year=str(method['year']),
                   status='adapter' if any(p['kind']=='external' for p in method['paths']) else 'indexed')
with (root/'mvslib/catalog.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
lines=['# Multi-view stereo reading index','',
       'Each question is a starting point for an experiment. The year is an indexing aid, including preprints. '
       'Links lead to external publications and implementations. Runtime evidence is generated from the algorithm directory.','',
       '[Rebuild the index](../tools/catalog.py) · [Machine-readable catalog](../mvslib/catalog.csv)','']
for r in rows:
    if any('|' in s or '\n' in s for s in r.values()):raise ValueError(r['name'])
    if not r['paper'].startswith('https://') or (r['code'] and not r['code'].startswith('https://github.com/')):
        raise ValueError(r['name'])
for key in sorted({r['focus'] for r in rows}):
    items=[r for r in rows if r['focus']==key]
    lines.extend([f'## {key.title()}','',
                  '| Year | Paper | Code | Question | Status |','|---|---|---|---|---|'])
    for r in items:
        code=f"[repo]({r['code']})" if r['code'] else '—'
        display = status(methods[r['name']]) if r['name'] in methods else r['status'].capitalize()
        lines.append(f"| {r['year']} | [{r['name']}]({r['paper']}) | {code} | {r['question']} | {display} |")
    lines.append('')
(root/'docs/PAPERS.md').write_text('\n'.join(lines),encoding='utf8')
