"""Regenerate the GitHub-readable index, with no network calls."""
import csv
from pathlib import Path

root=Path(__file__).resolve().parents[1]
with (root/'mvslib/catalog.csv').open(encoding='utf8') as f:
    rows=list(csv.DictReader(f))
lines=['# Multi-view stereo reading index','',
       'Each question is a starting point for an experiment. The year is an indexing aid, including preprints. '
       'Links lead to external publications and implementations. An adapter provides a command interface only.','',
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
        lines.append(f"| {r['year']} | [{r['name']}]({r['paper']}) | {code} | {r['question']} | {r['status']} |")
    lines.append('')
(root/'docs/PAPERS.md').write_text('\n'.join(lines),encoding='utf8')
