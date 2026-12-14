"""Audit saved trial coverage, paired order, output checks and derived scores."""
import csv
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent

def read(name):
    with (here/name).open() as f:
        return list(csv.DictReader(f))

def key(row):
    return tuple(row[k] for k in ('case', 'n', 'seed', 'threads', 'pass'))

def verify(prefix):
    scores = (here/(prefix+'scores.csv')).read_bytes()
    raw = 'ablation.csv' if prefix == 'ablation-' else prefix+'raw.csv'
    actual = subprocess.check_output([sys.executable, here/'scores.py', here/raw])
    assert scores == actual, prefix
    if not __debug__ or not scores: raise RuntimeError("run with assertions and nonempty scores")
    trials = defaultdict(lambda: defaultdict(list))
    for r in read(raw):
        trials[key(r)][r['engine']].append(r)
    errors = read(prefix+'errors.csv')
    expected = {(k, tag, ref) for k, tags in trials.items() for tag in tags
                for ref in (['base', 'ob'] if 'ob' in tags else ['base'])}
    assert len(errors) == len(expected)
    assert {(key(r), r['engine'], r['vs']) for r in errors} == expected
    def order(t):
        return sorted(t, key=lambda e: int(t[e][0]['slot']))
    for k, tags in trials.items():
        passes = int(k[-1])
        if passes % 2:
            assert order(tags) == order(trials[k[:-1]+(str(passes-1),)])[::-1]
        for tag, rows in tags.items():
            assert len(rows) == len(tags['base']) >= 2
            assert [int(r['iteration']) for r in rows] == list(range(len(rows)))
            assert all(float(r['ms']) > 0 and int(r['peak_kib']) > 0 for r in rows)
            if tag in ('par', 'fold') or (tag == 'proof' and k[0] not in ('profile', 'batch')):
                assert rows[0]['sha256'] == tags['base'][0]['sha256']
    for r in errors:
        if r['engine'] == 'proof' and r['case'] in ('profile', 'batch'):
            assert float(r['max_imag']) == 0
    print(raw, len(trials), 'complete passes')

for prefix in ['', 'batch-', 'ablation-', 'large-', 'repeat-']:
    verify(prefix)
