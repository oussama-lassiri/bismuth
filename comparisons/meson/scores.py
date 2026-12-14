"""Median of process warm medians. Keep each workload and CPU budget separate."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for filename in sys.argv[1:] or [Path(__file__).with_name('raw.csv')]:
    with open(filename) as f:
        for r in csv.DictReader(f):
            if int(r['iteration']):
                key = (r['case'], r['n'], r['seed'], r['threads'])
                groups[key][r['engine']][r['pass']].append(float(r['ms']))
names = ['base', 'par', 'fold', 'interim', 'mkl', 'ob']
print('case,n,seed,threads,passes', *names, 'base_over_fold', 'faster_passes_vs_base', sep=',')
for key, data in groups.items():
    samples = {e: {p: median(v) for p, v in data[e].items()} for e in names}
    values = {e: median(v.values()) for e, v in samples.items()}
    passes = samples['base'].keys()
    assert all(v.keys() == passes for v in samples.values())
    faster = sum(samples['fold'][p] < samples['base'][p] for p in passes)
    print(*key, len(passes), *(f'{values[e]:.3f}' for e in names),
          f"{values['base']/values['fold']:.3f}", faster, sep=',')
