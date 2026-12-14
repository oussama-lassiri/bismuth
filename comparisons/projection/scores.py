import csv
from collections import defaultdict
from statistics import median
import sys
groups = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    for row in csv.DictReader(open(path)):
        if int(row['iteration']):
            cell = tuple(row[k] for k in ('seed','n','threads','engine'))
            groups[cell][row['pass']].append(row)
print('seed,n,threads,engine,ms,max_relative,max_failures,max_peak_kib')
for cell, rounds in groups.items():
    samples = [r for trial in rounds.values() for r in trial]
    assert len(rounds)==4 and all(len(r)==3 for r in rounds.values())
    ms = median(median(float(r['ms']) for r in trial) for trial in rounds.values())
    print(*cell,round(ms,4),max(float(r['max_rel']) for r in samples),
          max(int(r['over_1e-12']) for r in samples),max(int(r['peak_kib']) for r in samples),sep=',')
