"""One row per input and budget. Keep all losses and failed references visible."""
import csv
from collections import defaultdict
from statistics import median
import sys

groups = defaultdict(lambda: defaultdict(dict))
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        key = tuple(row[x] for x in ('seed','m','n','k','threads'))
        rounds = groups[key][row['engine']]
        rnd = int(row['pass'])
        assert rnd not in rounds
        rounds[rnd] = row
print('seed,m,n,k,threads,candidate_ms,proof_ms,interim_ms,ob_ms,mkl_ms,blis_ms,best_vendor,vs_proof,vs_vendor,passes_faster_than_proof,passes_faster_than_best,cold_ms,peak_kib,proof_peak_kib,max_rel,failed_builds')
for key, engines in groups.items():
    assert set(engines) == {'candidate','proof','interim','mkl','ob','blis'}
    assert all(set(r) == set(range(4)) for r in engines.values())
    warm = {e:[median(float(rounds[i][j]) for j in ('w1','w2','w3')) for i in range(4)]
            for e,rounds in engines.items()}
    ms = {e:median(v) for e,v in warm.items()}
    failed = sorted(e for e,r in engines.items() if any(int(v['over_1e-12']) for v in r.values()))
    best = min({'ob','mkl','blis'}-set(failed),key=lambda e:(ms[e],e))
    def faster(e):
        return sum(x<y for x,y in zip(warm['candidate'],warm[e]))
    def peak(e):
        return max(int(v['k3']) for v in engines[e].values())
    c = engines['candidate']
    assert all(c[i]['sha256']==engines['proof'][i]['sha256'] for i in c)
    print(*key,*(round(ms[e],6) for e in ('candidate','proof','interim','ob','mkl','blis')),
          best,round(ms['proof']/ms['candidate'],3),round(ms[best]/ms['candidate'],3),
          faster('proof'),faster(best),round(median(float(r['cold_ms']) for r in c.values()),6),
          peak('candidate'),peak('proof'),max(float(r['max_rel']) for r in c.values()),
          '+'.join(failed) or '-',sep=',')
