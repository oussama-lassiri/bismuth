"""One row per width and input with medians of process medians, milliseconds."""
import sys,csv,statistics
from pathlib import Path
from collections import defaultdict
median=statistics.median
d=defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    d[int(r['slice']),int(r['width'])].append(r)
w=csv.writer(sys.stdout,lineterminator='\n')
tags=('original','final','ob','mkl','blis')
w.writerow(['slice','width',*tags,'max_relative','byte_equal','fastest_vendor'])
for key,rows in sorted(d.items()):
    if len(rows)!=20:continue
    assert len(set(r['input_sha256'] for r in rows))==1
    assert all(int(r['over_1e-12'])==0 for r in rows)
    checks=set(r['output_sha256'] for r in rows if r['engine'] in tags[:2])
    med={}
    for e in tags:
        x=[r for r in rows if r['engine']==e]
        assert sorted(int(r['pass']) for r in x)==[0,1,2,3]
        med[e]=median(median(float(r['warm'+str(i)+'_ms']) for i in [1,2,3]) for r in x)
    w.writerow([*key,*[round(med[e],3) for e in tags],max(float(r['max_rel']) for r in rows),len(checks)==1,min(tags[2:],key=med.get)])
