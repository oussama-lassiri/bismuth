"""Measure the AVX2 scan separately from the panel-width comparison."""
import csv, sys, statistics
from collections import defaultdict
rows=defaultdict(list)
for r in csv.DictReader(open('scans.csv')):
    rows[int(r['slice']),int(r['width']),r['engine']].append(
        statistics.median(float(r['warm'+str(k)+'_ms']) for k in range(1,4)))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['slice','width','final_ms','scan_ms','change_pct'])
for t in (16,24):
    for n in range(1,9):
        x,y=[rows[t,n,e] for e in ('scan','final')]
        assert len(x)==len(y)==4
        a,b=map(statistics.median,(x,y))
        w.writerow([t,n,round(b,4),round(a,4),round(100*(a/b-1),2)])
