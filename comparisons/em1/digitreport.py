"""Summarize paired tables without admitting any strict error."""
import csv, sys, statistics
from collections import defaultdict
groups=defaultdict(list)
for path in sys.argv[1:]:
    for row in csv.DictReader(open(path)):
        groups[(row['case'],row['pass'])].append(row)
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('case,pass,previous_ms,proposal_ms,misses,best_passing_vendor,vendor_ms,proposal_over_vendor'.split(','))
for (case,r),group in groups.items():
    by={x['engine']:x for x in group}
    assert len(group)==len(by)
    assert 'dig6' in by and 'combined' in by
    assert len(set(x['output_sha256'] for x in group if '-' not in x['engine']))==1
    best=min((x for x in group if '-' in x['engine'] and int(x['count_gt_1e-12'])==0),key=lambda x:float(x['ms']),default=None)
    candidate=by['dig6']
    misses=int(candidate['count_gt_1e-12'])
    ratio=round(float(candidate['ms'])/float(best['ms']),3) if best and not misses else '-'
    out.writerow([case,r,by['combined']['ms'],candidate['ms'],misses,best['engine'] if best else '-',best['ms'] if best else '-',ratio])
