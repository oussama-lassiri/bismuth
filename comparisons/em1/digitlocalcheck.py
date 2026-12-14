"""Refuse to summarize if the experiment changed output bytes."""
import csv, sys
from collections import defaultdict
groups = defaultdict(dict)
for sample in csv.DictReader(open('digit-local.csv')):
    row = groups[sample['case'],sample['pass']]
    assert sample['engine'] not in row
    row[sample['engine']] = sample
assert len(groups)==20
w = csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['case','order','dig6_ms','local_ms','local_over_dig6','strict_misses'])
for key,row in groups.items():
    a,b = row['dig6'],row['hot']
    assert a['output_sha256']==b['output_sha256']
    assert a['count_gt_1e-12']==b['count_gt_1e-12']
    w.writerow([*key,a['ms'],b['ms'],round(float(b['ms'])/float(a['ms']),4),a['count_gt_1e-12']])
