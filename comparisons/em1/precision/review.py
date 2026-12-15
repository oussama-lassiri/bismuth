"""Review every driver order before ranking a single CPU table cell."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(folder):
    meta = json.loads((folder/'metadata.json').read_text())
    case = meta['case']
    ntables = 6 if case=='batch6' else 1
    rounds = 2 if meta['quick'] else 4
    engines = ['candidate','previous','prior','related','stream','compensated']
    for lib in ['ob','mkl','blis']:
        if lib in meta['libs']:
            engines.extend([lib+'-inner',lib+'-outer'])
    check(len(engines)>6,'missing vendor')
    telemetry = [json.loads(l) for l in (folder/'telemetry.jsonl').read_text().splitlines()]
    check(len(telemetry)==rounds*len(engines),'missing telemetry')
    check(len(set(meta['affinity']))==len(meta['affinity'])>0,'empty or repeated CPU')
    seen, timings, hashes, bad, thermal = set(), {}, {}, set(), set()
    with (folder/'results.csv').open() as f:
        for row in csv.DictReader(f):
            r, pos, i = (int(row[k]) for k in ['round','position','table'])
            name, digest = row['engine'], row['output_sha256']
            order = (engines[-(r//2):]+engines[:-(r//2)])[::(-1)**r]
            check(0<=r<rounds and 0<=pos<len(order) and order[pos]==name, 'order mismatch')
            check(0<=i<ntables and (r,name,i) not in seen,'duplicate or invalid table')
            seen.add((r,name,i))
            check(int(row['entries'])==441,'partial table')
            ms,wall,peak = (float(row[k]) for k in ['median_ms','process_sec','peak_mib'])
            check(all(math.isfinite(x) and x>0 for x in [ms,wall,peak]),'invalid timing')
            check(timings.setdefault((name,r),(ms,wall,peak))==(ms,wall,peak),'inconsistent timing')
            tr,tp,tn,before,after = telemetry[r*len(engines)+pos]
            check((tr,tp,tn)==(r,pos,name) and before['time']<after['time'],'telemetry mismatch')
            a,b = before['throttle'],after['throttle']
            if row['throttle']!='unchanged' or not a or a!=b:
                thermal.add(row['throttle'] if row['throttle']!='unchanged' else 'inconsistent')
            check(len(digest)==64 and all(c in '0123456789abcdef' for c in digest),'invalid digest')
            check((folder/f'{r}.{name}.log').stat().st_size>0,'empty log')
            if hashes.setdefault(name,digest)!=digest:
                bad.add(name)
            with (folder/f'{r}.{name}.{i}.errors.csv').open() as ef:
                err = [(float(e['absolute']),float(e['relative'])) for e in csv.DictReader(ef)]
            check(len(err)==441 and all(a>=0 and b>=0 for a,b in err),'invalid errors')
            failures = [j for j,(_,b) in enumerate(err) if b>1e-12]
            check(len(failures)==int(row['count_gt_1e-12']),'error count mismatch')
            check('+'.join(map(str,failures))==row['bad_indices'],'indices mismatch')
            if failures or not all(math.isfinite(a+b) for a,b in err):
                bad.add(name)
    check(len(seen)==ntables*rounds*len(engines),'missing engine, order or table')
    check(hashes['previous']==hashes['prior']==hashes['candidate'],'pilot mismatch')
    check(hashes['related']==hashes['stream'],'draft mismatch')
    return meta, timings, hashes, bad, thermal


def review(folders):
    check(len(set(p.resolve() for p in folders))==len(folders),'same folder twice')
    runs = [read(f) for f in folders]
    windows = []
    for path in folders:
        entries = [json.loads(line) for line in (path/'telemetry.jsonl').read_text().splitlines()]
        windows.append((min(x[3]['time'] for x in entries), max(x[4]['time'] for x in entries)))
    windows.sort()
    check(all(a[1]<b[0] for a,b in zip(windows,windows[1:])), 'overlapping or copied runs')
    first = runs[0][0]
    reject, flags, leaders = set(), set(), []
    for meta, _, hashes, bad, thermal in runs:
        check(meta==first,'metadata mismatch, split the cells or allocations')
        reject.update(bad)
        flags.update(thermal)
        reject.update(k for k in hashes if hashes[k]!=runs[0][2][k])
    print(first['case'],first['source'],'excluded',sorted(reject),'thermal',sorted(flags))
    for _, timings, _, _, _ in runs:
        rows = []
        for name in sorted(runs[0][2]):
            t = [v for (k,_),v in timings.items() if k==name]
            ms,wall,peak = zip(*t)
            rows.append((statistics.median(ms),name,statistics.median(wall),max(peak)))
        eligible = []
        for ms,name,wall,peak in sorted(rows):
            print(name,ms,'ms',round(wall,4),'s process',peak,'MiB',
                  'excluded' if name in reject else 'strict pass')
            if name not in reject:
                eligible.append((ms,name))
        leaders.append(eligible[0][1] if eligible and
                       (len(eligible)==1 or eligible[0][0]<eligible[1][0]) else None)
    if flags or first['quick'] or len(runs)<2 or None in leaders or len(set(leaders))!=1:
        print('Unresolved. Inspect raw timings, errors and independent runs.')
    else:
        print('Lowest eligible median in each supplied run',leaders[0],
              'Verify provenance, independence, variability and the hardware gate separately.')
    if reject:
        raise SystemExit(1)


if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit('Pass one or more matching return directories')
    review([Path(s) for s in sys.argv[1:]])
