"""Summarize complete cells only. Keep failures even when all other engines fail."""
from collections import defaultdict
import csv
from statistics import median


def summarize(raw, output, tags, passes):
    cells = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    with raw.open() as f:
        for r in csv.DictReader(f):
            cells[r['case'],r['cpus']][r['engine']][int(r['pass'])].append(r)
    if not cells:
        raise ValueError('empty trial')
    with output.open('x') as out:
        log = csv.writer(out)
        log.writerow('case threads engine cold_ms warm_ms peak_kib max_rel failed stable '
                     'matches_previous paired_wins_vs_previous fastest_passing_vendor vendor_ms '
                     'paired_wins_vs_vendor thermal_warning'.split())
        for (case,mask),engines in cells.items():
            if set(engines)!=set(tags):
                raise ValueError('incomplete engine set')
            times,metrics,hashes = {},{},{}
            digests = set()
            for tag,rounds in engines.items():
                if set(rounds)!=set(range(passes)):
                    raise ValueError('incomplete passes')
                for i,rs in rounds.items():
                    if [int(r['iteration']) for r in rs]!=list(range(4)):
                        raise ValueError('incomplete iterations')
                    digests.update(r['input_sha256'] for r in rs)
                cold = [rounds[i][0] for i in range(passes)]
                times[tag] = [median(float(r['ms']) for r in rounds[i][1:]) for i in range(passes)]
                rows = sum(rounds.values(),[])
                hashes[tag] = {r['output_sha256'] for r in rows}
                hot = ['NA' if 'NA' in (r['throttle_before'],r['throttle_after']) else
                       str(int(r['throttle_after'])!=int(r['throttle_before'])) for r in cold]
                metrics[tag] = [median(float(r['ms']) for r in cold),median(times[tag]),
                                max(int(r['peak_kib']) for r in rows),max(float(r['max_rel']) for r in rows),
                                max(int(r['failed']) for r in rows),len(hashes[tag])==1,
                                'True' if 'True' in hot else 'NA' if 'NA' in hot else 'False']
            if len(digests)!=1:
                raise ValueError('input changed between engines')
            valid = [t for t in tags if t not in ('candidate','previous')
                     and metrics[t][4]==0 and metrics[t][5]]
            best = min(valid,key=lambda t:metrics[t][1]) if valid else None
            for tag in tags:
                def wins(other):
                    if not other or metrics[tag][4] or not metrics[tag][5] or metrics[other][4] or not metrics[other][5]:
                        return 'NA'
                    return sum(x<y for x,y in zip(times[tag],times[other]))
                log.writerow([case,len(mask.split(',')),tag,*metrics[tag][:-1],
                              hashes[tag]==hashes['previous'],wins('previous'),best or 'NONE',
                              metrics[best][1] if best else 'NA',wins(best),metrics[tag][-1]])
