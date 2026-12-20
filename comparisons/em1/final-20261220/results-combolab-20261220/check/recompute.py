"""Recompute the STAGE2 lines of the combolab job from its run logs and compare with the job log.
usage: recompute.py EVIDENCE_DIR   (the folder holding lab-<job>.log and out-<job>/)"""
import json, re, statistics, sys
from pathlib import Path

ev = Path(sys.argv[1])
job = next(ev.glob('lab-*.log'))
out = next(ev.glob('out-*'))
printed = {}
for line in job.read_text().splitlines():
    m = re.match(r'STAGE2 (\w+) ([\w-]+) solver_ms ([\d.]+) tile_ms ([\d.]+) steps (\d+) checks (\d+) worst (\S+) projection (\S+) fallbacks (\d+) (\w+)', line)
    if m:
        printed[(m[1], m[2])] = m.groups()[2:]
runs = {}
bad = 0
for case in ('em1', 'light', 'charm'):
    for eng in ('duet2', 'comet', 'combined', 'profile2', 'profile-comet', 'profile-combined'):
        text = (out / f'{case}-{eng}.log').read_text().splitlines()
        loaded = sorted({l.split('/')[-1] for l in text if l.startswith('LOADED') and 'libstdc' not in l})
        samples = [float(l.split()[3]) for l in text if l.startswith('SAMPLE')]
        tiles = [json.loads(l[5:]) for l in text if l.startswith('TILE')]
        verify = [max(json.loads(re.search(r'errors=(\[.*?\])', l)[1])) for l in text if l.startswith('VERIFY')]
        slice_ = json.loads(next(l for l in text if l.startswith('SLICE'))[6:])
        assert len(samples) == len(tiles) == len(verify) == 12 and 'TUNE COMPLETE' in text[-1]
        r = dict(solver=statistics.median(t['internal_ms'] for t in tiles), tile=statistics.median(samples),
                 steps=sorted({t['mv'] for t in tiles}), checks=sorted({t['rst'] for t in tiles}),
                 worst=max(t['worst'] for t in tiles), cpu_worst=max(verify), proj=slice_['projection_error'],
                 rc=sorted({t['rc'] for t in tiles}), switches=sum(t['switches'] for t in tiles), loaded=loaded,
                 samples=samples, spread=max(abs(s / statistics.median(samples) - 1) for s in samples))
        runs[(case, eng)] = r
        p = printed[(case, eng)]
        mine = (f"{r['solver']:.2f}", f"{r['tile']:.2f}", str(int(statistics.median(t['mv'] for t in tiles))),
                str(int(statistics.median(t['rst'] for t in tiles))), f"{r['worst']:.3e}", f"{r['proj']:.2e}")
        same = mine == p[:6]
        bad += not same
        print(f"{case:5} {eng:16} solver {mine[0]:>7} tile {mine[1]:>7} K {r['steps']} checks {r['checks']} worst {mine[4]} cpu {r['cpu_worst']:.3e}"
              f" spread {100*r['spread']:.2f}% rc {r['rc']} lib {','.join(loaded)}  {'= job log' if same else 'DIFFERS ' + str(p)}")
print('lines that differ from the job log:', bad)
for case in ('em1', 'light', 'charm'):
    d, c, x = (runs[(case, e)] for e in ('duet2', 'comet', 'combined'))
    print(f"{case}: solver comet {d['solver']/c['solver']:.3f}x combined {d['solver']/x['solver']:.3f}x | tile comet {d['tile']/c['tile']:.3f}x"
          f" combined {d['tile']/x['tile']:.3f}x | combined against comet: solver {c['solver']/x['solver']:.3f}x tile {c['tile']/x['tile']:.3f}x")
    print(f"   tile timings comet    min {min(c['samples']):.2f} max {max(c['samples']):.2f}; combined min {min(x['samples']):.2f} max {max(x['samples']):.2f};"
          f" slowest combined against fastest comet {min(c['samples'])/max(x['samples']):.4f}x")
json.dump({f'{k[0]}-{k[1]}': {a: b for a, b in v.items()} for k, v in runs.items()}, open(ev.parent / 'check' / 'recomputed.json', 'w'), indent=1)
