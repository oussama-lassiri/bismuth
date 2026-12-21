#!/usr/bin/env python3
"""Summarise openQCD qcd1 logs. usage: hmclog.py LOG [LOG...] [--skip N]
Prints per-trajectory table (traj, dH, acc, <P>=avpl/3, solver status, sec) and
summary: acceptance, <exp(-dH)> with error, mean plaquette over trajectories > skip."""
import sys, re, math
argv = sys.argv[1:]
skip = 0
if '--skip' in argv:
    i = argv.index('--skip'); skip = int(argv[i + 1]); del argv[i:i + 2]
args = argv
rows = []
for fn in args:
    cur = None
    for line in open(fn):
        m = re.match(r'Trajectory no (\d+)', line)
        if m: cur = {'n': int(m.group(1)), 'file': fn}; rows.append(cur); continue
        if cur is None: continue
        m = re.match(r'dH = ([-+0-9.eE]+), iac = (\d)', line)
        if m: cur['dH'] = float(m.group(1)); cur['iac'] = int(m.group(2))
        m = re.match(r'Average plaquette = ([0-9.]+)', line)
        if m: cur['P'] = float(m.group(1)) / 3
        m = re.match(r'Force\s+1: <status> = (.*)', line)
        if m: cur['fst'] = m.group(1).strip()
        m = re.match(r'Action\s+1: <status> = (.*)', line)
        if m: cur['ast'] = m.group(1).strip()
        m = re.match(r'Time per trajectory = ([0-9.eE+]+) sec', line)
        if m: cur['t'] = float(m.group(1))
rows = [r for r in rows if 'dH' in r]
print('# traj        dH  acc   <P>         action/force solver iters   sec')
for r in rows:
    print('%5d %+10.3e  %d  %.7f   %-6s %-10s %7.1f' % (r['n'], r['dH'], r['iac'], r.get('P', float('nan')),
          r.get('ast', ''), r.get('fst', ''), r.get('t', float('nan'))))
sel = [r for r in rows if r['n'] > skip]
if sel:
    n = len(sel)
    acc = sum(r['iac'] for r in sel) / n
    e = [math.exp(-r['dH']) for r in sel]
    me = sum(e) / n
    se = math.sqrt(sum((x - me) ** 2 for x in e) / (n * (n - 1))) if n > 1 else float('nan')
    P = [r['P'] for r in sel]
    mp = sum(P) / n
    print('# trajectories %d..%d (n=%d): acceptance %.3f, <exp(-dH)> = %.4f(%d), <dH> = %+.4f, <P> = %.6f (naive err %.6f), mean sec/traj %.1f'
          % (sel[0]['n'], sel[-1]['n'], n, acc, me, (round(se * 1e4) if se == se else -1), sum(r['dH'] for r in sel) / n, mp,
             math.sqrt(sum((x - mp) ** 2 for x in P) / (n * (n - 1))) if n > 1 else float('nan'),
             sum(r.get('t', 0) for r in sel) / n))
