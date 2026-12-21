#!/usr/bin/env python3
"""Parse quda_laph LAPH_QUARK_PERAMBULATORS logs (optionally time-stamped by stamp.py).

Per source time ("computation") it reports:
  n_rhs      solves done (source eigvecs x source spins)
  iters      outer iterations reported per invertMultiSrcQuda batch (quda_inv_param.iter)
  max_res    largest true residual printed by quda_laph (quda_inv_param.true_res[i])
  src, inv, proj, write   summed quda_laph StopWatch times [s]
  noio       src + inv + proj                     -> seconds for these RHS without file I/O
  wall       stamped wall time from 'Now starting computation k' to the next marker
             (includes untimed IOMap flushes and host-side rearrangement) -> with file I/O
  per800_noio / per800_wall = scaled to 800 right-hand sides
Global: gauge load, eigvec read, clover, preconditioner (MG setup), totals.
Usage: parse_logs.py LOG [LOG...] [--csv]
"""
import re, sys, json

NUM = r'([-+0-9.eE]+|nan|inf)'


def parse(path):
    comps, cur, glob = [], None, {}
    last_stamp = None
    pending_iters = None
    with open(path, errors='replace') as f:
        for line in f:
            m = re.match(r'\[\s*([0-9.]+)\] ?(.*)', line)
            stamp, text = (float(m.group(1)), m.group(2)) if m else (None, line.rstrip('\n'))
            if stamp is not None:
                last_stamp = stamp
            if 'Now starting computation' in text:
                if cur is not None:
                    cur['t_end'] = stamp
                cur = dict(src=0.0, inv=0.0, proj=0.0, write=0.0, n_rhs=0, iters=[], res=[],
                           batches=0, t_start=stamp, t_end=None, t_src=None, gflops=[])
                comps.append(cur)
                continue
            if 'computePerambulators: ran successfully' in text and cur is not None:
                cur['t_end'] = stamp
                cur = None
            if cur is not None:
                if (m := re.search(r'Source time = (\d+)', text)) and cur['t_src'] is None:
                    cur['t_src'] = int(m.group(1))
                elif m := re.search(r'fermion source set up in Dirac-Pauli basis in ' + NUM, text):
                    cur['src'] += float(m.group(1))
                elif m := re.search(r'number of iterations = (\d+)', text):
                    cur['iters'].append(int(m.group(1)))
                elif m := re.search(r'Time for (\d+) inversions was ' + NUM, text):
                    cur['inv'] += float(m.group(2)); cur['n_rhs'] += int(m.group(1)); cur['batches'] += 1
                elif m := re.search(r'Residual for src \d+ = ' + NUM, text):
                    cur['res'].append(float(m.group(1)))
                elif m := re.search(r'projections onto Laph evs took ' + NUM, text):
                    cur['proj'] += float(m.group(1))
                elif m := re.search(r'Output of this batch to file took ' + NUM, text):
                    cur['write'] += float(m.group(1))
                elif m := re.search(r'inversion speed was ' + NUM + ' gflops', text):
                    cur['gflops'].append(float(m.group(1)))
                elif 'FAILED to converge' in text or 'failed to reach required tolerance' in text:
                    cur.setdefault('failures', 0); cur['failures'] += 1
            for key, pat in [('total', r'Total time = '), ('gauge_load', r'Time to load gauge configuration = '),
                             ('ev_read', r'LapH eigvec read time = '), ('clover', r'Time to set up clover term = '),
                             ('src_total', r'Total source set up time = '),
                             ('mg_setup', r'Inverter preconditioner time = '),
                             ('inv_total', r'Total time in inverter = '),
                             ('proj_total', r'Projection onto LapH eigvecs time = '),
                             ('write_total', r'Total file writing time = ')]:
                if m := re.search(pat + NUM, text):
                    glob[key] = float(m.group(1))
    glob['wall_last_stamp'] = last_stamp
    out = []
    for c in comps:
        n = max(c['n_rhs'], 1)
        noio = c['src'] + c['inv'] + c['proj']
        wall = (c['t_end'] - c['t_start']) if (c['t_start'] is not None and c['t_end'] is not None) else None
        out.append(dict(t_src=c['t_src'], n_rhs=c['n_rhs'], batches=c['batches'],
                        iters_min=min(c['iters'], default=None), iters_max=max(c['iters'], default=None),
                        iters_mean=(sum(c['iters']) / len(c['iters'])) if c['iters'] else None,
                        max_res=max(c['res'], default=None), failures=c.get('failures', 0),
                        src=round(c['src'], 4), inv=round(c['inv'], 4), proj=round(c['proj'], 4),
                        write=round(c['write'], 4), noio=round(noio, 4),
                        wall=round(wall, 3) if wall is not None else None,
                        per800_noio=round(noio * 800 / n, 3) if c["n_rhs"] else None,  # None: aborted before any batch finished
                        per800_wall=round(wall * 800 / n, 3) if (wall is not None and c["n_rhs"]) else None,
                        gflops_mean=(sum(c['gflops']) / len(c['gflops'])) if c['gflops'] else None))
    return dict(log=path, computations=out, glob=glob)


def main():
    csv = '--csv' in sys.argv
    logs = [a for a in sys.argv[1:] if a != '--csv']
    res = [parse(p) for p in logs]
    if not csv:
        print(json.dumps(res, indent=1))
        return
    cols = ['t_src', 'n_rhs', 'batches', 'iters_min', 'iters_max', 'max_res', 'failures', 'src', 'inv',
            'proj', 'write', 'noio', 'wall', 'per800_noio', 'per800_wall']
    gcols = ['gauge_load', 'ev_read', 'clover', 'mg_setup', 'total']
    print(','.join(['log'] + cols + gcols))
    for r in res:
        for c in r['computations']:
            print(','.join([r['log']] + [str(c[k]) for k in cols] + [str(r['glob'].get(k)) for k in gcols]))


if __name__ == '__main__':
    main()
