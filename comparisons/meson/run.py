"""Fresh processes and reversed pairs. Run with a dedicated existing binaries directory."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from input import write

root = Path(sys.argv[1]).resolve()
dest = root / sys.argv[2]
dest.mkdir()
out = open(dest/'raw.csv', 'x', buffering=1)
print('case,n,seed,threads,pass,slot,engine,iteration,ms,scratch_bytes,peak_kib,sha256', file=out)
errors = open(dest/'errors.csv', 'x', buffering=1)
print('case,n,seed,threads,pass,engine,vs,max_abs,max_rel,over_1e-12,max_imag', file=errors)
engines = sys.argv[3].split(',')
for job in sys.argv[4:]:
    case, n, seed, t, rounds, reps = job.split('/')
    p = dest / f'{case}-{n}-{seed}-{t}'
    p.mkdir()
    batch = case == 'batch'
    inputs = [p/f'in.{i}' for i in range(6)] if batch else [p/'in']
    for i, path in enumerate(inputs):
        write(path, int(n), int(seed)+i, 'profile' if batch else case)
    env = dict(os.environ, OPENBLAS_NUM_THREADS=t, MKL_NUM_THREADS=t, OMP_NUM_THREADS=t,
               MKL_THREADING_LAYER='GNU', MKL_INTERFACE_LAYER='LP64', MKL_DYNAMIC='FALSE')
    for rd in range(int(rounds)):
        order = np.roll(engines, rd//2)[::(-1)**rd]
        results = {}
        for slot, tag in enumerate(order):
            target = p/f'{tag}.{rd}'
            cmd = ['taskset', '-c', f'1-{t}', root/tag/'bench_openblas', n, reps, target, p/'in']
            rows = subprocess.check_output(cmd, env=env, text=True)
            data = target.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            for row in csv.reader(rows.splitlines()[1:]):
                print(case, n, seed, t, rd, slot, tag, *row[1:], digest, sep=',', file=out)
            a = np.frombuffer(data, '<c16')
            assert len(a) == 441*len(inputs) and np.isfinite(a).all()
            results[tag] = a
        baseline = results['base']
        for tag, a in results.items():
            for other in ['base', 'ob'] if 'ob' in results else ['base']:
                diff = abs(a-results[other])
                rel = diff / np.maximum(abs(results[other]), np.finfo(float).tiny)
                print(case, n, seed, t, rd, tag, other, diff.max(), rel.max(), sum(rel>1e-12),
                      abs(a.imag).max(), sep=',', file=errors)
            if tag == 'proof' and case in ('profile', 'batch'):
                assert not a.imag.any() and a.real.tobytes() == baseline.real.tobytes()
            elif tag not in ('ob', 'mkl', 'interim'):
                assert a.tobytes() == baseline.tobytes(), (tag, job)
    for path in inputs:
        path.unlink()
