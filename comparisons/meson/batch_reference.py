"""Recompute the original disputed batch entries using the common source bank."""
from pathlib import Path
import sys
import tempfile
import numpy as np
from input import write
from reference import reference

root = Path(sys.argv[1])
_, n, seed, threads = root.name.split('-')
n = int(n)
results = {p.stem: np.fromfile(p, '<c16') for p in root.glob('*.0') if p.stem != 'in'}
base, other = results['base'], results['ob']
suspects = np.flatnonzero(abs(base-other) > 1e-12*abs(other))
print('engine,table,entry,actual_real,actual_imag,ref_real,ref_imag,abs,rel')
with tempfile.TemporaryDirectory() as d:
    first = Path(d)/'source'
    write(first, n, int(seed), 'profile')
    for table in sorted(set(suspects//441)):
        current = Path(d)/str(table)
        write(current, n, int(seed)+int(table), 'profile')
        # Replace the second bank of dense and diagonal operators only.
        block = n*n//4 * 16
        with current.open('r+b') as out, first.open('rb') as src:
            for start, count in [(2*n*n*16 + 14*block, 14*block),
                                 (2*n*n*16 + 28*block + 7*n*8, 7*n*8)]:
                out.seek(start)
                src.seek(start)
                out.write(src.read(count))
        idx = suspects[suspects//441 == table]
        for q, ref in zip(idx, reference(current, n, idx%441)):
            for name in sorted(results):
                z = results[name][q]
                err = abs(z-ref)
                print(name, table, q%441, z.real, z.imag, ref.real, ref.imag, err, err/abs(ref), sep=',')
