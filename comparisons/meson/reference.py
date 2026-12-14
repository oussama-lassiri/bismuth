"""Dense extended-precision checks, independent of both table implementations."""
from functools import lru_cache
from pathlib import Path
import sys
import tempfile
import numpy as np
from input import write


def reference(file, n, indices, multiply=np.matmul):
    h = n // 2
    z = np.clongdouble
    assert np.finfo(np.longdouble).nmant > 52
    with open(file, 'rb') as f:
        def read(k):
            return np.fromfile(f, '<c16', k*k).reshape(k, k).T.astype(z)
        forward, reverse = read(n), read(n)
        blocks = [read(h) for _ in range(28)]
        weights = np.fromfile(f, '<f8').reshape(14, n)

    @lru_cache(None)
    def project(i, side):
        a = (forward, reverse)[side]
        if i < 7:
            return weights[side*7+i, :, None] * a
        block = blocks[side*14+i-7]
        # Independent dense expansion of both types of operator.
        if n > 64:
            top, bottom = a[:h].copy(order='F'), a[h:].copy(order='F')
            if i >= 14:
                top, bottom = bottom, -top
            return np.vstack((multiply(block,top), multiply(block,bottom)))
        op = np.kron(np.eye(2) if i < 14 else [[0, 1], [-1, 0]], block)
        return op @ a

    return np.array([-np.sum(project(i % 21, 0) * project(i // 21, 1).T)
                     for i in indices], dtype=z)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    case, n, seed, threads = root.name.split('-')
    n = int(n)
    tags = ('base', 'par', 'fold', 'interim', 'mkl', 'ob')
    if (root/'proof.0').exists():
        tags = ('base', 'proof', 'interim', 'mkl', 'ob')
    results = {t: np.fromfile(root/f'{t}.0', '<c16') for t in tags}
    idx = np.arange(441)
    if n > 64:
        suspect = np.where(np.maximum(abs(results['mkl']-results['ob']), abs(results['base']-results['ob'])) > 1e-12*abs(results['ob']))[0]
        idx = np.unique(np.r_[0, 1, 22, 126, 132, suspect])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'input'
        write(path, n, int(seed), case)
        want = reference(path, n, idx)
    print('case,n,seed,threads,engine,index,max_abs,max_rel,over_1e-12')
    for t, a in results.items():
        err = abs(a[idx]-want)
        rel = err / abs(want)
        print(case, n, seed, threads, t, '+'.join(map(str, idx)) if len(idx)<441 else 'all',
              err.max(), rel.max(), sum(rel>1e-12), sep=',')
