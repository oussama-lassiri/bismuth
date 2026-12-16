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

    result = np.array([-np.sum(project(i % 21, 0) * project(i // 21, 1).T)
                     for i in indices], dtype=z)
    project.cache_clear()
    return result
