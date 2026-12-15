"""Check BUW bench_openblas captures outside timed processes (NumPy).
Example: python3 check_tables.py path/to/s3_nev200 800 single errors capture.bin
Use a new output directory. Set OPENBLAS_NUM_THREADS before launching.
All outputs must pass 1e-12 pure relative error. Report the historical
batch-wide floor separately. This checks arithmetic, not data provenance.
"""
import argparse
from pathlib import Path

import numpy as np


def read(path, dtype, *shape):
    if path.stat().st_size != np.dtype(dtype).itemsize * int(np.prod(shape)):
        raise ValueError(f"wrong byte length for {path.name}")
    a = np.fromfile(path, dtype).reshape(shape)
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite values in {path.name}")
    return a


def split(x):
    # Signed 20-bit digits. Even 2 * 650 * 2**40 < 2**51, so each real
    # subproduct and sum is exact in binary64. Limit to normal data here.
    mag = np.max(np.abs(x))
    if not mag:
        return []
    p = int(np.frexp(mag)[1])
    out = []
    while np.any(x):
        p -= 20
        if not -500 < p < 500:
            raise ValueError("outside supported exponent range")
        part = np.ascontiguousarray(np.trunc(np.ldexp(x, -p)))
        x = x - np.ldexp(part, p)
        if part.any():
            out.append((p, part))
    return out


def apply(a, b):
    # Recombination and the final reduction still round in extended precision.
    z = np.zeros((len(a), b.shape[1]), np.clongdouble)
    ar, ai, br, bi = [split(x) for x in (a.real, a.imag, b.real, b.imag)]
    for aa, bb, sign, dst in [(ar, br, 1, z.real), (ai, bi, -1, z.real),
                              (ar, bi, 1, z.imag), (ai, br, 1, z.imag)]:
        for i, x in aa:
            for j, y in bb:
                dst += np.ldexp(x @ y, i+j) * sign
    return z


def project(d, n, name, tag, source):
    h = n // 2
    m = read(d / name, '<c16', n, n).T
    diag = read(d / f'ops_{tag}_diag.bin', '<f8', 7, n)
    block = read(d / f'ops_{tag}_h.bin', '<c16', 14, h, h).transpose(0, 2, 1)
    if source:
        diag = np.roll(diag, h, axis=1)
        block = block.conj().transpose(0, 2, 1)
    out = np.empty((21, n*n), np.clongdouble)
    def put(i, z):
        out[i] = (z if source else z.T).reshape(-1)
    for i, w in enumerate(diag):
        put(i, w[:, None].astype(np.longdouble) * m)
    for i, H in enumerate(block):
        x = apply(H, np.concatenate((m[:h], m[h:]), axis=1))
        a, b = np.split(x, 2, axis=1)
        put(i+7, np.vstack((b, -a) if i < 7 else (a, b)))
    return out


def reference(d, n, kind, k):
    suffix = 'gen1300' if kind == 'control' else f'b{k}' if kind == 'batch6' else 'single'
    tag = 'gA' if kind == 'control' else f't{19+k}' if kind == 'batch6' else 't24'
    u = project(d, n, f'F_{suffix}.bin', tag, False)
    v = project(d, n, f'R_{suffix}.bin', 'gB' if kind == 'control' else 't16', True)
    parts = [np.einsum('ix,jx->ji', u[:, x:x+512], v[:, x:x+512]) for x in range(0, n*n, 512)]
    return -np.sum(parts, axis=0).ravel()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('n', type=int)
    p.add_argument('kind', choices=['single', 'batch6', 'control'])
    p.add_argument('dest', type=Path)
    p.add_argument('captures', nargs='+', type=Path)
    a = p.parse_args()
    if not 0 < a.n <= 1300 or a.n % 2 or (a.n == 1300) != (a.kind == 'control'):
        p.error('expected an even size below 1300, or 1300 control')
    if np.finfo(np.longdouble).nmant < 63:
        p.error('extended precision unavailable')
    a.dest.mkdir()
    tables = 6 if a.kind == 'batch6' else 1
    r = np.concatenate([reference(a.data, a.n, a.kind, k) for k in range(tables)])
    if not np.isfinite(r).all():
        raise ValueError("nonfinite reference")
    np.save(a.dest / 'reference.npy', r)
    failed = False
    for i, path in enumerate(a.captures):
        delta = abs(read(path, '<c16', len(r)) - r)
        rel = np.divide(delta, abs(r), out=np.where(delta == 0, 0., np.inf).astype(np.longdouble), where=r != 0)
        strict = np.flatnonzero(rel > 1e-12)
        combined = np.flatnonzero(delta > 1e-12 * abs(r) + 1e-15 * max(abs(r)))
        np.savetxt(a.dest / f'{i}.csv', np.column_stack((delta, rel)), delimiter=',', header='absolute,relative')
        print(i, path.name, len(r), max(delta), max(rel), 'strict', strict.tolist(), 'combined', combined.tolist())
        failed |= bool(len(strict))
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
