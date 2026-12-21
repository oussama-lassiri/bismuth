"""Differential GEEV Fortran and LAPACKE checks against independent OpenBLAS."""
import sys

import numpy as np

from abi_lapack import call as fortran, load_pair, unchanged
from abi_lapacke import call as lapacke, guarded


def geev(lib, prefix, a, left, right, layout=102, mode="fortran"):
    n = len(a)
    f, lda = guarded(a, layout)
    blank = np.full_like(a, np.nan)
    vl, ldvl = guarded(blank, layout)
    vr, ldvr = guarded(blank, layout)
    w = np.full(n, np.nan, dtype=a.dtype)
    real = a.dtype.kind != "c"
    wi = (np.full_like(w, np.nan),) if real else ()
    aux = () if real else (np.empty(max(1, 2 * n), dtype=a.real.dtype),)
    flags = (b"V" if left else b"N", b"V" if right else b"N")
    inputs = (*flags, n, f, lda, w, *wi, vl if left else None, ldvl, vr if right else None, ldvr)
    name = prefix + "geev"
    if mode == "high":
        info = lapacke(lib, name, layout, *inputs)
    else:
        invoke, order = (fortran, ()) if mode == "fortran" else (lapacke, (layout,))
        name += "_work" if mode == "work" else ""
        work = np.empty(1, dtype=a.dtype)
        query = (*flags, n, None, lda, None, *((None,) if real else ()), None, ldvl, None, ldvr)
        assert invoke(lib, name, *order, *query, work, -1, *aux) == 0
        assert work[0].imag == 0 and work[0].real >= 1
        work = np.empty(int(work[0].real), dtype=a.dtype)
        info = invoke(lib, name, *order, *inputs, work, work.size, *aux)
    assert info == 0, (lib._name, a.shape, a.dtype, layout, mode, info)
    before, _ = guarded(a, layout)
    unchanged(f, before, np.s_[n:, :])
    unchanged(f, before, np.s_[:, n:])
    for v in vl, vr:
        assert np.isnan(v[n:, :]).all() and np.isnan(v[:, n:]).all()
    if not real:
        return w, vl[:n, :n] if left else None, vr[:n, :n] if right else None

    def unpack(v):
        out = v[:n, :n].astype(np.complex128)
        for j in np.flatnonzero(wi[0] > 0):
            assert w[j] == w[j + 1] and wi[0][j] == -wi[0][j + 1]
            out[:, j] += 1j * out[:, j + 1]
            out[:, j + 1] = out[:, j].conj()
        return out

    return w.astype(np.complex128) + 1j * wi[0], unpack(vl) if left else None, unpack(vr) if right else None


def check(lib, prefix, a, expected, left, right, layout, mode):
    values, vl, vr = geev(lib, prefix, a, left, right, layout, mode)
    tol = 60 * np.finfo(a.real.dtype).eps
    scale = max(float(np.max(np.abs(a))), np.finfo(np.float64).tiny)
    a = a.astype(np.complex128) / scale
    values = values.astype(np.complex128) / scale
    remaining = list(expected.astype(np.complex128) / scale)
    for value in values:
        nearest = min(range(len(remaining)), key=lambda i: abs(remaining[i] - value))
        error = abs(remaining.pop(nearest) - value)
        assert error <= tol * len(a), (a.shape, prefix, error)
    for v, op, w in [(vl, a.conj().T, values.conj()), (vr, a, values)]:
        if v is None:
            continue
        v = v.astype(np.complex128)
        residual = np.linalg.norm(op @ v - v * w, axis=0)
        assert np.max(residual) <= tol * max(1, np.linalg.norm(a)), (prefix, residual)
        np.testing.assert_allclose(np.linalg.norm(v, axis=0), 1, atol=tol)
        near_max = np.abs(v) >= (1 - tol) * np.abs(v).max(axis=0)
        assert np.all(np.any(near_max & (v.real >= 0) & (v.imag == 0), axis=0))


def edge(lib):
    rwork = np.empty(4)
    work = np.empty(4, dtype=np.complex128)
    a = np.eye(2, dtype=np.complex128, order="F")
    w = np.full(2, np.nan, dtype=a.dtype)
    assert fortran(lib, "zgeev", b"N", b"N", 0, None, 1, None, None, 1, None, 1, work, 1, rwork) == 0
    assert fortran(lib, "zgeev", b"?", b"N", 2, a, 2, w, None, 1, None, 1, work, 4, rwork) == -1
    assert fortran(lib, "zgeev", b"N", b"V", 2, a, 2, w, None, 1, None, 1, work, 4, rwork) == -10
    assert fortran(lib, "zgeev", b"N", b"N", 2, a, 2, w, None, 1, None, 1, work, 3, rwork) == -12
    a[0, 0] = np.nan
    assert fortran(lib, "zgeev", b"N", b"N", 2, a, 2, w, None, 1, None, 1, work, 4, rwork) == 2
    assert np.isnan(w).all()
    assert lapacke(lib, "zgeev", 102, b"N", b"N", 2, a, 2, w, None, 1, None, 1) == -5
    a = np.array([[1., -1e-25], [1e-25, 1.]])
    pair, *_ = geev(lib, "d", a, True, True)
    np.testing.assert_allclose(pair.imag, [1e-25, -1e-25], rtol=2e-8, atol=0)


if __name__ == "__main__":
    bismuth, reference = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for prefix, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        for n in (1, 2, 5, 13, 30):
            a = rng.normal(size=(n, n))
            if prefix in "cz":
                a = a + 1j * rng.normal(size=a.shape)
            a = a.astype(dtype)
            q, _ = np.linalg.qr(a.astype(np.complex128 if prefix in "cz" else np.float64))
            thin = (q @ np.diag(1.0 + 1e-10 * np.arange(n)) @ q.conj().T).astype(dtype)
            jordan = (np.eye(n) + np.eye(n, n, 1)).astype(dtype)
            singular = np.triu(a).copy()
            singular[0, 0] = 0
            tiny, huge = (1e-28, 1e28) if prefix in "sc" else (1e-280, 1e280)
            for x in [a, thin, jordan, singular, a * np.asarray(tiny, dtype=a.real.dtype),
                      a * np.asarray(huge, dtype=a.real.dtype), np.zeros_like(a)]:
                expected, *_ = geev(reference, prefix, x, False, False)
                for left, right in [(False, False), (True, False), (False, True), (True, True)]:
                    check(bismuth, prefix, x, expected, left, right, 102, "fortran")
                for layout in (101, 102):
                    for mode in ("high", "work"):
                        check(bismuth, prefix, x, expected, True, True, layout, mode)
    edge(bismuth)
    print("Bismuth and reference GEEV ABI checks passed")
