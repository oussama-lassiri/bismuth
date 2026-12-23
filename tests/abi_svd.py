"""Verify GESVD Fortran and LAPACKE against independent OpenBLAS."""
import sys

import numpy as np

from abi_lapack import call as fortran, close, load_pair, unchanged
from abi_lapacke import call as lapacke, guarded


def svd(lib, prefix, a, ju, jv, layout, mode):
    m, n = a.shape
    k = min(m, n)
    storage, lda = guarded(a, layout)
    uc = m if ju == b"A" else k if ju == b"S" else 0
    vr = n if jv == b"A" else k if jv == b"S" else 0
    out_u, ldu = guarded(np.full((m, uc), np.nan, dtype=a.dtype), layout)
    out_v, ldv = guarded(np.full((vr, n), np.nan, dtype=a.dtype), layout)
    if uc == 0:
        ldu = 1
    if vr == 0:
        ldv = 1
    s = np.full(k, np.nan, dtype=a.real.dtype)
    args = (ju, jv, m, n, storage, lda, s, out_u if uc else None, ldu, out_v if vr else None, ldv)
    symbol = prefix + "gesvd"
    rwork = (np.zeros(5 * k, dtype=s.dtype),) if a.dtype.kind == "c" else ()
    if mode == "high":
        superb = np.empty(max(1, k - 1), dtype=s.dtype)
        info = lapacke(lib, symbol, layout, *args, superb)
    else:
        query = (*args[:4], None, lda, None, None, ldu, None, ldv)
        invoke = fortran if mode == "fortran" else lapacke
        initial = () if mode == "fortran" else (layout,)
        symbol += "_work" if mode == "work" else ""
        work = np.empty(1, dtype=a.dtype)
        assert invoke(lib, symbol, *initial, *query, work, -1, *rwork) == 0
        assert work[0].imag == 0 and work[0].real >= 1
        work = np.empty(int(work[0].real), dtype=a.dtype)
        info = invoke(lib, symbol, *initial, *args, work, work.size, *rwork)
    assert info == 0, (lib._name, prefix, a.shape, ju, jv, layout, mode, info)
    before, _ = guarded(a, layout)
    unchanged(storage, before, np.s_[m:, :])
    unchanged(storage, before, np.s_[:, n:])
    assert np.isnan(out_u[m:, :]).all() and np.isnan(out_u[:, uc:]).all()
    assert np.isnan(out_v[vr:, :]).all() and np.isnan(out_v[:, n:]).all()
    u = storage[:m, :k] if ju == b"O" else out_u[:m, :uc]
    v = storage[:k, :n] if jv == b"O" else out_v[:vr, :n]
    return s, u, v


def validate(a, s, u, v):
    k = min(a.shape)
    assert np.all(s >= 0) and np.all(s[:-1] >= s[1:])
    if u.size:
        close(u.conj().T @ u, np.eye(u.shape[1]))
    if v.size:
        close(v @ v.conj().T, np.eye(v.shape[0]))
    if u.size and v.size:
        smax = np.max(np.abs(a))
        smax = smax if smax else 1.0
        close((u[:, :k] * (s / smax)) @ v[:k], a / smax)


def edges(lib):
    a = np.eye(2)
    s = np.empty(2)
    assert fortran(lib, "dgesvd", b"O", b"O", 2, 2, a, 2, s, None, 1, None, 1, np.empty(10), 10) == -2
    assert fortran(lib, "dgesvd", b"N", b"N", 2, 2, a, 2, s, None, 1, None, 1, np.empty(1), 1) == -13
    assert fortran(lib, "dgesvd", b"N", b"N", 0, 3, None, 1, None, None, 1, None, 1, np.empty(1), 1) == 0
    bad = np.array([[np.nan]])
    assert lapacke(lib, "dgesvd", 101, b"N", b"N", 1, 1, bad, 1, s, None, 1, None, 1, np.empty(1)) == -6
    mixed = np.diag([1e250, 1e-250, 1e-310])
    result = svd(lib, "d", mixed, b"S", b"S", 102, "fortran")
    np.testing.assert_array_equal(result[0], np.diagonal(mixed))
    validate(mixed, *result)


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for prefix, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        for m, n in [(7, 4), (4, 7), (4, 4), (1, 1), (23, 16)]:
            k = min(m, n)
            a = rng.normal(size=(m, n))
            if prefix in "cz":
                a = a + 1j * rng.normal(size=a.shape)
            a = a.astype(dtype)
            rank_deficient = a.copy()
            if n > 1:
                rank_deficient[:, -1] = rank_deficient[:, 0]
            repeated = np.eye(m, n, dtype=dtype)
            cases = [a, rank_deficient, repeated, np.zeros_like(a)]
            extremes = (1e-28, 1e28) if dtype in (np.float32, np.complex64) else (1e-280, 1e280)
            for scale in extremes:
                cases.append(a * np.asarray(scale, dtype=a.real.dtype))
            for a in cases:
                for ju, jv in [(b"A", b"A"), (b"S", b"S"), (b"O", b"S"), (b"S", b"O"), (b"N", b"N")]:
                    reference = svd(libraries[1], prefix, a, ju, jv, 102, "fortran")
                    scale = max(float(np.max(reference[0])), 1e-300)
                    for layout, mode in [(102, "fortran"), (101, "high"), (101, "work"), (102, "high"), (102, "work")]:
                        result = svd(libraries[0], prefix, a, ju, jv, layout, mode)
                        close(result[0].astype(np.float64) / scale, reference[0].astype(np.float64) / scale, a.dtype)
                        validate(a, *result)
                assert a.shape == (m, n) and k > 0
    edges(libraries[0])
    print("Bismuth and reference SVD ABI checks passed")
