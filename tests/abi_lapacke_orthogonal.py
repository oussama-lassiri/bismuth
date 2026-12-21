"""Differential LAPACKE orthogonal/least-squares checks for both layouts."""
import sys

import numpy as np

from abi_lapack import close, load_pair, unchanged
from abi_lapacke import call, guarded


def invoke(lib, name, layout, dtype, args, query, use_work):
    if not use_work:
        assert call(lib, name, layout, *args) == 0
        return
    work = np.empty(1, dtype=dtype)
    assert call(lib, name + "_work", layout, *query, work, -1) == 0
    assert work.imag[0] == 0 and work.real[0] >= 1
    work = np.empty(int(work.real[0]), dtype=dtype)
    assert call(lib, name + "_work", layout, *args, work, work.size) == 0


def factor_form(libs, prefix, layout, a, lq, use_work):
    m, n = a.shape
    k = min(m, n)
    qm, qn = (k, n) if lq else (m, k)
    fn = prefix + ("gelqf" if lq else "geqrf")
    qfn = prefix + ("org" if prefix in "sd" else "ung") + ("lq" if lq else "qr")
    for lib, other in zip(libs, reversed(libs)):
        storage, lda = guarded(a, layout)
        tau = np.zeros(k, dtype=a.dtype)
        invoke(lib, fn, layout, a.dtype, (m, n, storage, lda, tau), (m, n, None, lda, None), use_work)
        assert np.isnan(storage[m:, :]).all() and np.isnan(storage[:, n:]).all()
        f = storage[:m, :n]
        triangular = np.tril(f[:, :k]) if lq else np.triu(f[:k, :])
        q, ldq = guarded(f[:qm, :qn], layout)
        before = q.copy()
        qshape = (qm, qn, k)
        invoke(other, qfn, layout, a.dtype, (*qshape, q, ldq, tau), (*qshape, None, ldq, None), use_work)
        unchanged(q, before, np.s_[qm:, :])
        unchanged(q, before, np.s_[:, qn:])
        q = q[:qm, :qn]
        close(q @ q.conj().T if lq else q.conj().T @ q, np.eye(k))
        close(triangular @ q if lq else q @ triangular, a)


def least_squares(libs, prefix, layout, a, b, mode, use_work):
    m, n = a.shape
    d, nrhs = max(m, n), b.shape[1]
    op = a if mode == b"N" else a.conj().T
    expected, *_ = np.linalg.lstsq(op, b, rcond=None)
    for i, lib in enumerate(libs):
        storage, lda = guarded(a, layout)
        # Vendor high-level GELS checks even the output-only rows for NaN.
        padded, ldb = guarded(np.full((d, nrhs), np.nan if i == 0 else 0, dtype=a.dtype), layout)
        padded[:op.shape[0], :nrhs] = b
        shape = (mode, m, n, nrhs)
        invoke(lib, prefix + "gels", layout, a.dtype, (*shape, storage, lda, padded, ldb),
               (*shape, None, lda, None, ldb), use_work)
        close(padded[:op.shape[1], :nrhs], expected)
        assert np.isnan(padded[d:, :]).all() and np.isnan(padded[:, nrhs:]).all()


def edges(lib):
    q = np.full((3, 2), np.nan)
    assert call(lib, "dorgqr", 101, 3, 2, 0, q, 2, None) == 0
    close(q, np.eye(3)[:, :2])
    q[2, 0] = np.nan
    assert call(lib, "dorgqr", 101, 3, 2, 1, q, 2, np.ones(1)) == -5
    assert call(lib, "dorgqr", 101, 3, 2, 0, q, 1, None) == -6
    assert call(lib, "dorgqr_work", 101, 3, 2, 0, q, 2, None, np.empty(1), 1) == -9
    a = np.eye(2)
    assert call(lib, "dgels", 101, b"C", 2, 2, 1, a, 2, np.ones(2), 1) == -2
    assert call(lib, "dgels_work", 101, b"N", 2, 2, 1, a, 2, np.ones(2), 1, np.empty(3), 3) == -11


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for prefix, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        for m, n in [(7, 4), (4, 7)]:
            a = rng.normal(size=(m, n))
            b = rng.normal(size=(max(m, n), 3))
            if prefix in "cz":
                a = a + 1j * rng.normal(size=a.shape)
                b = b + 1j * rng.normal(size=b.shape)
            a, b = a.astype(dtype), b.astype(dtype)
            for layout in (101, 102):
                for use_work in (False, True):
                    for lq in (False, True):
                        factor_form(libraries, prefix, layout, a, lq, use_work)
                    least_squares(libraries, prefix, layout, a, b[:m], b"N", use_work)
                    adjoint = b"T" if prefix in "sd" else b"C"
                    least_squares(libraries, prefix, layout, a, b[:n], adjoint, use_work)
    edges(libraries[0])
    print("Bismuth and reference orthogonal LAPACKE ABI checks passed")
