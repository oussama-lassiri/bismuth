"""Differential LP64 ABI checks; run with paths to Bismuth and an independent LAPACK .so."""
import ctypes as ct
import os
import sys

import numpy as np


def call(lib, name, *args):
    def pointer(arg):
        if isinstance(arg, np.ndarray):
            return ct.c_void_p(arg.ctypes.data)
        if isinstance(arg, int):
            return ct.byref(ct.c_int(arg))
        return ct.c_char_p(arg)

    info = ct.c_int(-999)
    fn = getattr(lib, name + "_")
    fn.restype = None
    fn(*(pointer(arg) for arg in args), ct.byref(info))
    return info.value


def guarded(a, extra=3):
    m, n = a.shape
    out = np.full((m + extra, n), complex(np.nan, 137) if a.dtype.kind == "c" else np.nan, dtype=a.dtype, order="F")
    out[:m] = a
    return out


def close(got, expected, dtype=None):
    """2e-5 for single precision, 1e-11 for double: the coarsest of `dtype`, or else of the two arguments, decides."""
    kinds = [dtype] if dtype is not None else [np.asarray(got).dtype, np.asarray(expected).dtype]
    single = any(np.dtype(kind).char in "fF" for kind in kinds)
    rtol, atol = (2e-5, 2e-6) if single else (1e-11, 1e-11)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


def unchanged(a, before, where):
    np.testing.assert_array_equal(a[where], before[where])

def lu(libs, a, b):
    n, nrhs = b.shape
    for lib in libs:
        f, rhs = guarded(a), guarded(b)
        lda, ldb = f.shape[0], rhs.shape[0]
        piv = np.zeros(n, dtype=np.int32)
        assert call(lib, "cgetrf", n, n, f, lda, piv) == 0
        assert piv[0] != 1 and np.isnan(f[n:]).all()
        for mode, op in [(b"N", a), (b"T", a.T), (b"C", a.conj().T)]:
            rhs[:n] = b
            assert call(lib, "cgetrs", mode, n, nrhs, f, lda, piv, rhs, ldb) == 0
            close(op @ rhs[:n], b)
        before = f.copy()
        q = np.full(1, -999, dtype=a.dtype)
        assert call(lib, "cgetri", n, f, lda, piv, q, -1) == 0
        assert q[0].imag == 0 and q[0].real >= n
        unchanged(f, before, np.s_[:])
        work = np.empty(int(q[0].real), dtype=a.dtype)
        assert call(lib, "cgetri", n, f, lda, piv, work, work.size) == 0
        close(a @ f[:n], np.eye(n))
        f[:n], rhs[:n] = a, b
        assert call(lib, "cgesv", n, nrhs, f, lda, piv, rhs, ldb) == 0
        close(a @ rhs[:n], b)
        assert np.isnan(f[n:]).all() and np.isnan(rhs[n:]).all()

def cholesky(libs, prefix, a, b):
    n, nrhs = b.shape
    rows, cols = np.indices((n, n))
    for flag, selected in [(b"L", rows >= cols), (b"U", rows <= cols)]:
        factors = []
        for lib in libs:
            fact = guarded(np.where(selected, a, complex(np.nan, 137)).astype(a.dtype))
            fact.imag[np.diag_indices(n)] = np.nan
            before = fact.copy()
            lda = fact.shape[0]
            assert call(lib, prefix + "potrf", flag, n, fact, lda) == 0
            unchanged(fact[:n], before[:n], ~selected)
            unchanged(fact, before, np.s_[n:])
            factor = np.where(selected, fact[:n], 0)
            product = factor @ factor.conj().T if flag == b"L" else factor.conj().T @ factor
            close(product, a)
            assert not fact[:n].diagonal().imag.any()
            factors.append(fact)
        for lib, other_factor in zip(libs, reversed(factors)):
            f = other_factor.copy(order="F")
            rhs = guarded(b)
            assert call(lib, prefix + "potrs", flag, n, nrhs, f, lda, rhs, rhs.shape[0]) == 0
            close(a @ rhs[:n], b)
            assert np.isnan(rhs[n:]).all()
            unchanged(f, other_factor, np.s_[:])
            assert call(lib, prefix + "potri", flag, n, f, lda) == 0
            inverse = np.where(selected, f[:n], 0)
            inverse += inverse.conj().T - np.diag(inverse.diagonal())
            close(a @ inverse, np.eye(n))
            unchanged(f[:n], other_factor[:n], ~selected)
            unchanged(f, other_factor, np.s_[n:])
            bad = guarded(np.array([[4, 2j], [-2j, 0]], dtype=a.dtype))
            assert call(lib, prefix + "potrf", flag, 2, bad, bad.shape[0]) == 2
            close(bad.diagonal(), [2, -1])


def load_pair(bismuth, reference):
    if os.path.samefile(bismuth, reference):
        raise ValueError("Bismuth and reference must be distinct files")
    libs = [ct.CDLL(os.path.abspath(p), mode=os.RTLD_DEEPBIND) for p in (bismuth, reference)]
    if libs[0]._handle == libs[1]._handle:
        raise ValueError("Bismuth and reference aliased after loading")
    return libs


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for n in (7, 33):
        x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        b = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
        general = x + n * np.eye(n)
        general[[0, n - 1]] = general[[n - 1, 0]]
        lu(libraries, general.astype(np.complex64), b.astype(np.complex64))
        spd = x @ x.conj().T + n * np.eye(n)
        for prefix, dtype in [("c", np.complex64), ("z", np.complex128)]:
            cholesky(libraries, prefix, spd.astype(dtype), b.astype(dtype))
    print("Bismuth and reference LAPACK ABI checks passed")
