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

def lu(libs, prefix, a, b):
    n, nrhs = b.shape
    for lib in libs:
        f, rhs = guarded(a), guarded(b)
        lda, ldb = f.shape[0], rhs.shape[0]
        piv = np.zeros(n, dtype=np.int32)
        assert call(lib, prefix + "getrf", n, n, f, lda, piv) == 0
        assert piv[0] != 1 and np.isnan(f[n:]).all()
        for mode, op in [(b"N", a), (b"T", a.T), (b"C", a.conj().T)]:
            rhs[:n] = b
            assert call(lib, prefix + "getrs", mode, n, nrhs, f, lda, piv, rhs, ldb) == 0
            close(op @ rhs[:n], b)
        before = f.copy()
        q = np.full(1, -999, dtype=a.dtype)
        assert call(lib, prefix + "getri", n, f, lda, piv, q, -1) == 0
        assert q[0].imag == 0 and q[0].real >= n
        unchanged(f, before, np.s_[:])
        work = np.empty(int(q[0].real), dtype=a.dtype)
        assert call(lib, prefix + "getri", n, f, lda, piv, work, work.size) == 0
        close(a @ f[:n], np.eye(n))
        f[:n], rhs[:n] = a, b
        assert call(lib, prefix + "gesv", n, nrhs, f, lda, piv, rhs, ldb) == 0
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


def posv(libs, prefix, a, b):
    """?posv against the reference's factor and solution; the other triangle holds NaN and stays so."""
    n, nrhs = b.shape
    for flag, selected in ((b"L", np.tri(n, dtype=bool)), (b"U", np.tri(n, dtype=bool).T)):
        results = []
        for lib in libs:
            fact, rhs = guarded(np.where(selected, a, np.nan).astype(a.dtype)), guarded(b)
            assert call(lib, prefix + "posv", flag, n, nrhs, fact, fact.shape[0], rhs, rhs.shape[0]) == 0
            assert np.isnan(fact[n:]).all() and np.isnan(fact[:n][~selected]).all() and np.isnan(rhs[n:]).all()
            results.append((fact[:n][selected], rhs[:n]))
        for got, expected in zip(*results):
            close(got, expected)


def pivots(libs, prefix, dtype, rng):
    """?getrf takes the reference's pivots; the first one is in the last row."""
    for m, n in [(2, 2), (7, 5), (5, 7), (33, 33), (130, 70), (70, 130), (300, 300)]:
        a = rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))
        a = np.asfortranarray((a if prefix in "cz" else a.real).astype(dtype))
        a[m - 1, 0] = 10
        taken = [np.zeros(min(m, n), dtype=np.int32) for _ in libs]
        for lib, piv in zip(libs, taken):
            assert call(lib, prefix + "getrf", m, n, a.copy(order="F"), m, piv) == 0
        np.testing.assert_array_equal(*taken, err_msg=f"{prefix}getrf pivots, {m}x{n}")


def load_pair(bismuth, reference):
    if os.path.samefile(bismuth, reference):
        raise ValueError("Bismuth and reference must be distinct files")
    libs = [ct.CDLL(os.path.abspath(p), mode=os.RTLD_DEEPBIND) for p in (bismuth, reference)]
    if libs[0]._handle == libs[1]._handle:
        raise ValueError("Bismuth and reference aliased after loading")
    if hasattr(libs[1], "bismuth_trim_scratch"):
        raise ValueError("The reference is a Bismuth library; pass an independent OpenBLAS")
    return libs


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for n in (7, 33):
        x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        b = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
        general = x + n * np.eye(n)
        general[[0, n - 1]] = general[[n - 1, 0]]
        spd = x @ x.conj().T + n * np.eye(n)
        for prefix, dtype in [("s", np.float32), ("d", np.float64), ("c", np.complex64), ("z", np.complex128)]:
            a, h, r = (m.astype(dtype) if prefix in "cz" else m.real.astype(dtype) for m in (general, spd, b))
            lu(libraries, prefix, a, r)
            posv(libraries, prefix, h, r)
            pivots(libraries, prefix, dtype, rng)
            if prefix in "cz":
                cholesky(libraries, prefix, h, r)
    print("Bismuth and reference LAPACK ABI checks passed")
