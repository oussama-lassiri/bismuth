"""OpenBLAS 0.3.34 differential checks for matrix-copy/add/triangle-product ABIs."""
import ctypes as ct
import sys

import numpy as np

from abi_lapack import close, load_pair, unchanged
from abi_lapacke import guarded

TRANS = {111: b"N", 112: b"T", 113: b"C", 114: b"R"}


def invoke(lib, prefix, name, args, fortran):
    fn = getattr(lib, prefix + name + "_" if fortran else "cblas_" + prefix + name)
    converted = []
    for arg in args:
        if isinstance(arg, np.ndarray):
            if arg.ndim == 0 and not fortran and prefix in "sd":
                converted.append((ct.c_float if prefix == "s" else ct.c_double)(arg.item()))
            else:
                converted.append(ct.c_void_p(arg.ctypes.data))
        elif isinstance(arg, bytes):
            converted.append(ct.c_char_p(arg))
        elif isinstance(arg, int):
            converted.append(ct.byref(ct.c_int(arg)) if fortran else ct.c_int(arg))
        else:
            converted.append(arg)
    fn.restype = None
    fn(*converted)


def matcopy(lib, prefix, layout, a, alpha, t, fortran):
    m, n = a.shape
    trans, conj = t in (112, 113), t in (113, 114)
    expected = alpha * (a.conj() if conj else a)
    if trans:
        expected = expected.T
    r, s = expected.shape
    b, ldb = guarded(np.full((r, s), np.nan, dtype=a.dtype), layout)
    ap, lda = guarded(a, layout)
    flags = (b"C" if layout == 102 else b"R", TRANS[t]) if fortran else (layout, t)
    invoke(lib, prefix, "omatcopy", (*flags, m, n, alpha, ap, lda, b, ldb), fortran)
    close(b[:r, :s], expected)
    assert np.isnan(b[r:, :]).all() and np.isnan(b[:, s:]).all()
    # The in-place allocation covers both layouts, including different leading dimensions.
    raw = np.full(max(ap.size, b.size), np.nan, dtype=a.dtype)
    raw[:ap.size] = ap.ravel(order="F" if layout == 102 else "C")
    invoke(lib, prefix, "imatcopy", (*flags, m, n, alpha, raw, lda, ldb), fortran)
    output = raw[:b.size].reshape(b.shape, order="F" if layout == 102 else "C")
    close(output[:r, :s], expected)


def geadd(lib, prefix, layout, a, ci, alpha, beta, ta, tc, fortran):
    m, n = ci.shape
    at, ct = ta in (112, 113), tc in (112, 113)
    ap, lda = guarded(a.T if at else a, layout)
    cp, ldc = guarded(ci.T if ct else ci, layout)
    before = cp.copy()
    args = (m, n, alpha, ap, lda, beta, cp, ldc)
    invoke(lib, prefix, "geadd", (*args, TRANS[ta], TRANS[tc]) if fortran else (layout, ta, tc, *args), fortran)
    if ct:
        cp = cp.T
        before = before.T
    close(cp[:m, :n], alpha * a + beta * ci)
    unchanged(cp, before, np.s_[m:, :])
    unchanged(cp, before, np.s_[:, n:])


def gemmt(lib, prefix, layout, a, b, ci, alpha, beta, ta, tb, lower, fortran, alias):
    n, k = a.shape
    flag = 122 if lower else 121
    rows, cols = np.indices(ci.shape)
    mask = rows >= cols if lower else rows <= cols

    def stored(x, t):
        if t in (113, 114):
            x = x.conj()
        return x.T if t in (112, 113) else x

    ap, lda = guarded(stored(a, ta), layout)
    bp, ldb = guarded(stored(b, tb), layout)
    cp, ldc = guarded(np.where(mask, ci, np.nan).astype(ci.dtype), layout)
    before = cp.copy()
    flags = (b"L" if lower else b"U", TRANS[ta], TRANS[tb]) if fortran else (layout, flag, ta, tb)
    invoke(lib, prefix, "gemmtr" if alias else "gemmt",
           (*flags, n, k, alpha, ap, lda, bp, ldb, beta, cp, ldc), fortran)
    close(cp[:n, :n][mask], (alpha * (a @ b) + beta * ci)[mask])
    unchanged(cp[:n, :n], before[:n, :n], ~mask)
    unchanged(cp, before, np.s_[n:, :])
    unchanged(cp, before, np.s_[:, n:])


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for prefix, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        def matrix(m, n):
            a = rng.normal(size=(m, n))
            if prefix in "cz":
                a = a + 1j * rng.normal(size=(m, n))
            return a.astype(dtype)

        a, b, c = matrix(6, 4), matrix(4, 6), matrix(6, 6)
        alpha, beta = matrix(1, 1).reshape(()), matrix(1, 1).reshape(())
        for lib in libraries:
            for fortran in (False, True):
                for layout in (101, 102):
                    for mode in TRANS:
                        matcopy(lib, prefix, layout, a, alpha, mode, fortran)
                    if fortran and layout == 101:
                        continue
                    for ta, tb in [(111, 111), (112, 113), (113, 112), (114, 114)]:
                        geadd(lib, prefix, layout, a, matrix(6, 4), alpha, beta, ta, tb, fortran)
                        for lower in (False, True):
                            for alias in (False, True):
                                gemmt(lib, prefix, layout, a, b, c, alpha, beta, ta, tb, lower, fortran, alias)
    print("Bismuth and reference matrix extension checks passed")
