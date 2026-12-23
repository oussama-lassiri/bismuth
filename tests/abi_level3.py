#!/usr/bin/env python3
"""Compare existing level-3 symbols with a separately loaded OpenBLAS."""
import ctypes as ct
import itertools
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


def load(path):
    return ct.CDLL(str(Path(path).resolve(strict=True)), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)


def load_libraries(paths):
    if not paths:
        raise SystemExit("Pass the Bismuth shared library as the first argument.")
    reference = paths[1] if len(paths) > 1 else os.environ.get("BISMUTH_LAPACK_LIB")
    if not reference:
        raise SystemExit("Pass an independent OpenBLAS shared library as the second argument or set BISMUTH_LAPACK_LIB.")
    libraries = load(paths[0]), load(reference)
    if hasattr(libraries[1], "bismuth_trim_scratch"):
        raise SystemExit("The reference is a Bismuth library; pass an independent OpenBLAS.")
    return libraries


def ptr(matrix):
    return ct.c_void_p(matrix.ctypes.data) if matrix is not None else ct.c_void_p()


def compare(name, abi, flags, dims, alpha, beta, a, lda, c, ldc, selected):
    results = []
    for lib in (bismuth, reference):
        symbol = f"cblas_{name}" if abi else f"{name}_"
        func = getattr(lib, symbol)
        func.restype = None
        args = [*flags, *dims, alpha, ptr(a), ct.c_int(lda)]
        if beta is not None:
            args.append(beta)
        out = c.copy(order="K")
        args.extend([ptr(out), ct.c_int(ldc)])
        if not abi:
            args = [ct.byref(arg) if not isinstance(arg, ct.c_void_p) else arg for arg in args]
        func(*args)
        np.testing.assert_array_equal(out[~selected], c[~selected], err_msg=symbol)
        results.append(out[selected])
    tol = 2e-5 if name[0] in "sc" else 4e-13
    assert np.isfinite(results[1]).all(), (name, flags, "nonfinite reference")
    np.testing.assert_allclose(*results, atol=tol, rtol=tol, err_msg=f"{name}: {flags}")


def flags(abi, row, *values):
    codes = dict(L=141, R=142, U=121, D=122, N=111, T=112, C=113, E=131, I=132)
    if abi:
        return [ct.c_int(101 if row else 102), *(ct.c_int(codes[v]) for v in values)]
    return [ct.c_char({"D": "L", "E": "N", "I": "U"}.get(v, v).encode()) for v in values]


def padded(rows, cols, dtype, row):
    return np.full((rows + 3, cols + 4), np.nan, dtype=dtype, order="C" if row else "F")


def ld(matrix, row):
    return matrix.shape[int(row)]


def triangle(n, upper):
    return np.triu_indices(n) if upper else np.tril_indices(n)


def samples(shape, complex_):
    data = rng.normal(size=shape)
    return data + 1j * rng.normal(size=shape) if complex_ else data


def trsm(prefix, dtype, real, abi, row):
    complex_ = prefix in "cz"
    m, n = 5, 3
    for side, upper, trans, unit, zero in itertools.product("LR", (False, True),
            "NTC" if complex_ else "NT", (False, True), (False, True)):
        d = m if side == "L" else n
        a = padded(d, d, dtype, row)
        ij = triangle(d, upper)
        a[ij] = 0.1 * samples(len(ij[0]), complex_)
        a[np.arange(d), np.arange(d)] = np.nan if unit else 2
        b = padded(m, n, dtype, row)
        selected = np.zeros(b.shape, bool)
        selected[:m, :n] = True
        if not zero:
            b[selected] = samples(m * n, complex_)
        value = 0 if zero else 0.75
        z = (real * 2)(value, 0 if zero else -0.2)
        alpha = (ct.cast(z, ct.c_void_p) if abi else z) if complex_ else real(value)
        f = flags(abi, row, side, "U" if upper else "D", trans, "I" if unit else "E")
        compare(prefix + "trsm", abi, f, [ct.c_int(m), ct.c_int(n)], alpha, None,
                None if zero else a, ld(a, row), b, ld(b, row), selected)


def rankk(prefix, dtype, real, abi, row):
    hermitian = prefix in "cz"
    for upper, trans, k, alpha, beta in itertools.product(
            (False, True), "NC" if hermitian else "NT", (0, 3), (0.0, 0.75), (0.0, 0.5)):
        n = 5
        ar, ac = (n, k) if trans == "N" else (k, n)
        a = padded(ar, ac, dtype, row)
        a[:ar, :ac] = samples((ar, ac), hermitian)
        c = padded(n, n, dtype, row)
        selected = np.zeros(c.shape, bool)
        selected[triangle(n, upper)] = True
        if beta:
            c[selected] = samples(selected.sum(), hermitian)
            if hermitian:
                c.imag[np.arange(n), np.arange(n)] = np.nan
        f = flags(abi, row, "U" if upper else "D", trans)
        compare(prefix + ("herk" if hermitian else "syrk"), abi, f, [ct.c_int(n), ct.c_int(k)],
                real(alpha), real(beta), a if alpha and k else None, ld(a, row), c, ld(c, row), selected)


if __name__ == "__main__":
    bismuth, reference = load_libraries(sys.argv[1:])
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    rng = np.random.default_rng(1284)
    for prefix, dtype, real in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128),
                                    (ct.c_float, ct.c_double, ct.c_float, ct.c_double)):
        for abi, row in ((False, False), (True, False), (True, True)):
            trsm(prefix, dtype, real, abi, row)
            rankk(prefix, dtype, real, abi, row)
    print("Level-3 CBLAS and Fortran symbols match OpenBLAS")
