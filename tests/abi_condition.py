"""Inverse-norm checks for Fortran and LAPACKE condition-number APIs: exact values and LAPACK's estimates."""
import ctypes as ct
import itertools
import sys

import numpy as np

from abi_lapack import call as fortran, load_pair, unchanged
from abi_lapacke import call as lapacke, guarded


def estimate(lib, prefix, name, opt, factor, norm, layout, mode, n=None):
    if n is None:
        n = len(factor)
    dtype = factor.real.dtype
    result = np.full(1, np.nan, dtype=dtype)
    norm = np.asarray(norm, dtype=dtype)
    storage, lda = guarded(factor, layout)
    before = storage.copy()
    work = np.empty(4 * n + 1, dtype=factor.dtype)
    aux = np.empty(2 * n + 1, dtype=dtype if prefix in "cz" else np.int32)
    if mode == "fortran":
        info = fortran(lib, prefix + name, opt, n, storage, lda, norm, result, work, aux)
    else:
        scalar = (ct.c_float if dtype == np.float32 else ct.c_double)(float(norm))
        fn = prefix + name + ("_work" if mode == "work" else "")
        scratch = (work, aux) if mode == "work" else ()
        info = lapacke(lib, fn, layout, opt, n, storage, lda, scalar, result, *scratch)
    unchanged(storage, before, np.s_[:])
    return info, float(result[0])


def exact(a, ord):
    return float(1 / (np.linalg.norm(a, ord=ord) * np.linalg.norm(np.linalg.inv(a), ord=ord)))


def check(bismuth, reference, prefix, name, opt, a, factor, ord):
    norm = np.linalg.norm(a, ord=ord)
    expected = exact(a.astype(np.complex128 if prefix in "cz" else np.float64), ord)
    rc, ref = estimate(reference, prefix, name, opt, factor, norm, 102, "fortran")
    assert rc == 0 and expected * 0.9 <= ref <= expected * 3.0
    for layout, mode in [(102, "fortran"), (101, "high"), (101, "work"), (102, "high"), (102, "work")]:
        rc, got = estimate(bismuth, prefix, name, opt, factor, norm, layout, mode)
        assert rc == 0, (prefix, name, layout, mode, rc)
        if len(a) <= 16:  # Bismuth is exact here, and otherwise makes the same estimate as LAPACK
            np.testing.assert_allclose(got, expected, rtol=2e-6, atol=0)
        else:
            assert expected * (1 - 1e-5) <= got <= expected * 3.0
            np.testing.assert_allclose(got, ref, rtol=1e-3 if prefix in "sc" else 1e-11, atol=0)


def edges(lib):
    for method, flag in [("gecon", b"1"), ("pocon", b"L")]:
        factor = np.eye(2)
        assert estimate(lib, "d", method, flag, factor, 0, 102, "fortran", n=0) == (0, 1)
        factor[0, 0] = 0
        assert estimate(lib, "d", method, flag, factor, 1, 101, "high") == (0, 0)
        factor[0, 0] = np.nan
        assert estimate(lib, "d", method, flag, factor, 1, 101, "high")[0] == -4
        assert np.isnan(estimate(lib, "d", method, flag, factor, 1, 102, "fortran")[1])
    for scale in [1e-310, 1e-250, 1e300]:
        f = np.eye(2) * scale
        for method, flag, factor in [("gecon", b"I", f), ("pocon", b"U", np.sqrt(f))]:
            info, result = estimate(lib, "d", method, flag, factor, scale, 102, "fortran")
            assert info == 0
            np.testing.assert_allclose(result, 1, rtol=2e-7, atol=0)
    factor = np.diag([1e-300, 1.0])
    _, result = estimate(lib, "d", "gecon", b"1", factor, 1, 102, "fortran")
    np.testing.assert_allclose(result, 1e-300, rtol=2e-7, atol=0)


if __name__ == "__main__":
    bismuth, reference = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    types = zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128))
    for (prefix, dtype), n in itertools.product(types, (12, 21, 150)):
        a = rng.normal(size=(n, n))
        if prefix in "cz":
            a = a + 1j * rng.normal(size=a.shape)
        full = (a + n * np.eye(n)).astype(dtype)
        full[[1, 2]] = full[[2, 1]]
        lu = full.copy(order="F")
        piv = np.empty(n, dtype=np.int32)
        assert fortran(reference, prefix + "getrf", n, n, lu, n, piv) == 0
        for opt, ord in [(b"1", 1), (b"O", 1), (b"I", np.inf)]:
            check(bismuth, reference, prefix, "gecon", opt, full, lu, ord)
        h = (a @ a.conj().T + n * np.eye(n)).astype(dtype)
        rows, cols = np.indices(h.shape)
        for opt, selected in [(b"L", rows >= cols), (b"U", rows <= cols)]:
            chol = np.where(selected, h, np.nan).astype(dtype, order="F")
            assert fortran(reference, prefix + "potrf", opt, n, chol, n) == 0
            check(bismuth, reference, prefix, "pocon", opt, h, chol, 1)
    edges(bismuth)
    print("Bismuth and reference condition ABI checks passed")
