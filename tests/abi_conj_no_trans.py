"""Check the OpenBLAS conjugation-without-transposition extension where accepted."""
import ctypes as ct
import sys

import numpy as np

from abi_lapack import call as lapack, load_pair


def ptr(x):
    return ct.c_void_p(x.ctypes.data)


def f77(lib, name, *args):
    fn = getattr(lib, name + "_")
    fn.restype = None
    fn(*(ct.byref(ct.c_int(x)) if isinstance(x, int) else ptr(x)
         if isinstance(x, np.ndarray) else ct.c_char_p(x) for x in args))


def compare(real, expected):
    np.testing.assert_allclose(real, expected, rtol=2e-6, atol=2e-6)


def real_level3(libs):
    for p, dtype, c_scalar in (("s", np.float32, ct.c_float), ("d", np.float64, ct.c_double)):
        a = np.array([[2, 0, 0], [1, 3, 0], [3, 2, 4]], dtype=dtype, order="F")
        expected = np.arange(6, dtype=dtype).reshape(3, 2)
        alpha = np.array([1], dtype=dtype)
        for lib in libs:
            for fortran in (False, True):
                b = np.array(a @ expected, order="F")
                if fortran:
                    f77(lib, p + "trsm", b"L", b"L", b"r", b"N", 3, 2, alpha, a, 3, b, 3)
                else:
                    getattr(lib, "cblas_" + p + "trsm")(102, 141, 122, 114, 131, 3, 2,
                                                        c_scalar(1), ptr(a), 3, ptr(b), 3)
                compare(b, expected)
            c = np.full((3, 3), 91, dtype=dtype, order="F")
            getattr(lib, "cblas_" + p + "syrk")(102, 122, 114, 3, 2, c_scalar(1), ptr(a), 3,
                                                c_scalar(0), ptr(c), 3)
            lower = np.tril_indices(3)
            compare(c[lower], (a[:, :2] @ a[:, :2].T)[lower])
            assert np.all(c[np.triu_indices(3, 1)] == 91)
        # Vendor F77 SYRK and LAPACK GETRS do not admit 'R'.
        c = np.full((3, 3), 91, dtype=dtype, order="F")
        f77(libs[0], p + "syrk", b"L", b"R", 3, 2, alpha, a, 3, alpha, c, 3)
        assert np.all(c == 91)
        assert lapack(libs[0], p + "getrs", b"R", 3, 1, a, 3, np.arange(1, 4, dtype=np.int32), c, 3) == -1


def level2(libs):
    for p, dtype in (("s", np.float32), ("d", np.float64), ("c", np.complex64), ("z", np.complex128)):
        a = np.array([[2, 0, 0], [1, 3, 0], [0, 2, 4]], dtype=dtype, order="F")
        if p in "cz":
            a += 0.25j * a
        band = np.array([[a[0, 0], a[1, 1], a[2, 2]], [a[1, 0], a[2, 1], 0]], dtype=dtype, order="F")
        packed = np.concatenate((a[:, 0], a[1:, 1], a[2:, 2]))
        x = np.arange(1, 4, dtype=dtype)
        want = a.conj() @ x
        alpha, beta = np.array([1], dtype=dtype), np.array([0], dtype=dtype)
        for lib in libs:
            y = np.full(3, np.nan, dtype=dtype)
            f77(lib, p + "gemv", b"R", 3, 3, alpha, a, 3, x, 1, beta, y, 1)
            compare(y, want)
            y.fill(np.nan)
            f77(lib, p + "gbmv", b"r", 3, 3, 1, 0, alpha, band, 2, x, 1, beta, y, 1)
            compare(y, want)
            for family, args in (("tr", (3, a, 3)), ("tb", (3, 1, band, 2)), ("tp", (3, packed))):
                y = x.copy()
                f77(lib, p + family + "mv", b"L", b"R", b"N", *args, y, 1)
                compare(y, want)
                f77(lib, p + family + "sv", b"L", b"r", b"N", *args, y, 1)
                compare(y, x)


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    real_level3(libraries)
    level2(libraries)
    print("CBLAS 114 and F77 R agree with OpenBLAS; strict SYRK and LAPACK flags are unchanged")
