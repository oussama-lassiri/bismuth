"""Check compact factor interchange and solve residuals against LP64 OpenBLAS."""
import sys

import numpy as np

from abi_lapack import call, close, load_pair


def factor(lib, prefix, dl, d, du):
    n = len(d)
    dl, d, du = (v.copy() for v in (dl, d, du))
    du2 = np.empty(max(n - 2, 0), dtype=d.dtype)
    ipiv = np.full(n + 2, -123, dtype=np.int32)
    info = call(lib, prefix + "gttrf", n, dl, d, du, du2, ipiv[1:-1])
    assert ipiv[0] == ipiv[-1] == -123
    return info, (dl, d, du, du2, ipiv[1:-1])


def test(libs, prefix, dtype):
    rng = np.random.default_rng(1168)
    comp = dtype.kind == "c"
    for n in (0, 1, 2, 8, 41):
        dl, d, du = [rng.normal(size=dim).astype(dtype) for dim in (max(0, n - 1), n, max(0, n - 1))]
        dl *= 0.15
        d = 3 + 0.2 * d
        du *= 0.15
        if n > 1:
            dl[0] = 4
            d[0] = 0.125
            du[0] = 1.5
        if comp:
            dl += 0.25j * dl[::-1].copy()
            d -= 0.13j * d[::-1].copy()
            du += 0.75j * du[::-1].copy()
        d[n // 2:] += 1
        fa, fb = [factor(lib, prefix, dl, d, du) for lib in libs]
        assert fa[0] == fb[0] == 0
        for xa, xb in zip(fa[1][:-1], fb[1][:-1]):
            close(xa, xb)
        np.testing.assert_array_equal(fa[1][-1], fb[1][-1])
        if n > 1:
            assert fa[1][-1][0] == 2

        a = np.diag(d) + np.diag(dl, -1) + np.diag(du, 1) if n else np.empty((0, 0), dtype)
        exact = rng.normal(size=(n, 3)).astype(dtype)
        if comp:
            exact += 0.31j * exact[::-1]
        ld = n + 2
        for t, op in (("N", a), ("T", a.T), ("C", a.conj().T)):
            for lib, other in zip(libs, (fb, fa)):
                y = np.full((ld, 3), 123, dtype=dtype, order="F")
                y[:n, :] = op @ exact
                assert call(lib, prefix + "gttrs", t.encode(), n, 3, *other[1], y, ld) == 0
                close(y[:n, :], exact)
                assert np.all(y[n:, :] == 123)
        for lib in libs:
            y = np.full((ld, 3), 123, dtype=dtype, order="F")
            y[:n, :] = a @ exact
            assert call(lib, prefix + "gtsv", n, 3, dl.copy(), d.copy(), du.copy(), y, ld) == 0
            close(y[:n, :], exact)
            assert np.all(y[n:, :] == 123)
        if n:
            zd, zl, zu = (np.zeros_like(v) for v in (d, dl, du))
            sing = [factor(lib, prefix, zl, zd, zu) for lib in libs]
            assert sing[0][0] == sing[1][0] == 1
            for xa, xb in zip(sing[0][1], sing[1][1]):
                np.testing.assert_array_equal(xa, xb)
            y = np.full((ld, 1), 123, dtype=dtype, order="F")
            assert call(libs[0], prefix + "gtsv", n, 1, zl, zd, zu, y, ld) == 1
            assert np.all(y == 123)


def lapacke(libs, prefix, dtype):
    from abi_lapacke import call as call_e
    dl = np.array([4, 0.1, 0.2], dtype=dtype)
    d = np.array([0.125, 3, 5, 6], dtype=dtype)
    du = np.array([1.5, 0.15, 0.1], dtype=dtype)
    a = np.diag(d) + np.diag(dl, -1) + np.diag(du, 1)
    exact = np.arange(8, dtype=np.float64).astype(dtype).reshape(4, 2)
    for lib in libs:
        for suf in ("", "_work"):
            # Physical row-major B with a nontrivial stride.
            b = np.full((4, 3), 123, dtype=dtype)
            b[:, :2] = a @ exact
            assert call_e(lib, prefix + "gtsv" + suf, 101, 4, 2, dl.copy(), d.copy(), du.copy(), b, 3) == 0
            close(b[:, :2], exact)
            assert np.all(b[:, 2] == 123)
            diag = (dl.copy(), d.copy(), du.copy(), np.empty(2, dtype=dtype))
            piv = np.empty(4, dtype=np.int32)
            assert call_e(lib, prefix + "gttrf" + suf, 4, *diag, piv) == 0
            b[:, :2] = a.T @ exact
            assert call_e(lib, prefix + "gttrs" + suf, 101, b"T", 4, 2, *diag, piv, b, 3) == 0
            close(b[:, :2], exact)
            assert np.all(b[:, 2] == 123)


if __name__ == "__main__":
    pair = load_pair(*sys.argv[1:])
    for prefix, dtype in zip("sdcz", (np.dtype(t) for t in (np.float32, np.float64, np.complex64, np.complex128))):
        test(pair, prefix, dtype)
        lapacke(pair, prefix, dtype)
    print("Tridiagonal LAPACK ABI, pivoted factors, and solve interchange match OpenBLAS")
