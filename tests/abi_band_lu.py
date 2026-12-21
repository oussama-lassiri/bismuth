"""LAPACK band LU factor interchange without reading unwritten PBLAS fill rows."""
import sys

import numpy as np

from abi_lapack import call, close, load_pair


def band_storage(a, kl, ku):
    m, n = a.shape
    ld = 2 * kl + ku + 3
    ab = np.full((ld, n), np.nan, dtype=a.dtype, order="F")
    for j in range(n):
        for i in range(max(0, j - ku), min(m, j + kl + 1)):
            ab[kl + ku + i - j, j] = a[i, j]
    ab[-2:, :] = 871
    return ab


def factor(lib, prefix, a, kl, ku):
    m, n = a.shape
    ab = band_storage(a, kl, ku)
    piv = np.full(min(m, n) + 2, -321, dtype=np.int32)
    info = call(lib, prefix + "gbtrf", m, n, kl, ku, ab, ab.shape[0], piv[1:-1])
    assert piv[0] == piv[-1] == -321
    assert np.all(ab[-2:, :] == 871)
    return info, ab, piv[1:-1]


def matrix(m, n, kl, ku, dtype, rng):
    a = rng.normal(size=(m, n)).astype(dtype) * 0.1
    if dtype.kind == "c":
        a += 0.15j * a[::-1, ::-1].copy()
    a = np.tril(np.triu(a, -kl), ku)
    for i in range(min(m, n)):
        a[i, i] += 3
    if m > 1 and n > 1 and kl and ku:
        a[0, 0], a[1, 0], a[0, 1] = 0.125, 4, 2
    return a


def compare_factors(m, n, kl, ku, lhs, rhs):
    assert lhs[0] == rhs[0]
    np.testing.assert_array_equal(lhs[2], rhs[2])
    if lhs[0] != 0:
        return
    kv = kl + ku
    for j in range(n):
        lo, hi = max(0, j - kv), min(m, j + kl + 1)
        if lo < hi:
            idx = np.arange(lo, hi) + kv - j
            close(lhs[1][idx, j], rhs[1][idx, j])


def test(libs, prefix, dtype):
    rng = np.random.default_rng(411)
    for m, n, kl, ku in [(0, 3, 0, 0), (1, 1, 0, 0), (8, 8, 2, 1), (12, 12, 0, 2),
                           (10, 10, 3, 0), (8, 11, 3, 2), (11, 8, 3, 2), (50, 50, 7, 5)]:
        a = matrix(m, n, kl, ku, dtype, rng)
        f = [factor(lib, prefix, a, kl, ku) for lib in libs]
        compare_factors(m, n, kl, ku, *f)
        if m != n:
            continue
        x = rng.normal(size=(n, 3)).astype(dtype)
        if dtype.kind == "c":
            x += 0.2j * x[::-1].copy()
        ld = n + 2
        for trans, a_op in ((b"N", a), (b"T", a.T), (b"C", a.conj().T)):
            for lib, other in zip(libs, f[::-1]):
                b = np.full((ld, 3), 927, dtype=dtype, order="F")
                b[:n, :] = a_op @ x
                _, ab, piv = other
                assert call(lib, prefix + "gbtrs", trans, n, kl, ku, 3, ab, ab.shape[0], piv, b, ld) == 0
                close(b[:n, :], x)
                assert np.all(b[n:, :] == 927)
        for lib in libs:
            ab, piv = band_storage(a, kl, ku), np.empty(n, dtype=np.int32)
            b = np.full((ld, 3), 927, dtype=dtype, order="F")
            b[:n, :] = a @ x
            assert call(lib, prefix + "gbsv", n, kl, ku, 3, ab, ab.shape[0], piv, b, ld) == 0
            close(b[:n, :], x)
            assert np.all(b[n:, :] == 927)
    a = np.diag(np.array([2, 0, 4], dtype=dtype))
    assert [factor(lib, prefix, a, 1, 1)[0] for lib in libs] == [2, 2]


def lapacke(libs, prefix, dtype):
    from abi_lapacke import call as call_e
    n, kl, ku = 6, 2, 1
    height = 2 * kl + ku + 1
    a = matrix(n, n, kl, ku, dtype, np.random.default_rng(42))
    x = np.arange(12, dtype=np.float64).astype(dtype).reshape(n, 2)
    for lib in libs:
        for suf in ("", "_work"):
            # LAPACKE uses the band-storage array in row-major order, with padded rows.
            ab = np.full((height, n + 2), 411, dtype=dtype)
            ab[:, :n] = np.nan_to_num(band_storage(a, kl, ku)[:height, :], nan=0.0)
            piv = np.empty(n, dtype=np.int32)
            rhs = np.full((n, 3), 335, dtype=dtype)
            rhs[:, :2] = a @ x
            assert call_e(lib, prefix + "gbsv" + suf, 101, n, kl, ku, 2, ab, n + 2, piv, rhs, 3) == 0
            close(rhs[:, :2], x)
            assert np.all(rhs[:, 2] == 335) and np.all(ab[:, n:] == 411)
            ab[:, :n] = np.nan_to_num(band_storage(a, kl, ku)[:height, :], nan=0.0)
            assert call_e(lib, prefix + "gbtrf" + suf, 101, n, n, kl, ku, ab, n + 2, piv) == 0
            rhs[:, :2] = a.conj().T @ x
            assert call_e(lib, prefix + "gbtrs" + suf, 101, b"C", n, kl, ku, 2, ab, n + 2, piv, rhs, 3) == 0
            close(rhs[:, :2], x)
            assert np.all(rhs[:, 2] == 335) and np.all(ab[:, n:] == 411)


if __name__ == "__main__":
    libs = load_pair(*sys.argv[1:])
    for prefix, dtype in zip("sdcz", (np.dtype(t) for t in (np.float32, np.float64, np.complex64, np.complex128))):
        test(libs, prefix, dtype)
        lapacke(libs, prefix, dtype)
    print("General band LU, solve interchange and poisoned padding match OpenBLAS")
