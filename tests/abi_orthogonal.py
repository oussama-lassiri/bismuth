"""Differential GEQRF/GELQF, ORG/UNG and GELS tests against independent OpenBLAS."""
import sys

import numpy as np

from abi_lapack import call, close, guarded, load_pair, unchanged


def workspace_call(lib, symbol, dtype, run, query):
    work = np.full(1, -999, dtype=dtype)
    assert call(lib, symbol, *query, work, -1) == 0
    assert work.imag[0] == 0 and work.real[0] >= 1
    work = np.empty(int(work.real[0]), dtype=dtype)
    assert call(lib, symbol, *run, work, work.size) == 0


def factor_form(libs, prefix, a, lq):
    m, n = a.shape
    k = min(m, n)
    qrows, qcols = (k, n) if lq else (m, k)
    factor = prefix + ("gelqf" if lq else "geqrf")
    generator = prefix + ("org" if prefix in "sd" else "ung") + ("lq" if lq else "qr")
    for lib, other in zip(libs, reversed(libs)):
        storage = guarded(a)
        before = storage.copy()
        lda = storage.shape[0]
        tau = np.zeros(k, dtype=a.dtype)
        workspace_call(lib, factor, a.dtype, (m, n, storage, lda, tau), (m, n, None, lda, None))
        unchanged(storage, before, np.s_[m:])
        f = storage[:m]
        triangular = np.tril(f[:, :k]) if lq else np.triu(f[:k, :])
        q = guarded(f[:qrows, :qcols])
        qlda = q.shape[0]
        args = (qrows, qcols, k)
        workspace_call(other, generator, a.dtype, (*args, q, qlda, tau), (*args, None, qlda, None))
        unchanged(q, guarded(f[:qrows, :qcols]), np.s_[qrows:])
        q = q[:qrows]
        close(q @ q.conj().T if lq else q.conj().T @ q, np.eye(k))
        close(triangular @ q if lq else q @ triangular, a)


def large_factor(lib, prefix, a):
    m, n = a.shape
    a, tau, work = np.array(a, order="F"), np.empty(n, a.dtype), np.empty(n, a.dtype)
    assert call(lib, prefix + "geqrf", m, n, a, m, tau, work, n) == 0
    return np.triu(a[:n])


def least_squares(libs, prefix, a, b, mode):
    m, n = a.shape
    d = max(m, n)
    op = a if mode == b"N" else a.conj().T
    r = b.shape[1]
    expected, *_ = np.linalg.lstsq(op, b, rcond=None)
    for lib in libs:
        f = guarded(a)
        x = guarded(np.full((d, r), np.nan, dtype=b.dtype))
        x[:op.shape[0]] = b
        lda, ldb = f.shape[0], x.shape[0]
        args = (mode, m, n, r)
        workspace_call(lib, prefix + "gels", a.dtype,
                       (*args, f, lda, x, ldb), (*args, None, lda, None, ldb))
        close(x[:op.shape[1]], expected)
        assert np.isnan(f[m:]).all() and np.isnan(x[d:]).all()


def extremes(lib):
    # The norm is representable, but alpha-beta overflows for the first input
    # without normalized reflector construction.
    for scale in (1e308, 1e-310):
        a = np.array([[1.1, 0.6], [0.2, 1.0], [0.4, -0.5]])
        factor = np.array(a * scale, order="F")
        tau = np.empty(2)
        work = np.empty(2)
        assert call(lib, "dgeqrf", 3, 2, factor, 3, tau, work, 2) == 0
        r = np.triu(factor[:2]) / scale
        assert call(lib, "dorgqr", 3, 2, 2, factor, 3, tau, work, 2) == 0
        close(factor @ r, a)
        close(factor.T @ factor, np.eye(2))
    a = np.eye(2, dtype=np.complex128, order="F") * 1e-310
    b = np.array([3e-310 + 2e-310j, 1e-310 - 4e-310j])
    assert call(lib, "zgels", b"N", 2, 2, 1, a, 2, b, 2, np.empty(4, dtype=a.dtype), 4) == 0
    close(b, [3 + 2j, 1 - 4j])
    # Next to a huge entry a small one keeps its digits, and only the answer itself may overflow.
    a = np.array([[1., 1e308], [0., 1e-200]], order="F")
    assert call(lib, "dgeqrf", 2, 2, a, 2, np.empty(2), np.empty(2), 2) == 0 and a[1, 1] == 1e-200
    for mode, a, b, x in [(b"T", [[8e-101], [6e-101]], [1.2e208, 0.], [9.6e307, 7.2e307]),
                          (b"N", [[1., 1e200], [0., 1e-280]], [1e200, 1e-280], [0., 1.]),
                          (b"N", [[1e-200, 1e-200], [0., 1e-310]], [0., 1e-310], [-1., 1.]),
                          (b"N", [[1., 1.], [0., 1e-310]], [1e-310, 1e-310], [-1., 1.])]:
        a, b = np.array(a, order="F"), np.array(b)
        assert call(lib, "dgels", mode, *a.shape, 1, a, 2, b, 2, np.empty(8), 8) == 0
        close(b / max(x), np.array(x) / max(x))
    # The entries of A and of b span the whole range, and so does the answer. Then a system that overflows on the way,
    # next to an entry that must not vanish when b is made smaller.
    wide = np.array([[1e-200, 0.], [0., 1e200]], order="F"), np.array([1e-310, 1e308]), [1e-110, 1e108]
    a = [[6.970533149892499e+42, -8.380132446989422e-267, -4.0431262353325096e+263],
         [-1.0305748876546361e+43, 1.9264523027425967e-265, -4.614952155325518e+263],
         [1.9678494232061522e+43, -2.8931507573750756e-265, -2.6060815079219965e+263]]
    b = np.array([9.767552435402006e+88, -1.5071890800950906e-219, 7.193728703758092e+307])
    for a, b, x in [wide, (np.array(a, order="F"), b, [3.1337614825892827e+44, -2.4470102128280626e+45, 3.571048269432732e+45])]:
        assert call(lib, "dgels", b"T", len(b), len(b), 1, a, len(b), b, len(b), np.empty(12), 12) == 0
        np.testing.assert_allclose(b, x, rtol=1e-12)
    # A column or a right-hand side is made no smaller than needed, or the last entry would vanish.
    for a, b, x in [([[1., 1e308], [0., 1e-305]], [1e308, 1e-305], [0., 1.]),
                    ([[1e160, 1e160, 0.], [0., 1., 0.], [0., 0., 1e-300]], [0., 1e150, 1e-300], [-1e150, 1e150, 1.]),
                    ([[2.**60, 2.**60, 0.], [0., 1., 0.], [0., 0., 2.**-1073]], [0., 2.**964, 2.**-1073], [-2.**964, 2.**964, 1.]),
                    ([[1e290, 1e290], [0., 1e-320]], [0., 1e-290], [-1e-290 / 1e-320, 1e-290 / 1e-320])]:
        for dtype in float, complex:
            f, v, n = np.array(a, dtype, order="F"), np.array(b, dtype), len(b)
            assert call(lib, "dgels" if dtype is float else "zgels", b"N", n, n, 1, f, n, v, n, np.empty(12, dtype), 12) == 0
            np.testing.assert_allclose(v, x, rtol=1e-12)
    # What a reflector leaves of one column is subnormal, next to a one. Blocks of reflectors would lose it.
    for n in (64, 65):
        a, u = np.eye(n, order="F"), 5e-324
        a[1, 1], a[32, 1], a[0, 32], a[1, 32], a[32, 32] = 3, 4, 1, 3 * u, 3 * u
        b = a[:, 32].copy()
        assert call(lib, "dgels", b"N", n, n, 1, a, n, b, n, np.empty(2 * n), 2 * n) == 0
        assert a[32, 32] == -u
        close(b, np.eye(n)[32])


def validation(lib):
    a = np.full((3, 2), np.nan, order="F")
    work = np.empty(2)
    assert call(lib, "dorgqr", 3, 2, 0, a, 3, None, work, 2) == 0
    close(a, np.eye(3)[:, :2])
    assert call(lib, "dorgqr", 2, 3, 0, a, 3, None, work, 2) == -2
    assert call(lib, "dgeqrf", 3, 2, a, 3, None, work, 1) == -7
    a = np.array([[1., 0.], [0., 0.], [0., 0.]], order="F")
    b = np.ones(3)
    assert call(lib, "dgels", b"N", 3, 2, 1, a, 3, b, 3, np.empty(4), 4) == 2


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for prefix, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        # Beyond 64 columns, blocks of reflectors are applied at once, unless the numbers are too large for that.
        for m, n, scale in [(7, 4, 1), (4, 7, 1), (4, 4, 1), (1, 1, 1), (131, 97, 1), (97, 131, 1), (100, 80, 1e200)]:
            if scale > 1 and prefix in "sc":
                continue
            a = rng.normal(size=(m, n))
            b = rng.normal(size=(max(m, n), 3))
            if prefix in "cz":
                a = a + 1j * rng.normal(size=a.shape)
                b = b + 1j * rng.normal(size=b.shape)
            a, b = a.astype(dtype), b.astype(dtype)
            if scale > 1:
                huge = [large_factor(libraries[0], prefix, f * a) / f for f in (scale, 1)]
                close(*huge)
                continue
            for lq in (False, True):
                factor_form(libraries, prefix, a, lq)
            least_squares(libraries, prefix, a, b[:m], b"N")
            least_squares(libraries, prefix, a, b[:n], b"T" if prefix in "sd" else b"C")
    extremes(libraries[0])
    validation(libraries[0])
    print("Bismuth and reference orthogonal LAPACK ABI checks passed")
