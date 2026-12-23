#!/usr/bin/env python3
"""Verify LAPACK signed pivot formats by exchanging factors and solvers."""
from abi_level3 import ct, itertools, np, sys, load_libraries, ptr

rng = np.random.default_rng(2029)


def call(lib, entry, uplo, n, a, piv, b=None, query=False):
    func = getattr(lib, entry + "_")
    func.restype = None
    c, narg, lda, info = ct.c_char(uplo), ct.c_int(n), ct.c_int(a.shape[0]), ct.c_int(-999)
    work = np.full(1, np.nan, dtype=a.dtype)
    args = [c, narg]
    if b is not None:
        args.append(ct.c_int(b.shape[1]))
    args += [ptr(a) if not query else ptr(None), lda, ptr(piv) if not query else ptr(None)]
    if b is not None:
        args += [ptr(b) if not query else ptr(None), ct.c_int(b.shape[0])]
    if not entry.endswith("trs"):
        args += [ptr(work), ct.c_int(-1 if query else work.size)]
    func(*[v if isinstance(v, ct.c_void_p) else ct.byref(v) for v in [*args, info]])
    if query:
        assert info.value == 0 and work[0].real >= 1
    return info.value


def verify(prefix, dtype, upper, case):
    n = 75 if case in ("blocked", "unconditioned") else 9
    p = "sy" if prefix in "sd" else "he"
    uplo = b"U" if upper else b"L"
    exact = rng.normal(size=(n, 3)).astype(dtype)
    h = rng.normal(size=(n, n)).astype(dtype)
    if prefix in "cz":
        h += 1j*rng.normal(size=h.shape)
        exact += 1j*rng.normal(size=exact.shape)
    h += h.conj().T
    if case == "blocked":
        q, _ = np.linalg.qr(h)
        eig = np.linspace(0.5, 2.0, n)
        eig[::2] *= -1
        h = ((q * eig) @ q.conj().T).astype(dtype)
    if case == "singular":
        h[:] = 0
    if case == "pivot":
        h[:] = np.eye(n, dtype=dtype) * 2
        h[0, 0] = h[-1, -1] = 0
        h[0, -1] = 3+2j if prefix in "cz" else 3
        h[-1, 0] = h[0, -1].conj()
    a = np.full((n+3, n), np.nan, dtype=dtype, order="F")
    b = np.full((n+2, 3), np.nan, dtype=dtype, order="F")
    idx = np.triu_indices(n) if upper else np.tril_indices(n)
    a[idx] = h[idx]
    if prefix in "cz":
        a.imag[np.diag_indices(n)] = np.nan
    b[:n] = h @ exact
    guard = np.ones(a.shape, bool); guard[idx] = False
    tol = 2e-4 if prefix in "sc" else 8e-12
    todo = (bismuth, reference)
    for lib in todo:
        af = a.copy(order="F")
        piv = np.full(n, -100, dtype=np.int32)
        call(lib, prefix+p+"trf", uplo, n, af, piv, query=True)
        status = call(lib, prefix+p+"trf", uplo, n, af, piv)
        assert np.isnan(af[guard]).all() and np.all((0 < np.abs(piv)) & (np.abs(piv) <= n))
        if case == "singular":
            assert status == (n if upper else 1)
            bf = b.copy(order="F")
            assert call(lib, prefix+p+"sv", uplo, n, af, piv, bf) == status
            np.testing.assert_array_equal(bf, b)
            continue
        assert status == 0, (prefix, upper, case, status)
        if case == "pivot":
            assert (piv < 0).sum() == 2, piv
        for solver in todo:
            bf = b.copy(order="F")
            assert call(solver, prefix+p+"trs", uplo, n, af, piv, bf) == 0
            if case != "unconditioned":
                np.testing.assert_allclose(bf[:n], exact, rtol=tol, atol=tol, err_msg=f"{prefix}: {upper=} {case=}")
            error = np.linalg.norm(h @ bf[:n] - b[:n]) / (np.linalg.norm(h) * np.linalg.norm(bf[:n]))
            assert error < (2e-6 if prefix in "sc" else 2e-14)
            np.testing.assert_array_equal(bf[n:], b[n:])
        if case not in ("blocked", "unconditioned"):
            af, bf = a.copy(order="F"), b.copy(order="F")
            call(lib, prefix+p+"sv", uplo, n, af, piv, bf, query=True)
            assert call(lib, prefix+p+"sv", uplo, n, af, piv, bf) == 0
            np.testing.assert_allclose(bf[:n], exact, rtol=tol, atol=tol)


def range_limits():
    """1e308 - 1e308 - 1e308 stays in the range, 1e308 + 1e308 does not."""
    for prefix, dtype in (("dsy", np.float64), ("zhe", np.complex128)):
        a = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 0]], dtype, order="F")
        b, piv = np.array([[1e308], [0], [0]], dtype, order="F"), np.zeros(3, np.int32)
        assert call(bismuth, prefix + "trf", b"L", 3, a, piv) == 0 == call(bismuth, prefix + "trs", b"L", 3, a, piv, b)
        np.testing.assert_allclose(b[:, 0] / 1e308, [-1, 1, 1], rtol=1e-15)


if __name__ == "__main__":
    bismuth, reference = load_libraries(sys.argv[1:])
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for prefix, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        for upper, case in itertools.product((False, True), ("pivot", "random", "blocked", "unconditioned", "singular")):
            verify(prefix, dtype, upper, case)
    range_limits()
    print("Bunch–Kaufman factors and solvers interoperate with OpenBLAS for both triangles")
