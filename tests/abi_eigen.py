#!/usr/bin/env python3
"""Verify SYEV/HEEV and LAPACKE wrappers against an independent OpenBLAS."""
from abi_level3 import ct, itertools, np, sys, load_libraries, ptr

rng = np.random.default_rng(550)


def call(lib, family, api, n, upper, vectors, a, w, work, lwork, rwork, lda=None):
    row = api.startswith("row")
    lda = lda if lda is not None else a.shape[int(row)]
    job = ct.c_char(b"V" if vectors else b"N")
    uplo = ct.c_char(b"U" if upper else b"L")
    integer = ct.c_int64 if lib is bismuth and ilp64 else ct.c_int
    data = [integer(n), ptr(a), integer(lda), ptr(w)]
    workspace = [ptr(work), integer(lwork)] + ([ptr(rwork)] if family[0] in "cz" else [])
    if api == "f77":
        func = getattr(lib, family + "_")
        func.restype = None
        info = integer(-999)
        func(*[v if isinstance(v, ct.c_void_p) else ct.byref(v)
               for v in [job, uplo, *data, *workspace, info]])
        return info.value
    is_work = api.endswith("work")
    func = getattr(lib, "LAPACKE_" + family + ("_work" if is_work else ""))
    func.restype = integer
    return func(ct.c_int(101 if row else 102), job, uplo, *data, *(workspace if is_work else []))


def verify(family, dtype, api, upper, vectors, n, case):
    complex_ = dtype.kind == "c"
    x = rng.normal(size=(n, n))
    if complex_:
        x = x + 1j*rng.normal(size=(n, n))
    h = (x + x.conj().T) / 2
    if case == "repeated":
        h = np.diag(np.resize([2, -1, 0, 2, -1], n))
    if case == "zero":
        h = np.zeros_like(h)
    if case == "scaled":
        h *= 1e-27 if dtype.itemsize // (2 if complex_ else 1) == 4 else 1e290
    h = h.astype(dtype)
    scale = np.max(np.abs(h)) or 1
    row = api.startswith("row")
    lda = n + 4
    out = []
    for lib in (bismuth, reference):
        a = np.full((n, lda) if row else (lda, n), np.nan, dtype=dtype, order="C" if row else "F")
        idx = np.triu_indices(n) if upper else np.tril_indices(n)
        if lib is reference and not api.endswith("work") and api != "f77":
            # Vendor high-level NaN checks may inspect diagonal imaginary storage.
            a[:n, :n] = h
        else:
            a[idx] = h[idx]
        if lib is bismuth and complex_:
            a.imag[np.diag_indices(n)] = np.nan
        original = a.copy()
        guard = np.ones(a.shape, bool); guard[:n, :n] = False
        w = np.full(n + 2, np.nan, dtype=a.real.dtype)
        work, rwork = np.full(1, np.nan, dtype=dtype), np.zeros(3*n, dtype=a.real.dtype)
        if api == "f77" or api.endswith("work"):
            assert call(lib, family, api, n, upper, vectors, None, None, work, -1, rwork, lda) == 0
            work = np.full(int(work[0].real), np.nan, dtype=dtype)
        status = call(lib, family, api, n, upper, vectors, a, w, work, work.size, rwork)
        assert status == 0, (family, api, upper, vectors, case, status)
        assert np.all(np.diff(w[:n]) >= 0)
        assert np.isnan(a[guard]).all() and np.isnan(w[n:]).all()
        tol = 2e-5 if a.real.itemsize == 4 else 5e-13
        if vectors:
            v = a[:n, :n]
            np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=tol)
            np.testing.assert_allclose((h / scale) @ v, v * (w[:n] / scale), atol=tol)
        elif lib is bismuth:
            np.testing.assert_array_equal(a, original)
        out.append(w[:n] / scale)
    np.testing.assert_allclose(*out, atol=tol, rtol=tol)


def tiny_block():
    """The phase of the smallest complex numbers, next to a large eigenvalue that forbids scaling the matrix."""
    tiny = complex(5e-324, 5e-324)
    for upper in (False, True):
        a, w = np.zeros((3, 3), np.complex128, order="F"), np.empty(3)
        a[0, 1], a[1, 0], a[2, 2] = tiny, tiny.conjugate(), 1
        assert call(bismuth, "zheev", "col", 3, upper, True, a, w, None, 0, None) == 0
        np.testing.assert_allclose(a.conj().T @ a, np.eye(3), atol=1e-15)


def large_queries():
    for name, dtype, factor in (("ssyev", np.float32, 3), ("dsyev", np.float64, 3),
                                ("cheev", np.complex64, 2), ("zheev", np.complex128, 2)):
        n = (1 << 53) + 1 if ilp64 else (1 << 26) + 1
        for api in ("f77", "row_work", "col_work"):
            work = np.full(2, np.nan, dtype=dtype)
            assert call(bismuth, name, api, n, True, True, None, None, work, -1, None, n) == 0
            assert int(work[0].real) >= n*factor - 1 and np.isnan(work[1])


if __name__ == "__main__":
    ilp64 = "--ilp64" in sys.argv
    paths = [arg for arg in sys.argv[1:] if arg != "--ilp64"]
    bismuth, reference = load_libraries(paths)
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for family, dtype in zip(("ssyev", "dsyev", "cheev", "zheev"), (np.float32, np.float64, np.complex64, np.complex128)):
        for api, upper, vectors, case in itertools.product(
                ("f77", "col", "row", "col_work", "row_work"), (False, True), (False, True),
                ("random", "repeated", "zero", "scaled")):
            verify(family, np.dtype(dtype), api, upper, vectors, 9, case)
    large_queries()
    tiny_block()
    print("SYEV/HEEV values, eigenvectors, layout guards, and workspace queries passed")
