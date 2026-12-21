#!/usr/bin/env python3
"""Verify Fortran SYGV/HEGV over all three definite eigenproblems."""
from abi_level3 import ct, itertools, np, Path, sys, load, ptr

rng = np.random.default_rng(349)


def solve(lib, family, itype, upper, vectors, a, b, w, dtype, n, lda, api):
    job = ct.c_char(b"V" if vectors else b"N")
    uplo = ct.c_char(b"U" if upper else b"L")
    info = ct.c_int(-999)
    rwork = np.zeros(3*n, dtype=w.dtype)
    if api not in ("f77", "row_work", "col_work"):
        func = getattr(lib, "LAPACKE_" + family)
        func.restype = ct.c_int
        layout = ct.c_int(101 if api == "row" else 102)
        return func(layout, ct.c_int(itype), job, uplo, ct.c_int(n), ptr(a), ct.c_int(lda), ptr(b), ct.c_int(lda), ptr(w))
    func = getattr(lib, family + "_" if api == "f77" else "LAPACKE_" + family + "_work")
    func.restype = None if api == "f77" else ct.c_int

    def call(a, b, w, work, lwork):
        args = [ct.c_int(itype), job, uplo, ct.c_int(n), ptr(a), ct.c_int(lda),
                ptr(b), ct.c_int(lda), ptr(w), ptr(work), ct.c_int(lwork)]
        if dtype.kind == "c":
            args.append(ptr(rwork))
        if api != "f77":
            return func(ct.c_int(101 if api == "row_work" else 102), *args)
        func(*[v if isinstance(v, ct.c_void_p) else ct.byref(v) for v in [*args, info]])
        return info.value
    work = np.full(1, np.nan, dtype=dtype)
    assert call(None, None, None, work, -1) == 0
    work = np.full(int(work[0].real), np.nan, dtype=dtype)
    return call(a, b, w, work, work.size)


def check(family, dtype, itype, upper, vectors, invalid, api):
    n, lda = 7, 11
    complex_ = dtype.kind == "c"
    x, y = (rng.normal(size=(n, n)) for _ in range(2))
    if complex_:
        x = x + 1j*rng.normal(size=(n, n))
        y = y + 1j*rng.normal(size=(n, n))
    h = (x + x.conj().T).astype(dtype)
    p = (np.eye(n) + y @ y.conj().T).astype(dtype)
    if invalid:
        p[0, 0] = -1
    idx = np.triu_indices(n) if upper else np.tril_indices(n)
    spectra = []
    row = api.startswith("row")
    for lib in (bismuth, reference):
        a = np.full((n, lda) if row else (lda, n), np.nan, dtype=dtype, order="C" if row else "F")
        b = a.copy(order="K")
        a[idx], b[idx] = h[idx], p[idx]
        if complex_ and (lib is bismuth or api not in ("row", "col")):
            a.imag[np.diag_indices(n)] = b.imag[np.diag_indices(n)] = np.nan
        w = np.full(n, np.nan, dtype=a.real.dtype)
        info = solve(lib, family, itype, upper, vectors, a, b, w, dtype, n, lda, api)
        assert info == (n + 1 if invalid else 0), (family, itype, upper, vectors, invalid, info, api)
        guard = np.ones(a.shape, bool); guard[:n,:n] = False
        assert np.isnan(a[guard]).all() and np.isnan(b[guard]).all()
        if invalid:
            continue
        spectrum = float(np.linalg.norm(h)) * (float(np.linalg.norm(p)) if itype != 1 else 1)
        tol = 2e-5 if a.real.itemsize == 4 else 6e-13
        chol = np.triu(b[:n,:n]) if upper else np.tril(b[:n,:n])
        np.testing.assert_allclose(chol.conj().T @ chol if upper else chol @ chol.conj().T, p, atol=tol)
        if vectors:
            v = a[:n,:n]
            lhs, rhs = {1: (h @ v, (p @ v)*w), 2: (h @ (p @ v), v*w), 3: (p @ (h @ v), v*w)}[itype]
            np.testing.assert_allclose(lhs/spectrum, rhs/spectrum, atol=tol)
            metric = p @ v if itype != 3 else np.linalg.solve(p, v)
            np.testing.assert_allclose(v.conj().T @ metric, np.eye(n), atol=tol)
        spectra.append(w / spectrum)
    if not invalid:
        np.testing.assert_allclose(*spectra, atol=tol, rtol=tol)


def errors():
    fn = bismuth.LAPACKE_dsygv
    fn.restype = ct.c_int
    a = np.eye(2, dtype=np.float64)
    b = a.copy()
    w = np.zeros(2, dtype=np.float64)
    base = [ct.c_int(101), ct.c_int(1), ct.c_char(b"N"), ct.c_char(b"U"), ct.c_int(2)]
    matrices = [ptr(a), ct.c_int(2), ptr(b), ct.c_int(2), ptr(w)]
    assert fn(base[0], ct.c_int(4), *base[2:], *matrices) == -2
    assert fn(*base, ptr(a), ct.c_int(1), *matrices[2:]) == -7
    a[0,1] = np.nan
    assert fn(*base, *matrices) == -6
    a[0,1], b[0,1] = 0, np.nan
    assert fn(*base, *matrices) == -8
    np.testing.assert_array_equal(w, [0,0])


if __name__ == "__main__":
    bismuth = load(sys.argv[1])
    reference = load(sys.argv[2] if len(sys.argv) > 2 else Path.home() / ".local/opt/openblas-0.3.34-lapack/lib/libopenblas.so")
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for family, dtype in zip(("ssygv", "dsygv", "chegv", "zhegv"), (np.float32, np.float64, np.complex64, np.complex128)):
        for itype, upper, vectors, invalid, api in itertools.product((1, 2, 3), (False, True), (False, True), (False, True),
                                                                    ("f77", "row", "col", "row_work", "col_work")):
            check(family, np.dtype(dtype), itype, upper, vectors, invalid, api)
    errors()
    print("SYGV/HEGV match OpenBLAS for all problem types, both triangles, and failed Cholesky")
