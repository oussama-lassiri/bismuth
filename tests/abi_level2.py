#!/usr/bin/env python3
"""Compare matrix-vector CBLAS and Fortran symbols with OpenBLAS; NaN fills every cell that must not be read."""
from abi_level1 import TYPES, LIBS, random, vector, size, same
from abi_level3 import ct, itertools, np, sys, flags, ld, load_libraries, padded, ptr

ABIS = ((False, False), (True, False), (True, True))  # Fortran, CBLAS column-major, CBLAS row-major
SHAPES = (*((n, 40 - n) for n in range(41)), (1, 1), (2, 2), (33, 32), (65, 129))
STRIDES = ((1, 1), (2, 3), (-1, 1), (1, -2), (-3, -2))
WEIGHTS = ((0.75, 0), (1, 1), (-0.75 + 0.4j, 0.5), (0, 0.5))


def scalar(dtype, real, v):
    return np.array([v], dtype) if dtype.kind == "c" else real(v.real)


def matrix_vector(name, abi, opts, dims, a, stored, dtype, real, tol, shape):
    """y = alpha op(A) x + beta y, where stored is the matrix in the layout that name takes."""
    for trans, (ix, iy), (al, be) in itertools.product("NTC", STRIDES, WEIGHTS):
        rows, cols = shape if trans == "N" else shape[::-1]
        al, be = (al, be) if dtype.kind == "c" else (al.real, be)
        x, y = vector(dtype, cols, ix), vector(dtype, rows, iy)
        if not al:
            x = np.full_like(x, np.nan)
        read = a if al else np.full_like(a, np.nan)  # alpha 0 must not read the matrix
        if not be:
            y = np.full_like(y, np.nan)
        bound = tol * (abs(be) * size(y) + abs(al) * cols * size(a) * size(x))
        args = [*opts(trans), *dims, scalar(dtype, real, al), read, ld(a, stored), x, ix, scalar(dtype, real, be), y, iy]
        same(name, abi, args, bound)


def dense(prefix, dtype, real, tol, abi, row):
    for m, n in SHAPES:
        a = padded(m, n, dtype, row)
        a[:m, :n] = random((m, n), dtype)
        matrix_vector(prefix + "gemv", abi, lambda t: flags(abi, row, t), [m, n], a, row, dtype, real, tol, (m, n))


def band_storage(values, kl, ku, dtype, row):
    """The BLAS band layout of the matrix `values`; cells outside the band are NaN."""
    m, n = values.shape
    ab = padded(m, kl + ku + 1, dtype, row) if row else padded(kl + ku + 1, n, dtype, row)
    for i, j in np.ndindex(m, n):
        if -kl <= j - i <= ku:
            ab[(i, kl + j - i) if row else (ku + i - j, j)] = values[i, j]
    return ab


def band(prefix, dtype, real, tol, abi, row):
    for (m, n), (kl, ku) in itertools.product((*SHAPES[::3], SHAPES[-1]), ((0, 0), (2, 0), (0, 3), (3, 2), (40, 40))):
        ab = band_storage(random((m, n), dtype), kl, ku, dtype, row)
        matrix_vector(prefix + "gbmv", abi, lambda t: flags(abi, row, t), [m, n, kl, ku], ab, row, dtype, real, tol, (m, n))


def rank_one(prefix, dtype, real, tol, abi, row):
    for (m, n), (ix, iy), al in itertools.product(SHAPES, STRIDES, (0, 1, -0.75 + 0.4j)):
        al = al if dtype.kind == "c" else al.real
        a = padded(m, n, dtype, row)
        a[:m, :n] = random((m, n), dtype)
        x, y = vector(dtype, m, ix), vector(dtype, n, iy)
        if not al:
            x, y = np.full_like(x, np.nan), np.full_like(y, np.nan)
        bound = tol * (size(a) + abs(al) * size(x) * size(y))
        for kind in ("geru", "gerc") if dtype.kind == "c" else ("ger",):
            args = [*flags(abi, row), m, n, scalar(dtype, real, al), x, ix, y, iy, a, ld(a, row)]
            same(prefix + kind, abi, args, bound)


def triangular(prefix, dtype, real, tol, abi, row):
    for n, upper, unit in itertools.product((*range(41), 65, 129), (True, False), (False, True)):
        keep = np.triu(np.ones((n, n), bool)) if upper else np.tril(np.ones((n, n), bool))
        t = np.where(keep, random((n, n), dtype) / max(n, 1), np.nan).astype(dtype)  # small off the diagonal
        np.fill_diagonal(t, np.nan if unit else 2 + (0.5j if dtype.kind == "c" else 0))
        a = padded(n, n, dtype, row)
        a[:n, :n] = t
        packed = t[keep] if row else t.T[keep.T]
        layouts = [("tr", [n], [a, ld(a, row)]), ("tp", [n], [packed])]
        for k in (0, n // 3, n + 2):
            ab = band_storage(t, 0 if upper else k, k if upper else 0, dtype, row)
            layouts.append(("tb", [n, k], [ab, ld(ab, row)]))
        for (family, dims, stored), trans, inc, kind in itertools.product(layouts, "NTC", (1, -2, 3), ("mv", "sv")):
            x = vector(dtype, n, inc)
            args = [*flags(abi, row, "U" if upper else "D", trans, "I" if unit else "E"), *dims, *stored, x, inc]
            same(prefix + family + kind, abi, args, tol * 8 * size(x))


def long_vectors(prefix, dtype, real, tol):
    """Longer than the parts in which a product is formed; the band crosses their borders."""
    for m, n, kl, ku in ((5000, 3, None, None), (5000, 4999, 2, 3), (4097, 4200, 100, 0)):
        dense = kl is None
        a = random((m if dense else kl + ku + 1, n), dtype).copy(order="F")
        dims, name = ([m, n], "gemv") if dense else ([m, n, kl, ku], "gbmv")
        matrix_vector(prefix + name, True, lambda t: flags(True, False, t), dims, a, False, dtype, real, tol, (m, n))


def range_limits():
    """1e308 - 1e308 - 1e308 stays in the range, 1e308 + 1e308 does not."""
    a, x = np.array([[1., 0, 0], [0, 1, 0], [1, 1, 1]]), np.full(3, 1e308)
    LIBS[0].cblas_dtrsv(101, 122, 111, 131, 3, ptr(a), 3, ptr(x), 1)
    assert (x == [1e308, 1e308, -1e308]).all()
    # The product of any two factors, or a partial sum, can leave the range although the result does not.
    for f, trans in itertools.product((2.**660, 2.**-660), (111, 112)):
        for a, x, al in (1 / f, f, f), (f, 1 / f, f), (f, f, 1 / f):
            a, x, y, one = np.full(4, a), np.array([x, 0]), np.ones(2), np.ones(1, complex)
            LIBS[0].cblas_dgemv(102, trans, 2, 2, ct.c_double(al), ptr(a), 2, ptr(x), 1, ct.c_double(0), ptr(y), 1)
            z, u, v, al = np.array(a * 1j), np.array(x + 0j), np.ones(2, complex), np.array([al + 0j])
            LIBS[0].cblas_zgemv(102, trans, 2, 2, ptr(al), ptr(z), 2, ptr(u), 1, ptr(one), ptr(v), 1)
            assert (y == f).all() and (v == 1 + f * 1j).all(), (f, trans, y, v)
    for sign, trans in itertools.product((1, -1), (111, 112)):
        a, x, y = np.ones(4), np.array([1e308, -sign * 1e308]), np.full(2, sign * 1e308)
        LIBS[0].cblas_dgemv(102, trans, 2, 2, ct.c_double(1), ptr(a), 2, ptr(x), 1, ct.c_double(1), ptr(y), 1)
        assert (y == 1e308).all()
        # An infinite entry stays one.
        a[0], x[1], y[:] = np.inf, 1, 0
        LIBS[0].cblas_dgemv(102, trans, 2, 2, ct.c_double(1), ptr(a), 2, ptr(x), 1, ct.c_double(1), ptr(y), 1)
        assert y[0] == np.inf and y[1] == 1e308 + 1 or trans == 112 and y[0] == np.inf
    for order, half in itertools.product((101, 102), (121, 122)):
        a, x, y = np.array([[-1., 1, 1], [1, 0, 0], [1, 0, 0]]), np.full(3, 1e308), np.zeros(3)
        LIBS[0].cblas_dsymv(order, half, 3, ct.c_double(1), ptr(a), 3, ptr(x), 1, ct.c_double(0), ptr(y), 1)
        assert (y == 1e308).all()
    # The retry reads the right triangle, conjugates the other one, and takes no imaginary part from the diagonal.
    a = np.array([[-1. + 9j, 1j, 1j], [-1j, 9j, 0], [-1j, 0, 9j]])
    want = np.array([1e308, -1e308j, -1e308j])
    for order, half in itertools.product((101, 102), (121, 122)):
        stored = a.copy()
        stored[np.triu_indices(3, 1) if half == 122 else np.tril_indices(3, -1)] = np.nan
        flat, one, no = np.array(stored, order="C" if order == 101 else "F"), np.ones(1, complex), np.zeros(1, complex)
        x, y = np.array([1e308, -1e308j, -1e308j]), np.zeros(3, complex)
        LIBS[0].cblas_zhemv(order, half, 3, ptr(one), ptr(flat), 3, ptr(x), 1, ptr(no), ptr(y), 1)
        np.testing.assert_allclose(y, want)


if __name__ == "__main__":
    LIBS.extend(load_libraries(sys.argv[1:]))
    for types, (abi, row) in itertools.product(TYPES, ABIS):
        dense(*types, abi, row)
        rank_one(*types, abi, row)
        band(*types, abi, row)
        triangular(*types, abi, row)
    for types in TYPES:
        long_vectors(*types)
    range_limits()
    print("Level-2 CBLAS and Fortran symbols match OpenBLAS")
