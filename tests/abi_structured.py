#!/usr/bin/env python3
"""Differential checks for structured level-2 BLAS, with poisoned padding."""
from abi_level3 import ct, itertools, np, sys, flags, load_libraries, ptr

rng = np.random.default_rng(888)


def random(shape, dtype):
    a = rng.normal(size=shape)
    return a + 1j * rng.normal(size=shape) if dtype.kind == "c" else a


def scalar(real, x, complex_):
    return ct.cast((real * 2)(x.real, x.imag), ct.c_void_p) if complex_ else real(x.real)


def operand(n, k, row, upper, shape, dtype):
    logical = np.tri(n, dtype=bool)
    if upper:
        logical = logical.T
    data = random((n, n), dtype)
    if dtype.kind == "c":
        data.imag[np.diag_indices(n)] = np.nan
    if shape == "packed":
        data = data.T if row else data
        mask = logical.T if row else logical
        return data.ravel(order="F")[mask.ravel(order="F")], None, slice(None)
    ld = (n if shape == "dense" else k + 1) + 2
    a = np.full((n, ld), np.nan, dtype=dtype)
    mask = np.zeros(a.shape, bool)
    for i, j in zip(*np.where(logical)):
        if shape == "band" and abs(i - j) > k:
            continue
        if shape == "dense":
            major, slot = (i, j) if row else (j, i)
        else:
            major = i if row else j
            slot = abs(i - j) if upper == row else k - abs(i - j)
        a[major, slot] = data[i, j]
        mask[major, slot] = True
    return a, ct.c_int(ld), mask


def check(prefix, dtype, real, abi, row):
    complex_ = dtype.kind == "c"
    n, ix, iy = 5, -2, 3
    x = np.full(n * abs(ix), np.nan, dtype=dtype)
    y = np.full(n * iy, np.nan, dtype=dtype)
    x[::abs(ix)], y[::iy] = random(n, dtype), random(n, dtype)
    mat = ("he", "hp", "hb") if complex_ else ("sy", "sp", "sb")
    families = [(m + "mv", shape, 0) for m, shape in zip(mat, ("dense", "packed", "band"))]
    families += [(m + ("r" if r == 1 else "r2"), shape, r)
                 for m, shape in zip(mat, ("dense", "packed")) for r in (1, 2)]
    for (name, shape, rank), upper, use_alpha, use_beta, k in itertools.product(
            families, (False, True), (False, True), (False, True), (1, 7)):
        a, lda, active = operand(n, k, row, upper, shape, dtype)
        y_in = y if use_beta or rank else np.full_like(y, np.nan)
        alpha = scalar(real, (0.65 + 0.21j) * use_alpha, complex_ and rank != 1)
        beta = scalar(real, (0.3 - 0.2j) * use_beta, complex_)
        opts = flags(abi, row, "U" if upper else "D")
        dims = [ct.c_int(n)] + ([ct.c_int(k)] if shape == "band" else [])
        va = [ptr(x if use_alpha else None), ct.c_int(ix)]
        vb = [ptr(y if use_alpha else None), ct.c_int(iy)]
        out = []
        for lib in (bismuth, reference):
            sym = f"cblas_{prefix}{name}" if abi else f"{prefix}{name}_"
            args = [*opts, *dims, alpha]
            stride = [] if lda is None else [lda]
            if rank:
                work = a.copy()
                args += va + (vb if rank == 2 else []) + [ptr(work)] + stride
                initial, selected = a, active
            else:
                work = y_in.copy()
                args += [ptr(a if use_alpha else None)] + stride + va + [beta, ptr(work), ct.c_int(iy)]
                initial, selected = y_in, slice(None, None, iy)
            fn = getattr(lib, sym)
            fn.restype = None
            fn(*args if abi else [v if isinstance(v, ct.c_void_p) else ct.byref(v) for v in args])
            guard = np.ones(work.shape, bool)
            guard[selected] = False
            np.testing.assert_array_equal(work[guard], initial[guard], err_msg=sym)
            out.append(work[selected])
        tol = 2e-5 if prefix in "sc" else 4e-13
        np.testing.assert_allclose(*out, atol=tol, rtol=tol, err_msg=f"{prefix}{name}: {abi=} {row=} {upper=} {use_alpha=} {use_beta=} {k=}")


def rank_one_extremes():
    for symbol, dtype in (("cblas_dsyr", np.float64), ("cblas_zher", np.complex128)):
        func = getattr(bismuth, symbol)
        func.restype = None
        for value, alpha in ((1e-300, 1e300), (1e300, 1e-300)):
            x = np.array([value, value], dtype=dtype)
            a = np.zeros(4, dtype=dtype)
            func(102, 121, 2, ct.c_double(alpha), ptr(x), 1, ptr(a), 2)
            np.testing.assert_allclose(a, [value, 0, value, value], rtol=2e-15, atol=0)


def rank_one_without_a_number():
    """An element of 0 leaves its line as it is, also next to infinite ones, but only in the real updates."""
    for symbol, dtype, real in (("ssyr", np.float32, ct.c_float), ("dsyr", np.float64, ct.c_double), ("cher", np.complex64, ct.c_float), ("zher", np.complex128, ct.c_double),
                                ("sspr", np.float32, ct.c_float), ("dspr", np.float64, ct.c_double), ("chpr", np.complex64, ct.c_float), ("zhpr", np.complex128, ct.c_double)):
        for order, up, step, values in itertools.product((101, 102), (121, 122), (1, 2), itertools.product((0, 1, np.inf, np.nan), repeat=3)):
            x, out = np.zeros(6, dtype), []
            x[:3 * step:step] = values
            for lib in (bismuth, reference):
                a = np.full(9, 5, dtype)
                getattr(lib, "cblas_" + symbol)(order, up, 3, real(1), ptr(x), step, ptr(a), *([3] if symbol[2:] in ("yr", "er") else []))
                out.append(a)
            np.testing.assert_array_equal(*out, err_msg=f"{symbol} {order} {up} {step} {values}")


if __name__ == "__main__":
    bismuth, reference = load_libraries(sys.argv[1:])
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for prefix, dtype, real in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128),
                                    (ct.c_float, ct.c_double, ct.c_float, ct.c_double)):
        for abi, row in ((False, False), (True, False), (True, True)):
            check(prefix, np.dtype(dtype), real, abi, row)
    rank_one_extremes()
    rank_one_without_a_number()
    print("Structured level-2 CBLAS and Fortran symbols match OpenBLAS")
