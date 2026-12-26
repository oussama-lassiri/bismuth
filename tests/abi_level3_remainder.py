#!/usr/bin/env python3
"""Differential checks for TRMM, SYMM/HEMM, complex SYRK, SYR2K and HER2K."""
from abi_level3 import ct, itertools, np, sys, flags, ld, load_libraries, padded, ptr, triangle

rng = np.random.default_rng(10853)


def random(shape, dtype):
    a = rng.normal(size=shape)
    return a + 1j * rng.normal(size=shape) if dtype.kind == "c" else a


def scalar(real, complex_, x):
    if complex_:
        return ct.cast((real * 2)(x.real, x.imag), ct.c_void_p)
    return real(x.real)


def verify(name, abi, args, c, selected, row, rtol):
    outputs = []
    for lib in (bismuth, reference):
        symbol = f"cblas_{name}" if abi else f"{name}_"
        actual = c.copy(order="K")
        call = [*args, ptr(actual), ct.c_int(ld(c, row))]
        if not abi:
            call = [x if isinstance(x, ct.c_void_p) else ct.byref(x) for x in call]
        fn = getattr(lib, symbol)
        fn.restype = None
        fn(*call)
        np.testing.assert_array_equal(actual[~selected], c[~selected], err_msg=symbol)
        outputs.append(actual[selected])
    assert np.isfinite(outputs[1]).all(), (name, args, "nonfinite OpenBLAS")
    np.testing.assert_allclose(*outputs, atol=rtol, rtol=rtol, err_msg=f"{name}: {args}")


def multiply(prefix, dtype, real, abi, row):
    m, n = 5, 3
    complex_ = dtype.kind == "c"
    families = ("symm", "hemm") if complex_ else ("symm",)
    trmm = [("trmm", tr, unit) for tr, unit in itertools.product("NTC" if complex_ else "NT", (False, True))]
    for (family, trans, unit), side, upper, (x, y) in itertools.product(
            trmm + [(f, None, False) for f in families], "LR", (False, True), ((0, 0), (0, 0.4), (0.6, 0), (0.6, 0.4))):
        d = m if side == "L" else n
        a = padded(d, d, dtype, row)
        idx = triangle(d, upper)
        a[idx] = random(len(idx[0]), dtype)
        if unit:
            a[np.arange(d), np.arange(d)] = np.nan
        if family == "hemm":
            a.imag[np.arange(d), np.arange(d)] = np.nan
        b, c = (padded(m, n, dtype, row) for _ in range(2))
        live = np.zeros(c.shape, bool)
        live[:m, :n] = True
        b[live] = random(live.sum(), dtype)
        if y or (trans and x):
            c[live] = b[live]
        f = [side, "U" if upper else "D"]
        if trans:
            f.extend([trans, "I" if unit else "E"])
        args = [*flags(abi, row, *f), ct.c_int(m), ct.c_int(n),
                scalar(real, complex_, x - 0.2j*x), ptr(a if x else None), ct.c_int(ld(a, row))]
        if not trans:
            args.extend([ptr(b if x else None), ct.c_int(ld(b, row)), scalar(real, complex_, y + 0.3j*y)])
        verify(prefix + family, abi, args, c, live, row, 2e-5 if prefix in "sc" else 4e-13)


def general(prefix, dtype, real, abi, row):
    """GEMM by both names; no other suite compares the results of the Fortran sgemm_."""
    complex_ = dtype.kind == "c"
    for (m, n, k), ta, tb in itertools.product(((1, 1, 1), (5, 3, 4), (17, 9, 23), (65, 31, 40)), "NTC", "NTC"):
        a, b = (padded(*shape, dtype, row) for shape in (((m, k) if ta == "N" else (k, m)), ((k, n) if tb == "N" else (n, k))))
        for operand in (a, b):
            operand[:-3, :-4] = random((operand.shape[0] - 3, operand.shape[1] - 4), dtype)
        c = padded(m, n, dtype, row)
        live = np.zeros(c.shape, bool)
        live[:m, :n] = True
        c[live] = random(m * n, dtype)
        args = [*flags(abi, row, ta, tb), ct.c_int(m), ct.c_int(n), ct.c_int(k), scalar(real, complex_, 0.6 - 0.2j),
                ptr(a), ct.c_int(ld(a, row)), ptr(b), ct.c_int(ld(b, row)), scalar(real, complex_, 0.4 + 0.3j)]
        verify(prefix + "gemm", abi, args, c, live, row, 2e-5 if prefix in "sc" else 4e-13)


def rank(prefix, dtype, real, abi, row):
    n = 5
    complex_ = dtype.kind == "c"
    families = ("syrk", "syr2k", "her2k") if complex_ else ("syr2k",)
    for family, upper, no_trans, k, (x, y) in itertools.product(
            families, (False, True), (False, True), (0, 3), ((0, 0), (0, 0.4), (0.55, 0), (0.55, 0.4))):
        ar, ac = (n, k) if no_trans else (k, n)
        a, b = (padded(ar, ac, dtype, row) for _ in range(2))
        a[:ar, :ac] = random((ar, ac), dtype)
        b[:ar, :ac] = random((ar, ac), dtype)
        c = padded(n, n, dtype, row)
        live = np.zeros(c.shape, bool)
        live[triangle(n, upper)] = True
        hermitian = family == "her2k"
        if y:
            c[live] = random(live.sum(), dtype)
            if hermitian:
                c.imag[np.arange(n), np.arange(n)] = np.nan
        trans = "N" if no_trans else "C" if hermitian else "T"
        args = [*flags(abi, row, "U" if upper else "D", trans), ct.c_int(n), ct.c_int(k),
                scalar(real, complex_, x + 0.25j*x), ptr(a if x and k else None), ct.c_int(ld(a, row))]
        if family != "syrk":
            args.extend([ptr(b if x and k else None), ct.c_int(ld(b, row))])
        args.append(scalar(real, complex_ and not hermitian, y if hermitian else y - 0.3j*y))
        verify(prefix + family, abi, args, c, live, row, 2e-5 if prefix in "sc" else 4e-13)


def hemm_over_a():
    """zhemm with C == A and beta zero: A, diagonal included, is read before C is cleared."""
    a = np.asfortranarray(random((5, 5), np.dtype(np.complex128)))
    b = np.asfortranarray(random((5, 5), np.dtype(np.complex128)))
    fn, size = bismuth.cblas_zhemm, ct.c_int(5)
    fn.restype = None
    outputs = []
    for over_a in (False, True):
        left = a.copy(order="F")
        out = left if over_a else np.zeros_like(a)
        fn(ct.c_int(102), ct.c_int(141), ct.c_int(121), size, size, scalar(ct.c_double, True, 1 + 0j),
           ptr(left), size, ptr(b), size, scalar(ct.c_double, True, 0j), ptr(out), size)
        outputs.append(out)
    np.testing.assert_array_equal(*outputs, err_msg="zhemm with C == A")


if __name__ == "__main__":
    bismuth, reference = load_libraries(sys.argv[1:])
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for prefix, dtype, real in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128),
                                    (ct.c_float, ct.c_double, ct.c_float, ct.c_double)):
        for abi, row in ((False, False), (True, False), (True, True)):
            multiply(prefix, np.dtype(dtype), real, abi, row)
            general(prefix, np.dtype(dtype), real, abi, row)
            rank(prefix, np.dtype(dtype), real, abi, row)
    hemm_over_a()
    print("Remaining level-3 symbols match OpenBLAS for both layouts and ABIs")
