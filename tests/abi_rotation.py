#!/usr/bin/env python3
"""Verify BLAS rotation exports, parameter flags, and strided writeback."""
from abi_level3 import ct, itertools, np, Path, sys, load, ptr


def check(name, abi, case, tolerance):
    results = []
    for lib in (bismuth, reference):
        symbol = f"cblas_{name}" if abi else f"{name}_"
        fn = getattr(lib, symbol)
        fn.restype = None
        args, outputs = case()
        fn(*args)
        results.append(outputs)
    for actual, expected in zip(*results):
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance, err_msg=symbol)


def vector_case(abi, real, dtype, ix, iy, params):
    x = np.arange(10, dtype=dtype) + 2
    y = np.arange(10, dtype=dtype) - 5
    if dtype.kind == "c":
        x += 2j
        y -= 3j
    coefs = [real(0.6), real(0.8)] if params is None else [ptr(params)]
    args = [ct.c_int(4), ptr(x), ct.c_int(ix), ptr(y), ct.c_int(iy), *coefs]
    return [v if abi or isinstance(v, ct.c_void_p) else ct.byref(v) for v in args], [x, y]


def standard_params(dtype, x, y):
    a = np.array([x], dtype=dtype)
    b = np.array([y], dtype=dtype)
    c = np.array([np.nan], dtype=a.real.dtype)
    s = np.array([np.nan], dtype=dtype)
    return list(map(ptr, (a, b, c, s))), [a, b, c, s]


def modified_params(abi, real, values):
    d1, d2, x, y = map(real, values)
    p = (real * 5)(*[np.nan] * 5)
    args = [ct.byref(d1), ct.byref(d2), ct.byref(x), y if abi else ct.byref(y), p]
    return args, [np.ctypeslib.as_array(v) for v in (d1, d2, x, p)]


def extreme_complex(lib, dtype):
    f = np.finfo(np.empty(0, dtype=dtype).real.dtype)
    prefix = "c" if dtype == np.complex64 else "z"
    args, (r, _, c, s) = standard_params(dtype, f.max*(0.6+0.6j), f.max*(0.5+0.5j))
    fn = getattr(lib, f"cblas_{prefix}rotg")
    fn.restype = None
    fn(*args)
    np.testing.assert_allclose(r / f.max, [np.hypot(0.6, 0.5)*(1+1j)], rtol=2e-6)
    np.testing.assert_allclose(c, [0.6/np.hypot(0.6, 0.5)], rtol=2e-6)
    np.testing.assert_allclose(s, [0.5/np.hypot(0.6, 0.5)], rtol=2e-6)


if __name__ == "__main__":
    bismuth = load(sys.argv[1])
    reference = load(sys.argv[2] if len(sys.argv) > 2 else
                     Path.home() / ".local/opt/openblas-0.3.34-lapack/lib/libopenblas.so")
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for prefix, dtype, real in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128),
                                    (ct.c_float, ct.c_double, ct.c_float, ct.c_double)):
        complex_ = prefix in "cz"
        tol = 2e-6 if prefix in "sc" else 4e-14
        for abi, ix, iy in itertools.product((False, True), (1, -2), (1, -2)):
            name = {"c": "csrot", "z": "zdrot"}.get(prefix, prefix + "rot")
            check(name, abi, lambda: vector_case(abi, real, np.dtype(dtype), ix, iy, None), tol)
            if not complex_:
                for flag in (-2, -1, 0, 1):
                    params = np.array([flag, 0.3, -0.5, 0.4, 0.8], dtype=dtype)
                    check(prefix + "rotm", abi, lambda: vector_case(abi, real, np.dtype(dtype), ix, iy, params), tol)
        for abi in (False, True):
            for a, b in ((0, 0), (0, 2), (-2, 0), (-3, 4), (2, -2), (-9, 2)):
                if complex_:
                    a, b = a*(1+0.2j), b*(1-0.4j)
                check(prefix + "rotg", abi, lambda: standard_params(dtype, a, b), tol)
            if not complex_:
                for values in ((1, 2, 3, 4), (5, 1, 2, 1), (-1, 2, 3, 4), (1, 2, 3, 0),
                               (1, -2, 3, 4), (1e-12, 2e-9, 3, 4), (1e10, 2e9, 3, 4)):
                    check(prefix + "rotmg", abi, lambda: modified_params(abi, real, values), tol)
        if complex_:
            extreme_complex(bismuth, dtype)
    print("BLAS rotations match OpenBLAS for both ABIs; extreme complex scaling stays finite")
