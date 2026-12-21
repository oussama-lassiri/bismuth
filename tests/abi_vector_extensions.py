#!/usr/bin/env python3
"""Exercise OpenBLAS numerical vector extensions through both ABIs."""
from abi_level3 import ct, itertools, np, Path, sys, load, ptr


def query(lib, name, abi, ret, n, x, inc):
    fn = getattr(lib, f"cblas_{name}" if abi else f"{name}_")
    fn.restype = ret
    n, inc = ct.c_int(n), ct.c_int(inc)
    return fn(n if abi else ct.byref(n), ptr(x), inc if abi else ct.byref(inc))


def reductions(prefix, dtype, real):
    complex_ = prefix in "cz"
    absname = {"c": "sc", "z": "dz"}.get(prefix, prefix)
    x = np.empty(10, dtype=dtype)
    x[1::2] = np.nan
    x[::2] = [-8, 2, 1, -8, 2] if not complex_ else [-8+1j, 2+3j, 1+0.5j, 8j, 6-2j]
    for kind, abi, (n, inc) in itertools.product(
            ("sum", "amin", "amax", "iamin", "imax", "imin"), (True, False), ((5, 2), (5, 0), (0, 1))):
        if not abi and complex_ and kind in ("imax", "imin"):
            continue
        if kind.startswith("i"):
            name, ret = "i" + prefix + kind[1:], ct.c_size_t if abi else ct.c_int
        else:
            name, ret = absname + kind, real
        data = np.nan_to_num(x, nan=17) if complex_ and kind in ("imax", "imin") else x
        results = [query(lib, name, abi, ret, n, data, inc) for lib in (bismuth, reference)]
        np.testing.assert_allclose(*results, err_msg=f"{name}: {abi=} {n=} {inc=}")


def updates(prefix, dtype, real):
    complex_ = prefix in "cz"
    if complex_:
        def scalar(v):
            return ct.cast((real * 2)(v.real, v.imag), ct.c_void_p)
    else:
        def scalar(v):
            return real(v.real)
    x = np.full(7, np.nan, dtype=dtype)
    x[::2] = [-8, 2, 3, 5] if not complex_ else [-8+1j, 2+3j, 1+0.5j, 8j]
    for kind, abi, ix, (a, b) in itertools.product(
            ("axpby", "axpyc") if complex_ else ("axpby",), (True, False), (-2, 2),
            ((0, 0), (0, 0.6j), (0.25, 0), (0.8-0.3j, 0.5+0.1j))):
        name = prefix + kind
        result = []
        for lib in (bismuth, reference):
            fn = getattr(lib, f"cblas_{name}" if abi else f"{name}_")
            fn.restype = None
            y = np.full(10, np.nan, dtype=dtype)
            if b or kind == "axpyc":
                y[::3] = 4+2j if complex_ else 4
            args = [ct.c_int(4), scalar(a), ptr(x), ct.c_int(ix)]
            if kind == "axpby":
                args.append(scalar(b))
            args += [ptr(y), ct.c_int(-3)]
            fn(*args if abi else [v if isinstance(v, ct.c_void_p) else ct.byref(v) for v in args])
            assert np.isnan(y[np.arange(y.size) % 3 != 0]).all()
            result.append(y[::3])
        assert np.isfinite(result[0]).all()
        np.testing.assert_allclose(*result, atol=2e-6 if prefix in "sc" else 4e-14, err_msg=f"{name}: {abi=} {ix=} {a=} {b=}")


if __name__ == "__main__":
    bismuth = load(sys.argv[1])
    reference = load(sys.argv[2] if len(sys.argv) > 2 else
                     Path.home() / ".local/opt/openblas-0.3.34-lapack/lib/libopenblas.so")
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for prefix, dtype, real in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128),
                                    (ct.c_float, ct.c_double, ct.c_float, ct.c_double)):
        reductions(prefix, dtype, real)
        updates(prefix, dtype, real)
    print("Vector extension CBLAS and Fortran symbols match OpenBLAS")
