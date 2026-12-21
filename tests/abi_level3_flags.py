#!/usr/bin/env python3
"""Verify OpenBLAS's conjugate-without-transpose level-3 flag conventions."""
from abi_level3 import ct, itertools, np, Path, sys, flags, ld, load, padded, ptr, triangle

rng = np.random.default_rng(1286)


def random(shape, dtype):
    a = rng.normal(size=shape)
    return a + 1j*rng.normal(size=shape) if dtype.kind == "c" else a


def invoke(lib, name, abi, args):
    fn = getattr(lib, f"cblas_{name}" if abi else f"{name}_")
    fn.restype = None
    fn(*args if abi else [v if isinstance(v, ct.c_void_p) else ct.byref(v) for v in args])


def triangular(prefix, dtype, real, abi, row):
    m, n = 5, 3
    alpha = real(0.8) if dtype.kind != "c" else ct.cast((real*2)(0.8, -0.3), ct.c_void_p)
    for op, side, upper, unit in itertools.product(("trsm", "trmm"), "LR", (False, True), (False, True)):
        d = m if side == "L" else n
        a = padded(d, d, dtype, row)
        idx = triangle(d, upper)
        a[idx] = 0.1*random(len(idx[0]), dtype)
        a[np.arange(d),np.arange(d)] = np.nan if unit else 2
        b = padded(m, n, dtype, row)
        b[:m,:n] = random((m,n), dtype)
        opts = flags(abi, row, side, "U" if upper else "D", "N", "I" if unit else "E")
        opts[-2] = ct.c_int(114) if abi else ct.c_char(b"r")
        results = []
        for lib in (bismuth, reference):
            out = b.copy(order="K")
            args = [*opts, ct.c_int(m), ct.c_int(n), alpha, ptr(a), ct.c_int(ld(a,row)), ptr(out), ct.c_int(ld(out,row))]
            invoke(lib, prefix+op, abi, args)
            np.testing.assert_array_equal(out[m:], b[m:])
            np.testing.assert_array_equal(out[:,n:], b[:,n:])
            results.append(out[:m,:n])
        assert np.isfinite(results[1]).all()
        tol = 2e-6 if real is ct.c_float else 4e-14
        np.testing.assert_allclose(*results, atol=tol, rtol=tol, err_msg=f"{prefix}{op}: {abi=} {row=} {side=} {upper=} {unit=}")


def rankk(prefix, dtype, real, row):
    n,k = 5,3
    a,b = (padded(n,k,dtype,row) for _ in range(2))
    a[:n,:k], b[:n,:k] = random((n,k),dtype), random((n,k),dtype)
    for op, upper in itertools.product(("syrk","syr2k"),(False,True)):
        c = padded(n,n,dtype,row)
        selected = np.zeros(c.shape,bool)
        selected[triangle(n,upper)] = True
        c[selected] = random(selected.sum(),dtype)
        results = []
        for lib in (bismuth, reference):
            out = c.copy(order="K")
            args = [*flags(True,row,"U" if upper else "D","N"),ct.c_int(n),ct.c_int(k),real(0.5),ptr(a),ct.c_int(ld(a,row))]
            args[2] = ct.c_int(114)
            if op == "syr2k":
                args += [ptr(b),ct.c_int(ld(b,row))]
            args += [real(0.4),ptr(out),ct.c_int(ld(out,row))]
            invoke(lib,prefix+op,True,args)
            np.testing.assert_array_equal(out[~selected],c[~selected])
            results.append(out[selected])
        tol = 2e-6 if real is ct.c_float else 4e-14
        np.testing.assert_allclose(*results, atol=tol, rtol=tol, err_msg=f"{prefix}{op}: {row=} {upper=}")


if __name__ == "__main__":
    bismuth = load(sys.argv[1])
    reference = load(sys.argv[2] if len(sys.argv)>2 else Path.home()/".local/opt/openblas-0.3.34-lapack/lib/libopenblas.so")
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for prefix,dtype,real in zip("sdcz",(np.float32,np.float64,np.complex64,np.complex128),
                                 (ct.c_float,ct.c_double,ct.c_float,ct.c_double)):
        for abi,row in ((False,False),(True,False),(True,True)):
            triangular(prefix,np.dtype(dtype),real,abi,row)
            if abi and prefix in "sd":
                rankk(prefix,np.dtype(dtype),real,row)
    print("Level-3 conjugate-without-transpose flags match OpenBLAS")
