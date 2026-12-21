"""Batch wrappers validate intended GEMM math; vendor 0.3.34 has known batch bugs."""
import ctypes as ct
import sys

import numpy as np

from abi_lapack import load_pair


def ptr(a):
    return ct.c_void_p(a.ctypes.data) if a is not None else ct.c_void_p()


def storage(values, order, dtype):
    a = np.full((2, 3) if order == 101 else (3, 2), 123, dtype=dtype,
                order="C" if order == 101 else "F")
    a[:2, :2] = values
    return a.ravel(order="K")


def check(ours, ref, dtype, code, order):
    complex_ = code in "cz"
    factor = 2 if complex_ else 1  # Interleaved strides count real scalars.
    real = ct.c_float if code in "sc" else ct.c_double
    alpha = np.array([1.25, -2.0], dtype=dtype)
    beta = np.array([0, 0.5], dtype=dtype)
    av = np.array([[1, 2], [3, 4]], dtype=dtype)
    bv = np.array([[2, 3], [5, 7]], dtype=dtype)
    if complex_:
        av += av.T * 0.5j
        bv += bv.T * 0.25j
    a = [storage(av + i, order, dtype) for i in range(3)]
    b = [storage(bv - i, order, dtype) for i in range(3)]
    out = [storage([[3, 4], [5, 6]], order, dtype) for _ in range(3)]
    expected = [entry.copy() for entry in out]
    scal = lambda v, i: ptr(v[i:i + 1]) if complex_ else real(v[i])
    single = getattr(ref, f"cblas_{code}gemm")
    for i, g in enumerate((0, 0, 1)):
        single(order, 111, 111 if g == 0 else 112, 2, 2, 2, scal(alpha, g),
               ptr(a[i]), 3, ptr(b[i]), 3, scal(beta, g), ptr(expected[i]), 3)
    input_tables = [(ct.c_void_p * 3)(*(v.ctypes.data for v in group)) for group in (a, b, out)]
    sizes, ld, dims = (ct.c_int * 2)(2, 1), (ct.c_int * 2)(3, 3), (ct.c_int * 2)(2, 2)
    ta, tb = (ct.c_int * 2)(111, 111), (ct.c_int * 2)(111, 112)
    aa, bb, cc = input_tables
    common = (dims, dims, dims, ptr(alpha), aa, ld, bb, ld, ptr(beta), cc, ld)
    grouped = getattr(ours, f"cblas_{code}gemm_batch")
    grouped(order, ta, tb, *common, 2, sizes)
    eps = 2e-6 if code in "sc" else 1e-12
    np.testing.assert_allclose(out, expected, rtol=eps, atol=eps)
    if order == 102:
        for i in range(3):
            out[i][:] = storage([[3, 4], [5, 6]], order, dtype)
        getattr(ours, f"{code}gemm_batch_")(b"NN", b"NT", *common, ct.byref(ct.c_int(2)), sizes)
        np.testing.assert_allclose(out, expected, rtol=eps, atol=eps)

    a, b = [np.concatenate(v) for v in (a[:2], b[:2])]
    c = np.concatenate([storage([[np.nan, np.nan], [np.nan, np.nan]], order, dtype)] * 2)
    strided = getattr(ours, f"cblas_{code}gemm_batch_strided")
    strided(order, 111, 111, 2, 2, 2, scal(alpha, 0), ptr(a), 3, 6 * factor,
            ptr(b), 3, 6 * factor, scal(beta, 0), ptr(c), 3, 6 * factor, 2)
    np.testing.assert_allclose(c, np.concatenate(expected[:2]), rtol=eps, atol=eps)
    strided(order, 111, 111, 2, 2, 0, scal(alpha, 0), ptr(None), 3, -7, ptr(None), 3, 9,
            scal(beta, 0), ptr(c), 3, 6 * factor, 2)
    np.testing.assert_array_equal(c, np.tile(storage([[0, 0], [0, 0]], order, dtype), 2))
    if order == 102:
        ld32, dim32, len32 = map(ct.c_int, (3, 2, 6 * factor))
        strided_f = getattr(ours, f"{code}gemm_batch_strided_")
        d, ld_ptr, step = map(ct.byref, (dim32, ld32, len32))
        strided_f(b"N", b"N", d, d, d, ptr(alpha), ptr(a), ld_ptr, step, ptr(b), ld_ptr, step,
                  ptr(beta), ptr(c), ld_ptr, step, d)
        np.testing.assert_allclose(c, np.concatenate(expected[:2]), rtol=eps, atol=eps)
    if complex_:
        reference = c.copy()
        single(order, 114, 111, 2, 2, 2, scal(alpha, 0), ptr(a), 3, ptr(b), 3,
               scal(beta, 0), ptr(reference), 3)
        getattr(ours, f"cblas_{code}gemm3m")(order, 114, 111, 2, 2, 2, scal(alpha, 0),
                                            ptr(a), 3, ptr(b), 3, scal(beta, 0), ptr(c), 3)
        np.testing.assert_allclose(c, reference, rtol=eps, atol=eps)
        direct = getattr(ours, f"cblas_{code}gemm")
        direct(order, 114, 111, 2, 2, 2, scal(alpha, 0), ptr(a), 3, ptr(b), 3,
               scal(beta, 0), ptr(c), 3)
        np.testing.assert_allclose(c, reference, rtol=eps, atol=eps)
        if order == 102:
            f_gemm = getattr(ours, f"{code}gemm_")
            f_gemm(b"R", b"N", d, d, d, ptr(alpha), ptr(a), ld_ptr, ptr(b), ld_ptr,
                   ptr(beta), ptr(c), ld_ptr)
            np.testing.assert_allclose(c, reference, rtol=eps, atol=eps)
        direct(order, 114, 111, 0, 2, 2, ptr(None), ptr(None), 3, ptr(None), 3,
               ptr(None), ptr(c), 3)
        np.testing.assert_allclose(c, reference, rtol=eps, atol=eps)
        direct(order, 114, 111, 2, 2, 2, scal(beta, 0), ptr(None), 3, ptr(None), 3,
               scal(beta, 0), ptr(c), 3)
        np.testing.assert_array_equal(c[:6], storage([[0, 0], [0, 0]], order, dtype))


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    for d, sym in [(np.float32, "s"), (np.float64, "d"), (np.complex64, "c"), (np.complex128, "z")]:
        for layout in (101, 102):
            check(*libraries, d, sym, layout)
    print("Batched GEMM and GEMM3M match independent GEMM")
