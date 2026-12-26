#!/usr/bin/env python3
"""Compare level-1 CBLAS and Fortran symbols with OpenBLAS; NaN fills the cells between the strides."""
from abi_level3 import ct, itertools, np, sys, load_libraries, ptr

rng = np.random.default_rng(11)
TYPES = (("s", np.dtype("f4"), ct.c_float, 1e-5), ("d", np.dtype("f8"), ct.c_double, 1e-12),
         ("c", np.dtype("c8"), ct.c_float, 1e-5), ("z", np.dtype("c16"), ct.c_double, 1e-12))
PAIR = {r: type("Complex", (ct.Structure,), {"_fields_": [("re", r), ("im", r)]}) for r in (ct.c_float, ct.c_double)}
SIZES = (*range(41), 63, 64, 65, 127, 257)
STRIDES = ((1, 1), (2, 3), (-1, 1), (1, -2), (-3, -2), (0, 1), (1, 0), (0, 0))
LIBS = []  # Bismuth and the reference, filled by the script that runs


def random(shape, dtype):
    a = rng.normal(size=shape)
    return (a + 1j * rng.normal(size=shape) if dtype.kind == "c" else a).astype(dtype)


def vector(dtype, n, inc):
    x = np.full(max(n - 1, 0) * abs(inc) + 3, np.nan, dtype)
    x[np.arange(n) * abs(inc)] = random(n, dtype)
    return x


def size(a):
    return np.abs(np.nan_to_num(a)).max()


def close(got, want, bound):
    """True only where assert_allclose agrees, at a fraction of its time; it judges and reports the rest, such as infinities."""
    if np.shape(got) != np.shape(want) or not bound < np.inf:
        return False
    with np.errstate(all="ignore"):
        return bool(((np.abs(got - want) <= bound) | (np.isnan(got) & np.isnan(want))).all())


def same(name, abi, args, bound=0, ret=None):
    """Both libraries on private copies of the arrays: the same return value and arrays, within bound."""
    results = []
    for lib in LIBS:
        own = [a.copy(order="K") if isinstance(a, np.ndarray) else ct.c_int(a) if isinstance(a, int) else a for a in args]
        fn = getattr(lib, f"cblas_{name}" if abi else f"{name}_")
        fn.restype = ret
        value = fn(*(ptr(a) if isinstance(a, np.ndarray) else a if abi else ct.byref(a) for a in own))
        value = complex(value.re, value.im) if isinstance(value, ct.Structure) else value
        results.append([0 if value is None else value, *(a for a in own if isinstance(a, np.ndarray))])
    for got, want, given in zip(*results, (0, *(a for a in args if isinstance(a, np.ndarray)))):
        fine = np.isnan(want).sum() <= np.isnan(given).sum()
        if fine and close(got, want, bound):
            continue
        case = f"{abi=} {[getattr(a, 'value', a) for a in args if not isinstance(a, np.ndarray)]}"
        assert fine, f"{name}: the reference read a NaN cell, {case}"
        np.testing.assert_allclose(got, want, rtol=0, atol=bound, err_msg=f"{name}: {case}")


def dots(prefix, dtype, real, tol, n, ix, iy, abi):
    x, y = vector(dtype, n, ix), vector(dtype, n, iy)
    args, terms = [n, x, ix, y, iy], n * size(x) * size(y)
    if dtype.kind == "f":
        same(prefix + "dot", abi, args, tol * terms, real)
        if prefix == "s":
            # OpenBLAS's AVX2 dsdot sums partly in single precision, so only a short exact case is held to double.
            same("dsdot", abi, args, tol * terms, ct.c_double)
            x3, y3 = np.array([4097, 1, 4096], dtype), np.array([4097, 1, -4096], dtype)  # 4097**2 needs double
            same("dsdot", abi, [3, x3, 1, y3, 1], 0, ct.c_double)
            same("sdsdot", abi, [n, real(0.75), *args[1:]], tol * (terms + 1), real)
        return
    for name in (prefix + "dotu", prefix + "dotc"):
        same(name, abi, args, tol * terms, PAIR[real])
        if abi:
            same(name + "_sub", abi, [*args, np.full(1, np.nan, dtype)], tol * terms)


def updates(prefix, dtype, real, tol, n, ix, iy, abi):
    x, y = vector(dtype, n, ix), vector(dtype, n, iy)
    for a in (0, 1, -0.75 + (0.4j if dtype.kind == "c" else 0)):
        alpha = np.array([a], dtype) if dtype.kind == "c" else real(a)
        bound = tol * (size(y) + (n if iy == 0 else 1) * abs(a) * size(x))
        same(prefix + "axpy", abi, [n, alpha, x if a else np.full_like(x, np.nan), ix, y, iy], bound)
        same(prefix + "scal", abi, [n, alpha, x, ix], tol * abs(a) * size(x))
        if dtype.kind == "c":
            same({"c": "csscal", "z": "zdscal"}[prefix], abi, [n, real(a.real), x, ix], tol * size(x))


def movement(prefix, dtype, real, tol, n, ix, iy, abi):
    x, y = vector(dtype, n, ix), vector(dtype, n, iy)
    for kind in ("copy", "swap"):
        same(prefix + kind, abi, [n, x, ix, y, iy])


def reductions(prefix, dtype, real, tol, n, ix, iy, abi):
    x, name = vector(dtype, n, ix), {"c": "sc", "z": "dz"}.get(prefix, prefix)
    for kind in ("asum", "nrm2"):
        same(name + kind, abi, [n, x, ix], tol * n * size(x), real)
    peaks = ((), (0,), (n // 2,), (n - 1,), (n // 3, n - 1)) if n and ix > 0 else ((),)
    for at in peaks:  # the last entry, and a tie that the first must win
        y = x.copy()
        y[np.array(at, int) * abs(ix)] = -10
        same("i" + prefix + "amax", abi, [n, y, ix], 0, ct.c_size_t if abi else ct.c_int)


def range_limits():
    """A sum of opposite numbers stays in the range if it is formed in the order of the elements."""
    x, one = np.zeros(300), np.ones(300)
    for at in (0, 4, 32, 256):
        x[at:at + 2] = 1e308, -1e308
    LIBS[0].cblas_ddot.restype = ct.c_double
    for n in (8, 40, 300):
        assert LIBS[0].cblas_ddot(ct.c_int(n), ptr(x), 1, ptr(one), 1) == 0


def norms_without_a_number():
    """A norm is NaN if any element is, before or after an infinite one, and otherwise infinite if any element is."""
    for (prefix, dtype, real, _), n, ix, abi in itertools.product(TYPES, (2, 40), (1, 2), (True, False)):
        name = {"c": "sc", "z": "dz"}.get(prefix, prefix)
        for first, second in itertools.permutations((np.inf, -np.inf, np.nan, 1), 2):
            for at in (0, n - 2):
                x = np.ones(n * ix, dtype)
                x[at * ix], x[(at + 1) * ix] = first, second
                args, out = [ct.c_int(n), ptr(x), ct.c_int(ix)], []
                for lib in LIBS:
                    norm = getattr(lib, f"cblas_{name}nrm2" if abi else f"{name}nrm2_")
                    norm.restype = real
                    out.append(norm(*args if abi else (args[1] if a is args[1] else ct.byref(a) for a in args)))
                np.testing.assert_equal(*out, err_msg=f"{name}nrm2 {first} {second} {at} {n} {ix} {abi}")


if __name__ == "__main__":
    LIBS.extend(load_libraries(sys.argv[1:]))
    for types, n, (ix, iy), abi in itertools.product(TYPES, SIZES, STRIDES, (True, False)):
        dots(*types, n, ix, iy, abi)
        updates(*types, n, ix, iy, abi)
        movement(*types, n, ix, iy, abi)
        reductions(*types, n, ix, iy, abi)
    range_limits()
    norms_without_a_number()
    print("Level-1 CBLAS and Fortran symbols match OpenBLAS")
