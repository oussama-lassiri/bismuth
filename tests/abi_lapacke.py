"""Check LAPACKE row/column work and high-level entry points against OpenBLAS."""
import ctypes as ct
import os
import subprocess
import sys

import numpy as np

from abi_lapack import close, load_pair, unchanged


def call(lib, name, *args):
    fn = getattr(lib, "LAPACKE_" + name)
    fn.restype = ct.c_int
    values = []
    for arg in args:
        if isinstance(arg, np.ndarray):
            values.append(ct.c_void_p(arg.ctypes.data))
        elif isinstance(arg, bytes):
            values.append(ct.c_char(arg))
        else:
            values.append(arg)
    return fn(*values)


def guarded(a, layout):
    m, n = a.shape
    row = layout == 101
    shape = (m, n + 2) if row else (m + 2, n)
    storage = np.full(shape, np.nan, dtype=a.dtype, order="C" if row else "F")
    storage[:m, :n] = a
    return storage, n + 2 if row else m + 2


def check_lu(lib, name, layout, a, b, suffix):
    n, r = b.shape
    f, lda = guarded(a, layout)
    x, ldb = guarded(b, layout)
    piv = np.zeros(n, dtype=np.int32)
    assert call(lib, name + "getrf" + suffix, layout, n, n, f, lda, piv) == 0
    before = f.copy()
    trans = b"C" if a.dtype.kind == "c" else b"T"
    assert call(lib, name + "getrs" + suffix, layout, trans, n, r, f, lda, piv, x, ldb) == 0
    close(a.conj().T @ x[:n, :r], b)
    unchanged(f, before, np.s_[:])
    query = np.zeros(1, dtype=a.dtype)
    assert call(lib, name + "getri_work", layout, n, None, lda, None, query, -1) == 0
    work = np.empty(int(query.real[0]), dtype=a.dtype)
    extras = (work, work.size) if suffix else ()
    assert call(lib, name + "getri" + suffix, layout, n, f, lda, piv, *extras) == 0
    close(a @ f[:n, :n], np.eye(n))
    assert np.isnan(f[n:, :]).all() and np.isnan(f[:, n:]).all()
    f[:n, :n], x[:n, :r] = a, b
    assert call(lib, name + "gesv" + suffix, layout, n, r, f, lda, piv, x, ldb) == 0
    close(a @ x[:n, :r], b)
    assert np.isnan(x[n:, :]).all() and np.isnan(x[:, r:]).all()


def check_pot(lib, name, layout, a, b, suffix, bismuth):
    n, r = b.shape
    rows, cols = np.indices(a.shape)
    for uplo, mask in [(b"L", rows >= cols), (b"U", rows <= cols)]:
        poison = np.where(mask, a, np.nan)
        if bismuth and a.dtype.kind == "c":
            poison.imag[np.diag_indices(n)] = np.nan
        f, lda = guarded(poison, layout)
        before = f.copy()
        x, ldb = guarded(b, layout)
        assert call(lib, name + "potrf" + suffix, layout, uplo, n, f, lda) == 0
        assert call(lib, name + "potrs" + suffix, layout, uplo, n, r, f, lda, x, ldb) == 0
        close(a @ x[:n, :r], b)
        assert call(lib, name + "potri" + suffix, layout, uplo, n, f, lda) == 0
        inv = np.where(mask, f[:n, :n], 0)
        inv += inv.conj().T - np.diag(inv.diagonal())
        close(a @ inv, np.eye(n))
        f[:n, :n], x[:n, :r] = poison, b
        assert call(lib, name + "posv" + suffix, layout, uplo, n, r, f, lda, x, ldb) == 0
        close(a @ x[:n, :r], b)
        unchanged(f[:n, :n], before[:n, :n], ~mask)
        unchanged(f, before, np.s_[n:, :])
        unchanged(f, before, np.s_[:, n:])
        assert np.isnan(x[n:, :]).all() and np.isnan(x[:, r:]).all()


def check_edges(lib):
    a = np.array([[4.0, np.nan], [3.0, 0.0]], dtype=np.float64)
    assert call(lib, "dpotrf", 103, b"L", 2, a, 2) == -1
    assert call(lib, "dpotrf", 101, b"?", 2, a, 2) == -2
    assert call(lib, "dposv_work", 101, b"L", 2, 0, a, 2, None, 0) == 2
    close(a[[0, 1, 1], [0, 0, 1]], [2, 1.5, 0])
    a[0, 0] = np.nan
    assert call(lib, "dpotrf", 101, b"L", 2, a, 2) == -4
    setter = lib.LAPACKE_set_nancheck
    setter.restype = None
    setter(0)
    try:
        assert lib.LAPACKE_get_nancheck() == 0
        assert call(lib, "dpotrf", 101, b"L", 2, a, 2) == 1
    finally:
        setter(1)


def check_nancheck_variable(lib):
    for value, on in (("0", "0"), ("1", "1"), ("", "0"), (None, "1"), ("+1", "1"), (" -1x", "1"), ("-0", "0"), ("--1", "0")):
        env = {k: v for k, v in os.environ.items() if k != "LAPACKE_NANCHECK"} | ({} if value is None else {"LAPACKE_NANCHECK": value})
        show = "import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).LAPACKE_get_nancheck())"
        assert subprocess.check_output([sys.executable, "-c", show, lib._name], env=env, text=True).strip() == on, value


if __name__ == "__main__":
    libraries = load_pair(*sys.argv[1:])
    rng = np.random.default_rng(42)
    for name, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        m, b = rng.normal(size=(5, 5)), rng.normal(size=(5, 2))
        if name in "cz":
            m = m + 1j * rng.normal(size=m.shape)
            b = b + 1j * rng.normal(size=b.shape)
        a = (m + 5 * np.eye(5)).astype(dtype)
        h = (m @ m.conj().T + 5 * np.eye(5)).astype(dtype)
        b = b.astype(dtype)
        for i, lib in enumerate(libraries):
            for layout in (101, 102):
                for suffix in ("", "_work"):
                    check_lu(lib, name, layout, a, b, suffix)
                    check_pot(lib, name, layout, h, b, suffix, i == 0)
    for lib in libraries:
        check_nancheck_variable(lib)
    check_edges(libraries[0])
    print("Bismuth and reference LAPACKE ABI checks passed")
