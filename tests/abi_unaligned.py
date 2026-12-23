#!/usr/bin/env python3
"""Arrays may lie at any address, as in OpenBLAS: every routine gives the same bytes for data that starts one byte off."""
import ctypes
import sys

import numpy as np

library = ctypes.CDLL(sys.argv[1])
N, LD = 21, 24
COL, NO, UP, UNIT, LEFT = 102, 111, 121, 131, 141
CASES = {  # arrays are "a", "b", "c" (n by n) and "x", "y"; "s" is the scalar
    "swap": "n x 1 y 1", "copy": "n x 1 y 2", "axpy": "n s x 1 y 1", "scal": "n s x 1", "axpby": "n s x 1 s y 1",
    "gemv": "COL NO n n s a l x 1 s y 1", "gbmv": "COL NO n n 2 1 s a l x 1 s y 1", "trmv": "COL UP NO UNIT n a l x 1",
    "trsv": "COL UP NO UNIT n a l x 1", "symv": "COL UP n s a l x 1 s y 1", "hemv": "COL UP n s a l x 1 s y 1",
    "ger": "COL n n s x 1 y 1 a l", "geru": "COL n n s x 1 y 1 a l", "syr2": "COL UP n s x 1 y 1 a l",
    "gemm": "COL NO NO n n n s a l b l s c l", "gemmt": "COL UP NO NO n n s a l b l s c l", "symm": "COL LEFT UP n n s a l b l s c l",
    "syrk": "COL UP NO n n s a l s c l", "syr2k": "COL UP NO n n s a l b l s c l", "trmm": "COL LEFT UP NO UNIT n n s a l b l",
    "trsm": "COL LEFT UP NO UNIT n n s a l b l", "omatcopy": "COL NO n n s a l b l", "geadd": "COL NO NO n n s a l s c l",
}


def run(kind, name, spec, shift):
    dtype = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}[kind]
    random, raws, args = np.random.default_rng(3), {}, []
    scalar = np.array([0.75], dtype)
    for word in spec.split():
        if word in "abcxy":
            values = random.standard_normal(LD * N) * (1 + 0.5j if kind in "cz" else 1) + 30 * (np.arange(LD * N) % (LD + 1) == 0)
            raws[word] = np.zeros(LD * N * scalar.itemsize + 8, np.uint8)
            raws[word][shift:][: LD * N * scalar.itemsize] = np.frombuffer(values.astype(dtype).tobytes(), np.uint8)
            args.append(ctypes.c_void_p(raws[word].ctypes.data + shift))
        elif word == "s":
            real = {"s": ctypes.c_float, "d": ctypes.c_double}.get(kind)
            args.append(real(0.75) if real else ctypes.c_void_p(scalar.ctypes.data))
        else:
            args.append(ctypes.c_int(globals()[word] if word.isupper() else {"n": N, "l": LD}.get(word) or int(word)))
    function = getattr(library, f"cblas_{kind}{name}")
    function.restype = None
    function(*args)
    return b"".join(raw[shift:][: LD * N * scalar.itemsize].tobytes() for raw in raws.values())


for kind, name in [(kind, name) for name in CASES for kind in "sdcz" if hasattr(library, f"cblas_{kind}{name}")]:
    assert run(kind, name, CASES[name], 1) == run(kind, name, CASES[name], 0), f"{kind}{name} depends on the alignment"

matrix, result = ctypes.pointer(ctypes.c_double(3)), ctypes.pointer(ctypes.c_double(0))
sizes = ctypes.create_string_buffer(b"\0" + (1).to_bytes(ctypes.sizeof(ctypes.c_int), sys.byteorder))
one, no, scale = ctypes.byref(ctypes.c_int(1)), ctypes.byref(ctypes.c_int(NO)), ctypes.byref(ctypes.c_double(1))
library.cblas_dgemm_batch(COL, no, no, one, one, one, scale, ctypes.byref(matrix), one, ctypes.byref(matrix), one,
                          scale, ctypes.byref(result), one, 1, ctypes.byref(sizes, 1))
assert result[0] == 9, "grouped products depend on the alignment of the group sizes"
print("Vector and matrix routines accept arrays at any address")
