#!/usr/bin/env python3
"""Arrays may lie at any address, as in OpenBLAS: every routine gives the same bytes for data that starts one byte off."""
import ctypes
import os
import subprocess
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
    "syr": "COL UP n s x 1 a l", "spr": "COL UP n s x 1 a", "spr2": "COL UP n s x 1 y 1 a", "spmv": "COL UP n s a x 1 s y 1",
    "sbmv": "COL UP n 2 s a l x 1 s y 1", "her": "COL UP n t x 1 a l", "her2": "COL UP n s x 1 y 1 a l",
    "hpmv": "COL UP n s a x 1 s y 1", "hemm": "COL LEFT UP n n s a l b l s c l", "herk": "COL UP NO n n t a l t c l",
    "her2k": "COL UP NO n n s a l b l t c l", "tpmv": "COL UP NO UNIT n a x 1", "tbsv": "COL UP NO UNIT n 2 a l x 1",
    "rotm": "n x 1 y 1 h", "rotmg": "s1 s1 s1 t h", "syrk": "COL UP NO n n s a l s c l", "syr2k": "COL UP NO n n s a l b l s c l", "trmm": "COL LEFT UP NO UNIT n n s a l b l",
    "trsm": "COL LEFT UP NO UNIT n n s a l b l", "omatcopy": "COL NO n n s a l b l", "geadd": "COL NO NO n n s a l s c l",
}
LAPACK = {  # letters in capitals are flags, "p" is the pivots, "r" and "q" are real numbers, "h" is five of them
    "getrf": "COL n n a l p", "getrs": "COL N n n a l p b l", "getri": "COL n a l p", "gesv": "COL n n a l p b l",
    "potrf": "COL U n a l", "potri": "COL U n a l", "potrs": "COL U n n a l b l", "posv": "COL U n n a l b l",
    "geqrf": "COL n n a l x", "gelqf": "COL n n a l x", "orgqr": "COL n n n a l x", "ungqr": "COL n n n a l x",
    "orglq": "COL n n n a l x", "unglq": "COL n n n a l x", "gels": "COL N n n n a l b l", "gecon": "COL I n a l t r",
    "pocon": "COL U n a l t r", "gesvd": "COL A A n n a l r b l c l q", "syev": "COL V U n a l r", "heev": "COL V U n a l r",
    "sygv": "COL 1 V U n a l b l r", "hegv": "COL 1 V U n a l b l r", "gtsv": "COL n n x y z b l", "gttrf": "n x y z a p",
    "gttrs": "COL N n n x y z a p b l", "gbtrf": "COL n n 2 1 a l p", "gbtrs": "COL N n 2 1 n a l p b l",
    "gbsv": "COL n 2 1 n a l p b l", "sytrf": "COL U n a l p", "hetrf": "COL U n a l p", "sytrs": "COL U n n a l p b l",
    "hetrs": "COL U n n a l p b l", "sysv": "COL U n n a l p b l", "hesv": "COL U n n a l p b l",
}


def run(kind, function, spec, shift):
    if function.__name__.endswith("geev"):
        spec = "COL V V n a l x y b l c l" if kind in "sd" else "COL V V n a l x b l c l"
    dtype = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}[kind]
    random, raws, args = np.random.default_rng(3), {}, []
    scalar, single = np.array([0.75], dtype), kind in "sc"
    scale, integer = ctypes.c_float if single else ctypes.c_double, ctypes.c_int
    for word in spec.split():
        if word in "prqh":
            values = np.arange(1, N + 1, dtype=np.intc) if word == "p" else np.full(N, 0.5, np.float32 if single else np.float64)
            raws[word] = np.zeros(LD * N * scalar.itemsize + 8, np.uint8)
            raws[word][shift:][: values.nbytes] = np.frombuffer(values.tobytes(), np.uint8)
            args.append(ctypes.c_void_p(raws[word].ctypes.data + shift))
        elif word in "abcxyz":
            values = random.standard_normal(LD * N) * (1 + 0.5j if kind in "cz" else 1) + 30 * (np.arange(LD * N) % (LD + 1) == 0)
            raws[word] = np.zeros(LD * N * scalar.itemsize + 8, np.uint8)
            raws[word][shift:][: LD * N * scalar.itemsize] = np.frombuffer(values.astype(dtype).tobytes(), np.uint8)
            args.append(ctypes.c_void_p(raws[word].ctypes.data + shift))
        elif word == "s":
            real = {"s": ctypes.c_float, "d": ctypes.c_double}.get(kind)
            args.append(real(0.75) if real else ctypes.c_void_p(scalar.ctypes.data))
        elif word in ("t", "s1"):
            args.append(scale(0.75) if word == "t" else ctypes.byref(scale(0.75)))
        elif word.isupper() and len(word) == 1:
            args.append(ctypes.c_char(word.encode()))
        else:
            args.append(integer(globals()[word] if word.isupper() else {"n": N, "l": LD}.get(word) or int(word)))
    lapacke, before = function.__name__.startswith("LAPACKE"), [raw.tobytes() for raw in raws.values()]
    function.restype = ctypes.c_int if lapacke else None
    status = function(*args)
    assert status == (0 if lapacke else None), f"{function.__name__} at offset {shift}: {status}"
    assert before != [raw.tobytes() for raw in raws.values()], f"{function.__name__} did nothing"
    return b"".join(raw[shift:][: LD * N * scalar.itemsize].tobytes() for raw in raws.values())


if len(sys.argv) > 3:  # a child that passes a scalar at an odd address
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: no crash report for the abort, which can take a second
    wrong = ctypes.byref(ctypes.create_string_buffer(16), 1)
    getattr(library, sys.argv[3])(*[wrong] * 16)
    sys.exit(0)

LAPACK["geev"], tested = "", 0
for prefix, cases in ("cblas_", CASES), ("LAPACKE_", LAPACK):
    for kind, name in [(kind, name) for name in cases for kind in "sdcz" if hasattr(library, f"{prefix}{kind}{name}")]:
        function, tested = getattr(library, f"{prefix}{kind}{name}"), tested + 1
        assert run(kind, function, cases[name], 1) == run(kind, function, cases[name], 0), f"{kind}{name} depends on the alignment"
assert tested > 170, tested

for name in "dgemm_ dtrsm_ dsyrk_ dgemv_ dger_ dsymv_ dsyr_ dtrsv_ dgbmv_ ddot_ dgetrf_ dgetrs_ dgesv_ dpotrf_ zpotrf_ dgbtrf_ dgtsv_".split():
    child = subprocess.run([sys.executable, __file__, *sys.argv[1:2], "-", name], capture_output=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    assert child.returncode == -6 and b"misaligned scalar" in child.stderr, f"{name}: {child}"

matrix, result = ctypes.pointer(ctypes.c_double(3)), ctypes.pointer(ctypes.c_double(0))
sizes = ctypes.create_string_buffer(b"\0" + (1).to_bytes(ctypes.sizeof(ctypes.c_int), sys.byteorder))
one, no, scale = ctypes.byref(ctypes.c_int(1)), ctypes.byref(ctypes.c_int(NO)), ctypes.byref(ctypes.c_double(1))
library.cblas_dgemm_batch(COL, no, no, one, one, one, scale, ctypes.byref(matrix), one, ctypes.byref(matrix), one,
                          scale, ctypes.byref(result), one, 1, ctypes.byref(sizes, 1))
assert result[0] == 9, "grouped products depend on the alignment of the group sizes"
print("Vector and matrix routines accept arrays at any address")
