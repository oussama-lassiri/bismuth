#!/usr/bin/env python3
"""Lattice Dirac C interface, edge behaviour. Usage: abi_dirac.py <bismuth lib> [reference lib, unused]."""
import ctypes as C
import resource
import sys

import numpy as np

lib = C.CDLL(sys.argv[1])
lib.bismuth_dirac_setup.restype = C.c_void_p
lib.bismuth_dirac_setup.argtypes = [C.c_int] * 4 + [C.c_double] * 2 + [C.c_void_p]
lib.bismuth_dirac_destroy.argtypes = [C.c_void_p]


def accepted(links):
    data = None if links is None else np.ascontiguousarray(links, np.complex128).ctypes.data_as(C.c_void_p)
    op = lib.bismuth_dirac_setup(4, 4, 4, 4, 0.1, 1.0, data)
    lib.bismuth_dirac_destroy(op)
    return op is not None


rng = np.random.default_rng(1)
q = np.linalg.qr(rng.standard_normal((4, 4, 4, 4, 4, 3, 3)) + 1j * rng.standard_normal((4, 4, 4, 4, 4, 3, 3)))[0]
su3 = q / np.linalg.det(q)[..., None, None] ** (1 / 3)
assert accepted(None) and accepted(su3) and accepted(su3.astype(np.complex64)) and accepted(np.round(su3, 6))
sign, row, one = su3.copy(), su3.copy(), su3.copy()
sign[-1, :, :, :, 0] *= -1  # antiperiodic sign already in the links
row[..., 2, :] = np.nan
one[1, 2, 3, 0, 2, 1, 1] += 1e-3
for name, bad in [("sign", sign), ("scaled", 0.99 * su3), ("phase", np.exp(0.1j) * su3), ("row", row), ("one", one)]:
    assert not accepted(bad), name
lib.bismuth_dirac_solve_mrhs.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_double, C.c_int, C.c_void_p, C.c_void_p]
answers = []
for shift in (0, 1):  # arrays may start at any address
    links, rhs = (np.frombuffer(b"\0" * shift + a.tobytes(), np.uint8) for a in (su3, rng.standard_normal(2 * 256 * 24) if shift == 0 else first))
    first, out = rhs[shift:].view(np.uint8), np.zeros(2 * 256 * 24 * 8 + 1, np.uint8)
    op = lib.bismuth_dirac_setup(4, 4, 4, 4, 0.5, 1.0, links.ctypes.data + shift)
    assert op and lib.bismuth_dirac_solve_mrhs(op, 2, rhs.ctypes.data + shift, out.ctypes.data + shift, 1e-10, 500, None, None) == 0
    answers.append(out[shift:][: 2 * 256 * 24 * 8].tobytes())
    lib.bismuth_dirac_destroy(op)
assert answers[0] == answers[1] and any(answers[0]), "the answer depends on the alignment"
# Too large for memory: NULL or -1 instead of an abort. The address limit makes an unrepaired build fail safely.
resource.setrlimit(resource.RLIMIT_AS, (16 << 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
for side in (1000, 65536):
    assert lib.bismuth_dirac_setup(side, side, side, side, 0.1, 1.0, None) is None, side
op, buf = lib.bismuth_dirac_setup(2, 2, 2, 2, 0.1, 1.0, None), (C.c_double * 1)()
assert lib.bismuth_dirac_solve_mrhs(op, 2_000_000_000, buf, buf, 1e-10, 10, None, None) == -1
lib.bismuth_dirac_destroy(op)
print("DIRAC ABI PASS")
