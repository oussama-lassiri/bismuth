#!/usr/bin/env python3
"""Lattice Dirac C interface, edge behaviour. Usage: abi_dirac.py <bismuth lib> [reference lib, unused]."""
import ctypes as C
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
print("DIRAC ABI PASS")
