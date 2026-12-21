"""Offline diagnostic only. NumPy never participates in building or running the solver."""

import json
from pathlib import Path

import numpy as np


def probe(a, d, c):
    ident = np.eye(len(a))
    b = (a - c * ident) / (1 - c)
    # Mirror both recurrences, including the plain last factor in the inner solve.
    q = ident
    p = ident
    plain = ident
    peak = 0
    for i in range(d):
        step = b if i % 2 == 0 else a
        q = step @ q
        peak = max(peak, np.linalg.norm(q, 2))
        if i < d - 1:
            p = (ident + a @ p - c * p) / (1 - c) if i % 2 == 0 else ident + a @ p
            plain = ident + a @ plain
    defect = np.linalg.norm((ident - a) @ p - (ident - q), 2)
    assert defect < 1e-11
    if c == 0.5:
        assert np.linalg.norm((ident - a) @ plain - (ident - q), 2) > 0.01, (
            "mismatched correction undetected"
        )
    z = np.linalg.eigvals(a)
    return (
        max(abs((z * (z - c) / (1 - c)) ** (d // 2))),
        np.linalg.norm(q[:, 0]),
        np.linalg.norm(q, 2),
        peak,
        defect,
    )


h = np.zeros((97, 96))
lines = Path("ritz.jsonl").read_text().splitlines()
assert len(lines) == 96
for j, line in enumerate(lines):
    vals = json.loads(line)
    assert len(vals) == j + 2
    h[: j + 2, j] = vals
assert np.isfinite(h).all()
for n in (48, 72, 96):
    a = h[:n, :n]
    z = np.linalg.eigvals(a)
    print(
        "order",
        n,
        "Re min/max, |Im| max, radius",
        z.real.min(),
        z.real.max(),
        np.abs(z.imag).max(),
        abs(z).max(),
    )
    print("degree shift radius typical norm peak_prefix identity_defect")
    for d, c in [(8, 0), (12, 0), (12, 0.50), (12, 0.56), (12, 0.63)]:
        print(d, c, *(f"{x:.6g}" for x in probe(a, d, c)))
    for d in (6, 8, 12):
        probe(a, d, 0.5)
print("PASS: matching post-corrections; plain corrections fail the shifted identity")
