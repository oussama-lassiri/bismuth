"""Generate four spin inputs from each eigenvector on a real spatial slice of our test field."""

import hashlib
import struct
import subprocess as sp
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

t, nev = map(int, sys.argv[1:])
root = Path.cwd()
assert 1 <= nev <= 200
sp.run(
    [str(root / "engine/bench_openblas"), "links", "0.15", str(t + 1), str(t), "1"],
    check=True,
)
with open("links.bin", "rb") as f:
    dims = struct.unpack("<4i", f.read(16))
    links = np.fromfile(f, dtype="<c16").reshape(-1, 3, 3, 3)
n = len(links)
indices = np.arange(n).reshape(dims[1:])
p = np.arange(3)
a = sparse.csr_matrix((n * 3, n * 3), dtype=complex)
for mu in range(3):
    dst = np.roll(indices, -1, axis=mu).ravel()
    row = np.broadcast_to(
        (np.arange(n) * 3)[:, None, None] + p[None, :, None], (n, 3, 3)
    )
    col = np.broadcast_to((dst * 3)[:, None, None] + p[None, None, :], (n, 3, 3))
    a += sparse.coo_matrix(
        (links[:, mu].ravel(), (row.ravel(), col.ravel())), shape=a.shape
    )
lap = 6 * sparse.eye(3 * n) - a - a.getH()
rng = np.random.default_rng(116)
w, v = eigsh(lap, k=nev, which="SA", tol=1e-12, v0=rng.standard_normal(3 * n))
order = w.argsort()
w, v = w[order], v[:, order]
err = np.max(np.linalg.norm(lap @ v - v * w, axis=0))
orth = np.max(np.abs(v.conj().T @ v - np.eye(nev)))
assert max(err, orth) < 1e-9
print("SPIN", dims, t, nev, "eigen error", err, "orthogonality", orth)

out = root / "modes"
(out / "prop").mkdir(parents=True)
for i in range(nev):
    norm = float(np.sum(np.abs(v[:, i]) ** 2))
    recorded_norm = 1.0 if abs(norm - 1.0) <= 32 * np.finfo(float).eps else norm
    for spin in range(4):
        field = np.zeros((n, 4, 3), dtype="<c16")
        field[:, spin, :] = v[:, i].reshape(n, 3)
        file = out / "prop" / f"Em1Per_n1.s{4 * nev + 4 * i + spin}"
        with file.open("xb") as f:
            f.write(struct.pack("<5id", *dims, 0, recorded_norm))
            f.seek(28 + t * n * 192)
            field.tofile(f)
            f.truncate(28 + dims[0] * n * 192)
(out / "time").write_text(str(t))
(out / "count").write_text(str(4 * nev))
h = hashlib.sha256()
with (root / "cnfg/Em1Per_n1").open("rb") as f:
    for buf in iter(lambda: f.read(1 << 20), b""):
        h.update(buf)
(out / "gauge.sha256").write_text(h.hexdigest())
print("MODES COMPLETE", out, flush=True)
