"""Model tests only. Not a substitute for the full, independent Dirac check."""

import json
from pathlib import Path

import numpy as np

rng = np.random.default_rng(274)
K = np.diag(np.linspace(-0.15, 0.88, 24) + 0.07j)
K += 0.02 * np.triu(rng.normal(size=K.shape) + 1j * rng.normal(size=K.shape), 1)
b = (rng.normal(size=(24, 16)) + 1j * rng.normal(size=(24, 16))) * 2.0 ** np.linspace(-70, 70, 16)
b[:, 0] = 0
scale = np.linalg.norm(b, axis=0)
scale[0] = 1
for mass, a, cap in (("charm", 1.9, 8), ("light", 2.625, 44)):
    z = b.copy()
    y = np.zeros_like(z)
    worst = 0.0
    for p in range(cap):
        u = a * (K @ z) + (1 - a) * z
        y += a * z + u
        z = K @ u
        e = np.linalg.norm(b - y + K @ y - z, axis=0) / scale
        if not (np.all(e < 1.0e-13) and np.all(y[:, 0] == 0)):
            raise ValueError((p, e))
        worst = max(worst, max(e))
    print(mass, "prefixes", cap, "max identity error", worst)
    if abs(-0.6 * (1 - 1.6 * a)) <= 1:
        raise ValueError("lost divergence example")

# Development probe, NOT a spectral enclosure, least-squares solve or prediction.
h = np.zeros((97, 96))
rows = (Path(__file__).resolve().parents[1] / "gpu272/ritz.jsonl").read_text().splitlines()
if len(rows) != 96:
    raise ValueError("probe length")
for j, line in enumerate(rows):
    h[: j + 2, j] = json.loads(line)
z = np.linalg.eigvals(h[:-1])
for k in (z, 0.775 * z):
    a = np.linspace(1.0, 3.0, 2001)
    gain = np.max(abs(k[:, None] * (1 + a * (k[:, None] - 1))), axis=0)
    print(
        "Light" if k is z else "scaled surrogate",
        "best a",
        a[gain.argmin()],
        "pair radius",
        min(gain),
    )
