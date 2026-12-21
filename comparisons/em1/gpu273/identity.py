"""Non-normal, complex 16-column checks of the streamed prefix, not a spectral proof."""

import json
import sys
from pathlib import Path

import numpy as np

a = 2.625
h = np.zeros((97, 96))
rows = Path(sys.argv[1]).read_text().splitlines()
if len(rows) != 96:
    raise ValueError("incomplete probe")
for j, row in enumerate(rows):
    h[: j + 2, j] = json.loads(row)
z = np.linalg.eigvals(h[:-1])
radius = max(abs(z * (a * z + 1 - a)))
print("sample max |KB|", radius, "log drop", -np.log(radius))

rng = np.random.default_rng(273)
K = (
    np.diag(np.linspace(0.1, 0.94, 24) + 0.05j)
    + np.triu(rng.normal(size=(24, 24)) + 1j * rng.normal(size=(24, 24)), 1) * 0.03
)
b = (rng.normal(size=(24, 16)) + 1j * rng.normal(size=(24, 16))) * 10 ** np.linspace(-15, 15, 16)
b[:, 0] = 0
scale = np.linalg.norm(b, axis=0)
scale[0] = 1
p = b.copy()
answer = np.zeros_like(p)
for j in range(1, 45):
    v = a * (K @ p) + (1 - a) * p
    answer += a * p + v
    p = K @ v
    err = max(np.linalg.norm(b - (answer - K @ answer) - p, axis=0) / scale)
    if not (err < 1e-13 and np.all(answer[:, 0] == 0)):
        raise ValueError((j, err))
    if j in (1, 2, 8, 40, 44):
        print(j, "pairs: maximum scaled identity error", err)
bad = -0.6
gain = abs(bad * (a * bad + 1 - a))
if gain <= 1:
    raise ValueError("lost counterexample")
print("outside-probe counterexample K=-.6 pair gain", gain)
