"""Small CPU sanity test. Input: GPU270 ritz.rs JSONL from the independent tiny field."""

import json
from pathlib import Path

import numpy as np


def probe(h, a, d=12):
    eye = np.eye(len(h))
    b = a * h - (a - 1) * eye
    q = np.linalg.matrix_power(h @ b, d // 2)
    y = eye
    prefix = eye
    peak = 0.0
    for i in range(d - 1):
        prior = y
        y = eye + h @ prior
        if not i % 2:
            y = a * y - (a - 1) * prior
        prefix = (h if i % 2 else b) @ prefix
        peak = max(peak, np.linalg.norm(prefix, 2))
    defect = np.linalg.norm((eye - h) @ y - (eye - q))
    if not np.isfinite(defect) or defect > 1e-11:
        raise ArithmeticError("inconsistent correction")
    if a > 1 and np.linalg.norm(q - np.linalg.matrix_power(h, d)) < 1e-3:
        raise ArithmeticError("negative control did not distinguish plain correction")
    return [
        np.max(np.abs(np.linalg.eigvals(q))),
        np.linalg.norm(q[:, 0]),
        np.linalg.norm(q, 2),
        peak,
        defect,
    ]


if __name__ == "__main__":
    cols = [json.loads(s) for s in Path("ritz.jsonl").read_text().splitlines()]
    assert len(cols) == 96
    H = np.zeros((96, 96))
    for j, c in enumerate(cols):
        H[: j + 2, j] = c[:96]
    print("n degree a spectral_radius probe_norm worst_norm prefix_peak defect")
    for n in (48, 72, 96):
        for degree in (6, 8, 12):
            for a in (1, 2, 2.375, 2.625, 3):
                print(n, degree, a, *[f"{v:.6g}" for v in probe(H[:n, :n], a, degree)])
    # A mode outside the sampled spectrum can be magnified instead of suppressed.
    for a in (2.0, 2.375, 2.625):
        z = -0.6
        assert abs(z * (a * z - (a - 1))) > 1 and abs(z**12) < 0.003
