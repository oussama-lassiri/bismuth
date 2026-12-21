"""Audit stored matrices independently of eigensolver sign or basis order."""

import sys
from pathlib import Path

import numpy as np


def check(folder, k, double):
    gram, h, g = (
        np.fromfile(folder / "pencil.bin", dtype="<c16").reshape(3, 128, 128).transpose(0, 2, 1)
    )
    z = np.fromfile(folder / "coef.bin", dtype="<c16").reshape(k, 128).T
    inv = np.fromfile(folder / "inverse.bin", dtype="<c16" if double else "<c8").reshape(k, k).T
    for m in (gram, h, g):
        if not np.isfinite(m).all() or np.linalg.norm(m - m.conj().T) > 1e-9 * np.linalg.norm(m):
            raise ValueError(f"{folder}: pencil")
    zh = z.conj().T
    np.testing.assert_allclose(zh @ gram @ z, np.eye(k), rtol=0, atol=1e-6)
    e = zh @ h @ z
    u, s, vh = np.linalg.svd(e)
    keep = s >= max(1e-14, s[0] * 1e-5)
    cond, dropped = (folder / "ritz.meta").read_text().split()
    if int(dropped) != k - sum(keep) or not 1 <= float(cond) <= 1e5:
        raise ValueError(f"{folder}: truncation")
    np.testing.assert_allclose(s[0] / s[keep][-1], float(cond), rtol=1e-5)
    expected = (vh.conj().T[:, keep] / s[keep]) @ u[:, keep].conj().T
    err = np.linalg.norm(inv - expected) / np.linalg.norm(expected)
    if not err < 1e-6:
        raise ValueError(f"{folder}: inverse")
    print(folder.name, "independent SVD relative difference", err)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for double, base in [(False, root), (True, root / "fp64")]:
        for n in (8, 24):
            for rank in (32, 64):
                (folder,) = base.glob(f"trial-{n}-{rank}.*")
                check(folder, rank, double)
