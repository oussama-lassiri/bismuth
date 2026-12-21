"""Offline, small projected pencil only. No spinor leaves GPU for this step."""

import sys

import numpy as np
from scipy import linalg as la


def hermitian(x):
    error = la.norm(x - x.conj().T) / max(la.norm(x), 1e-300)
    if not np.isfinite(error) or error > 1e-9:
        raise ValueError(f"broken metric {error}")
    return (x + x.conj().T) * 0.5


def solve(gram, h, g, rank):
    norms = np.sqrt(np.maximum(0, np.diag(gram).real))
    scale = 1 / np.where(norms > 0, norms, 1.0)

    def normalized(x):
        return hermitian(scale[:, None] * x * scale)

    f, h, g = map(normalized, (gram, h, g))
    # Rank-revealing Gram whitening; skip dependent search directions.
    v, q = la.eigh(f)
    good = v > max(1e-10 * v[-1], 1e-14)
    if good.sum() < rank:
        raise ValueError("insufficient independent vectors")
    q = q[:, good] / np.sqrt(v[good])
    if la.norm(q.conj().T @ f @ q - np.eye(q.shape[1])) > 1e-5:
        raise ValueError("unstable whitening")
    hp = hermitian(q.conj().T @ h @ q)
    gp = hermitian(q.conj().T @ g @ q)
    # G is indefinite: a Hermitian-definite eigenproblem is inappropriate.
    val, vec = la.eig(hp, gp)
    order = np.argsort(abs(val))[:rank]
    if not np.isfinite(val[order]).all():
        raise ValueError("singular pencil")
    basis, r = la.qr(vec[:, order], mode="economic")
    if min(abs(np.diag(r))) < 1e-9:
        raise ValueError("dependent Ritz vectors")
    z = q @ basis
    e = hermitian(z.conj().T @ h @ z)
    s, l = la.eigh(e)
    keep = abs(s) >= max(1e-5 * max(abs(s)), 1e-14)
    if not keep.any():
        raise ValueError("no stable projected modes")
    cond = max(abs(s[keep])) / min(abs(s[keep]))
    inverse = (l[:, keep] / s[keep]) @ l[:, keep].conj().T
    if not np.all(np.isfinite(inverse)) or cond > 1e5:
        raise ValueError("bad coarse solve")
    print(
        "RITZ",
        rank,
        "independent",
        int(good.sum()),
        "abs_range",
        min(abs(val[order])),
        max(abs(val[order])),
        "cond_retained",
        cond,
        "truncated",
        rank - int(keep.sum()),
        flush=True,
    )
    return scale[:, None] * z, inverse, cond, rank - int(keep.sum())


if __name__ == "__main__":
    rank = int(sys.argv[1])
    matrices = np.fromfile("pencil.bin", dtype="<c16").reshape(3, 128, 128).transpose(0, 2, 1)
    coef, inv, cond, dropped = solve(*matrices, rank)
    coef.T.astype("<c16").tofile("coef.bin")
    inv.T.astype("<c16" if "double" in sys.argv else "<c8").tofile("inverse.bin")
    with open("ritz.meta", "w") as log:
        print(cond, dropped, file=log)
