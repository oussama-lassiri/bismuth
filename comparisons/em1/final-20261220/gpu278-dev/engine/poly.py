"""Fit nested polynomials on the tuning field's Krylov data and test on another field, in exact arithmetic.
q(K) = sum c_j K^j, j = 0..d, costs d applications; residual r' = r - (1-K) q(K) r."""
import numpy as np
COLS = ["0", "407", "731"]
def load(field, col):
    H = np.fromfile(f"H/{field}.{col}.bin", complex); m = int((np.sqrt(1 + 4*H.size) - 1)/2)
    return H.reshape(m+1, m)
def K(H, v):
    n = np.flatnonzero(v)[-1] + 1; w = np.zeros_like(v); w[:n+1] = H[:n+1, :n] @ v[:n]; return w
def powers(H, r, d):
    P = [r]
    for _ in range(d+1): P.append(K(H, P[-1]))
    return np.array(P).T                      # K^j r, j = 0..d+1
def system(H, r, d):
    P = powers(H, r, d); return P[:, :-1] - P[:, 1:]   # (1-K) K^j r
def fit(data, d, ridge=0):
    """Minimise the summed squared relative residuals; real coefficients."""
    A, b = [], []
    for H, r in data:
        n = np.linalg.norm(r); S = system(H, r, d)/n
        A += [S.real, S.imag]; b += [r.real/n, r.imag/n]
    A, b = np.vstack(A), np.concatenate(b)
    if ridge: A = np.vstack([A, ridge*np.eye(d+1)]); b = np.concatenate([b, ridge*np.ones(d+1)])
    return np.linalg.lstsq(A, b, rcond=None)[0]
def step(H, r, c): return r - system(H, r, len(c)-1) @ c
def duet(H, r, pairs, a=2.2):
    for _ in range(pairs):
        u = a*K(H, r) + (1-a)*r; r = K(H, u)
    return r
def start(H): e = np.zeros(H.shape[0], complex); e[0] = 1; return e
def gain(r, s): return np.log(np.linalg.norm(r)/np.linalg.norm(s))
if __name__ == "__main__":
    D = {f: [load(f, c) for c in COLS] for f in ("em1-t30", "em1-t36")}
    for pairs in (12, 16, 20, 24):
        d = 2*pairs - 1
        out = []
        for f in D:
            R = [start(H) for H in D[f]]; g = []
            for cyc in range(min(3, 140//(d+1))):
                S = [duet(H, r, pairs) for H, r in zip(D[f], R)]; g.append(min(gain(r, s) for r, s in zip(R, S))); R = S
            out.append(" ".join("%.2f" % x for x in g))
        print("K %2d duet       tune %s | test %s" % (d, *out))
        for ridge in (0, 1e-5, 1e-4, 1e-3):
            R = {f: [start(H) for H in D[f]] for f in D}; g = {f: [] for f in D}; big = []
            for cyc in range(min(3, 140//(d+1))):
                c = fit(list(zip(D["em1-t30"], R["em1-t30"])), d, ridge); big.append(abs(c).max())
                for f in D:
                    S = [step(H, r, c) for H, r in zip(D[f], R[f])]; g[f].append(min(gain(r, s) for r, s in zip(R[f], S))); R[f] = S
            print("K %2d fit %.0e  tune %s | test %s | max |c| %s" % (d, ridge, *[" ".join("%.2f" % x for x in g[f]) for f in D], " ".join("%.1f" % b for b in big)))
