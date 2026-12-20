"""Minimum area enclosing axis-aligned ellipse on the small Arnoldi probe only."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def hull():
    h = np.zeros((97, 96))
    rows = Path(__file__).with_name("ritz.jsonl").read_text().splitlines()
    if len(rows) != 96:
        raise ValueError("incomplete probe")
    for j, row in enumerate(rows):
        h[: j + 2, j] = json.loads(row)
    return np.linalg.eigvals(h[:-1])


def fit(z):
    def feasible(p):
        a, b, d = p
        return 1 - (a * z.real + d) ** 2 - (b * z.imag) ** 2

    r = minimize(
        lambda p: -np.log(p[:2]).sum(),
        [1.0, 1.0, 0.0],
        method="SLSQP",
        bounds=[(1e-6, None), (1e-6, None), (None, None)],
        constraints={"type": "ineq", "fun": feasible},
        tol=1e-12,
    )
    if not r.success or min(feasible(r.x)) < -1e-9:
        raise ValueError(r.message)
    a, b, d = r.x
    return -d / a, 1.000000001 / a, 1.000000001 / b


def coeff(c, a, b, kind):
    if not (a > b > 0 and c + a < 1):
        raise ValueError("inadmissible ellipse")
    f = np.sqrt(a * a - b * b)
    w = (1 - c) / f
    t = np.cosh(np.arange(13) * np.arccosh(w))
    roots = c + f * np.cos((2 * np.arange(12) + 1) * np.pi / 24)
    if kind == "leja":
        roots = roots[np.array([[j, 11 - j] for j in range(6)]).ravel()]
        return np.array([[1 / (1 - r), -r / (1 - r), 0.0] for r in roots])
    if kind != "three":
        raise ValueError(kind)
    rho = np.r_[1, 2 * w * t[1:-1] / t[2:]]
    return np.array([rho / (1 - c), -c * rho / (1 - c), 1 - rho]).T


if __name__ == "__main__":
    z = hull()
    c, a, b = fit(z)
    f = np.sqrt(a * a - b * b)
    print(
        "sample ellipse",
        c,
        a,
        b,
        f,
        "outside draft",
        sum(((z.real - 0.359) / 0.601) ** 2 + (z.imag / 0.448) ** 2 > 1),
    )
    for variant in ["leja", "three"]:
        q = coeff(c, a, b, variant)
        x = np.r_[z, 1.0, 0.96, 0.985]
        v, u = 1, 0
        y, w = 0, 0
        peak = 0
        for alpha, beta, gamma in q:
            v, u = (alpha * x + beta) * v + gamma * u, v
            y, w = alpha + (alpha * x + beta) * y + gamma * w, y
            peak = max(peak, abs(v[:96]).max())
            np.testing.assert_allclose(1 - (1 - x) * y, v, atol=1e-12)
        np.testing.assert_allclose(
            v,
            np.cos(12 * np.arccos((x - c) / f)) / np.cosh(12 * np.arccosh((1 - c) / f)),
            atol=1e-12,
        )
        print(variant, "peak", peak, "slope", y[-3], "sample worst", max(abs(v[:96])))
    # Scalar diagnostics only. A Ritz-value bound need not bound a non-normal matrix norm.
    for name, val in {
        "Pair12": (z * (2 * z - 1)) ** 6,
        "Crest12": (z * (2.625 * z - 1.625)) ** 6,
        "Cheb12": v[:96],
    }.items():
        print(name, "sample |Q| median, p90, max", *np.quantile(abs(val), [0.5, 0.9, 1]))
    # Even knowing a complex eigenvalue of I-Q exactly does not identify a unique K root.
    pair = np.polynomial.Polynomial([0.0, -1.0, 2.0]) ** 6
    preimages = (pair - 0.1).roots()
    np.testing.assert_allclose(pair(preimages), 0.1, atol=1e-10)
    print(
        "Pair12 A_Q=0.9 preimages",
        len(preimages),
        "range of Re",
        min(preimages.real),
        max(preimages.real),
    )
