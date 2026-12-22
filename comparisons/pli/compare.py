"""Compares Bismuth's 3D-PLI tools with the public code of the Fibre Architecture group on simulated measurements.

    git clone https://github.com/3d-pli/fastpli            (tested with commit 39cb21a)
    cargo build --release --manifest-path core/Cargo.toml --features pli-capi
    python comparisons/pli/compare.py path/to/fastpli [fit bars joint odf thresholds]

Needs numpy, scipy and numba. The simulation uses the group's own light model and camera noise (Schmitz et al. 2018).
Both programs get the same numbers. fastPLI's fit runs on one core; set BISMUTH_NUM_THREADS=1 for a fair time per core.
"""
import importlib
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parents[1] / "python"), str(here)]
import bismuth_pli as bismuth  # noqa: E402

GAIN, LIGHT = 3.0, 2500.0
# Filter angles and tilt inside the tissue: the LAP of Schmitz et al. 2018 (8 degrees outside) and the microscope LMP-3D
# (3.9 degrees; D. Schmitz, thesis, Wuppertal 2020, section 7.2; K. Benning, thesis, Wuppertal 2024, section 5.2).
SETUPS = {"18 angles, 5.5 deg": (18, np.radians(5.5)), "9 angles, 3.9 deg": (9, np.radians(3.9))}


def load(checkout):
    """fastPLI's analysis files alone: they need neither its C++ part nor a plotting library."""
    for name in ("matplotlib", "matplotlib.pyplot"):
        sys.modules.setdefault(name, types.ModuleType(name))
    package = types.ModuleType("fastpli_analysis")
    package.__path__ = [str(Path(checkout) / "src/fastpli/analysis")]
    sys.modules["fastpli_analysis"] = package
    return [importlib.import_module("fastpli_analysis." + n) for n in ("rofl", "_ROFL_with_jacobi", "odf")]


def axis(direction, inclination):
    d, i = np.asarray(direction, float), np.asarray(inclination, float)
    return np.stack([np.cos(i) * np.cos(d), np.cos(i) * np.sin(d), np.sin(i)], -1)


def angle(a, b):
    """Angle between fibre axes in degrees."""
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def measure(direction, inclination, thickness, setup, rng):
    """Images [tilt, angle, ...pixels] with camera noise."""
    angles, tilt = SETUPS[setup]
    v, rho = np.moveaxis(axis(direction, inclination), -1, 0), np.pi * np.arange(angles) / angles
    out = np.empty((5, angles) + np.shape(direction), np.float32)
    for t in range(5):
        a, psi = (0.0, 0.0) if t == 0 else (tilt, (t - 1) * np.pi / 2)
        c, s, k = np.cos(psi), np.sin(psi), np.cos(a)
        x = (k * c * c + s * s) * v[0] + (k - 1) * s * c * v[1] + c * np.sin(a) * v[2]
        y = (k - 1) * s * c * v[0] + (k * s * s + c * c) * v[1] + s * np.sin(a) * v[2]
        delay = np.sin(np.pi / 2 * thickness / k * (x * x + y * y))
        for i, r in enumerate(rho):
            light = LIGHT / 2 * (1 + delay * np.sin(2 * (r - np.arctan2(y, x))))
            out[t, i] = rng.negative_binomial(np.maximum(light, 1e-9) / (GAIN - 1), 1 / GAIN)
    return out


def random_fibres(n, rng):
    return rng.uniform(0, np.pi, n), np.arcsin(rng.uniform(-1, 1, n)), rng.uniform(0.05, 0.95, n)


def ours(images, setup, **more):
    return bismuth.fit(images, bismuth.five_tilts(SETUPS[setup][1]), GAIN, **more)


def published(rofl, images, setup):
    return np.array([rofl.rofl(images[..., i].astype(float), tilt_angle=SETUPS[setup][1], gain=GAIN)[:8] for i in range(images.shape[-1])], float)


def fit(rofl):
    print("\n== One pixel at a time ==")
    for setup in SETUPS:
        rng = np.random.default_rng(1)
        fibres = random_fibres(5000, rng)
        images = measure(*fibres, setup, rng)
        published(rofl, images[..., :5], setup)  # compile first
        t = time.perf_counter(); theirs = published(rofl, images, setup); t = (time.perf_counter() - t) / 5000
        mine = ours(images, setup)
        many = np.tile(images, 200)
        times = []
        for _ in range(5):
            s = time.perf_counter(); ours(many, setup); times.append((time.perf_counter() - s) / many.shape[-1])
        ratio = mine["deviation"] / theirs[:, 6] - 1
        truth, a, b = axis(*fibres[:2]), axis(mine["direction"], mine["inclination"]), axis(theirs[:, 0], theirs[:, 1])
        print(f"{setup}: {np.median(times) * 1e6:.2f} us per pixel, fastPLI {t * 1e6:.0f} us (one core)")
        print(f"  weighted error higher than fastPLI's by more than 0.01%: {(ratio > 1e-4).sum()} of 5000 pixels; lower: {(ratio < -1e-4).sum()}")
        print(f"  angle between the two results: median {np.median(angle(a, b)):.5f} deg, 99% below {np.quantile(angle(a, b), .99):.3f} deg")
        print(f"  mean angle to the true fibre: {angle(a, truth).mean():.2f} deg, fastPLI {angle(b, truth).mean():.2f} deg")


def bars(rofl):
    print("\n== Error bars: real scatter of 1000 noisy copies, median error bar of Bismuth and of fastPLI (degrees) ==")
    setup, n = "18 angles, 5.5 deg", 1000
    spread = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
    for thickness in (0.3, 0.6):
        for direction in (30, 60, 120, 150):
            fibre = [np.full(n, v) for v in (np.radians(direction), np.radians(40), thickness)]
            images = measure(*fibre, setup, np.random.default_rng(direction))
            mine, theirs = ours(images, setup), published(rofl, images, setup)
            print(f"thickness {thickness}, direction {direction:3d}: inclination scatter {np.degrees(spread(mine['inclination'])):.2f}, "
                  f"{np.degrees(np.median(mine['inclination_error'])):.2f}, {np.degrees(np.median(theirs[:, 4])):.2f} | direction scatter "
                  f"{np.degrees(spread(mine['direction'])):.2f}, {np.degrees(np.median(mine['direction_error'])):.2f}, {np.degrees(np.median(theirs[:, 3])):.2f}")


def tissue(n, jitter, rng):
    """Four kinds of tissue with straight borders and a thin tract. Also returns the kind and the distance to a border."""
    from scipy.ndimage import distance_transform_edt
    y, x = np.mgrid[:n, :n].astype(float)
    h = n // 2
    kind = 2 * (y >= h) + (x >= h)
    direction = np.choose(kind, [0.6 + 0.5 * np.sin(x / 90), 2.2 + 0.3 * np.sin(y / 60), 1.2 + 0.4 * np.sin((x + y) / 80), 1.0 + 0.3 * np.sin(x / 70)])
    inclination = np.radians(np.choose(kind, [15 + 15 * np.sin(y / 70), 35 + 0 * x, 20 + 10 * np.sin(x / 50), 70 + 0 * x]))
    thickness = np.choose(kind, [0.6, 0.45, 0.08, 0.5])
    tract = (kind == 2) & (np.abs((x - 20) - (y - h) * 0.8) < 1.9)
    kind[tract], direction[tract], inclination[tract], thickness[tract] = 4, np.arctan(1 / 0.8), 0, 0.3
    edge = np.zeros((n, n), bool)
    down, right = kind[:-1] != kind[1:], kind[:, :-1] != kind[:, 1:]
    edge[:-1] |= down; edge[1:] |= down; edge[:, :-1] |= right; edge[:, 1:] |= right
    v = axis(direction, inclination) + rng.normal(0, np.radians(jitter), (n, n, 3))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return v, thickness, kind, distance_transform_edt(~edge) < 2


def joint(_):
    from scipy.ndimage import uniform_filter
    print("\n== Neighbours fitted together: mean angle to the true fibre in degrees ==")
    for setup in SETUPS:
        for jitter in (0, 2, 5):
            n, rng = 512, np.random.default_rng(2)
            v, thickness, kind, edge = tissue(n, jitter, rng)
            images = measure(np.arctan2(v[..., 1], v[..., 0]), np.arcsin(v[..., 2]), thickness, setup, rng)
            print(f"{setup}, fibres of neighbouring pixels scatter by {jitter} deg per axis\n{'':22s}strong crossing  weak  steep  thin tract  borders  pixels used")

            def show(name, found):
                e = angle(axis(found["direction"], found["inclination"]), v)
                print(f"  {name:20s}" + "".join(f"{e[(kind == k) & ~edge].mean():7.2f}" for k in range(4)) + f"{e[kind == 4].mean():9.2f}{e[edge].mean():10.2f}{found['pixels'].mean():10.1f}")
            show("each pixel alone", ours(images, setup))
            for radius in (1, 2, 3):
                show(f"together, radius {radius}", ours(images, setup, radius=radius))
            for w in (3, 7):
                show(f"images averaged {w}x{w}", ours(uniform_filter(images, size=(0, 0, w, w), mode="nearest"), setup))


def distributions(odf):
    from scipy.special import sph_harm_y
    print("\n== Fibre distributions ==")
    rng = np.random.default_rng(3)
    d, i = rng.uniform(0, np.pi, 1000).astype(np.float32), np.arcsin(rng.uniform(-1, 1, 1000)).astype(np.float32)
    mine, theirs = bismuth.distributions(d[None, None], i[None, None], (1, 1, 1000), 12)[0, 0, 0], odf.compute(d, i, bands=12)
    first = 0
    for band in range(0, 13, 2):
        y = [sph_harm_y(band, abs(m), np.pi / 2 - i.astype(float), d.astype(float)) for m in range(-band, band + 1)]
        exact = np.array([(np.sqrt(2) * (y.imag if m < 0 else y.real) if m else y.real).mean() for m, y in zip(range(-band, band + 1), y)])
        part = slice(first, first + 2 * band + 1); first += 2 * band + 1
        print(f"band {band:2d}: largest difference from SciPy {np.abs(mine[part] - exact).max():.0e}, fastPLI {np.abs(theirs[part] - exact).max():.0e}")
    shape = (10, 1000, 1000)
    d, i = rng.uniform(0, np.pi, shape).astype(np.float32), np.arcsin(rng.uniform(-1, 1, shape)).astype(np.float32)
    for block in ((5, 5, 5), (10, 50, 50)):
        times = []
        for _ in range(5):
            t = time.perf_counter(); bismuth.distributions(d, i, block, 6); times.append(time.perf_counter() - t)
        sample = np.prod(block), 1_000_000 // np.prod(block)
        a, b = d.ravel()[:sample[0] * sample[1]].reshape(sample[::-1]), i.ravel()[:sample[0] * sample[1]].reshape(sample[::-1])
        odf.compute(a[:2], b[:2])
        t = time.perf_counter(); odf.compute(a, b, bands=6); t = time.perf_counter() - t
        print(f"band 6, blocks of {block}: {np.median(times) / d.size * 1e9:.0f} ns per pixel, fastPLI {t / a.size * 1e9:.0f} ns (one core)")


def thresholds(_):
    import plimig
    print("\n== Bootstrapped myelin map: Bismuth draws counts, the reference draws pixels as PLImig does (200 draws) ==")
    n, side = 1_000_000, lambda m: m > 0.5
    for seed in range(8):
        t, r, reference, background = plimig.section(n, seed)
        mine, found = bismuth.myelin_probability(t, r, reference, background)
        a, b, none = (plimig.probability(t, r, reference, background, draws, seed * 10 + k) for k, draws in enumerate((200, 200, 0)))
        assert np.allclose((found["retardation"][0], found["transmittance"][0]), a[1], atol=2e-6, rtol=0)
        print(f"image {seed}: mean difference {np.abs(mine - a[0]).mean():.5f}, of two reference runs {np.abs(b[0] - a[0]).mean():.5f}, without bootstrap {np.abs(none[0] - a[0]).mean():.5f}; "
              f"pixels on another side of 1/2: {(side(mine) != side(a[0])).mean():.3%}, {(side(b[0]) != side(a[0])).mean():.3%}, {(side(none[0]) != side(a[0])).mean():.3%}")
    for millions in (1, 10, 100):
        big = [np.tile(v, millions) for v in (t, r)]
        s = time.perf_counter(); bismuth.myelin_probability(*big, reference, background); print(f"{millions} million pixels: {time.perf_counter() - s:.2f} s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    rofl, _, odf = load(sys.argv[1])
    parts = {"fit": (fit, rofl), "bars": (bars, rofl), "joint": (joint, None), "odf": (distributions, odf), "thresholds": (thresholds, None)}
    for name in sys.argv[2:] or parts:
        parts[name][0](parts[name][1])
