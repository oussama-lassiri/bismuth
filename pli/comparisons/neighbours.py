"""Does fitting neighbours together blur the borders of fibre bundles, and what do badly aligned views cost?

    python pli/comparisons/neighbours.py [name_NTransmittance name_Retardation name_direction]

The images are the same as for race_fastpli.py. No public measurements with tilts were found, so the five views are
simulated, as the LMP-3D takes them: 9 filter angles, 3.9 degrees inside the tissue, and the camera noise measured by
D. Schmitz (thesis, Wuppertal 2020, section 7.1: variance 1.6 times the mean, at a mean of 1000 to 3000).

Without images: two drawn bundles that meet at a straight border, and thin stripes. With images: direction and retardation of every pixel are
the measured ones and the inclination is the one PLImig's rules give, so bundles and borders are real. A flat measurement
does not tell up from down. Pixels where that makes the slope jump are left out.

"Lean" is how far the result at a border turns towards the fibre on the other side, in percent of the angle between the two.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, shift, uniform_filter

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "python"), str(here)]
import bismuth_pli as bismuth  # noqa: E402
from compare import angle, axis  # noqa: E402

ANGLES, TILT, GAIN, LIGHT, SIDE = 9, np.radians(3.9), 1.6, 4000.0, 896


def views(v, thickness, rng, misplaced=0.0, slant=0.0):
    """Images [tilt, angle, rows, columns]. misplaced: pixels by which every tilted view lies too far out in its direction.
    slant: pixels that slanted light crosses sideways in the section; to first order the signal is the mean along this way."""
    v, out = np.moveaxis(v, -1, 0), np.empty((5, ANGLES) + thickness.shape, np.float32)
    for q in range(5):
        a, psi = (0.0, 0.0) if q == 0 else (TILT, (q - 1) * np.pi / 2)
        c, s, k = np.round(np.cos(psi)), np.round(np.sin(psi)), np.cos(a)
        x = (k * c * c + s * s) * v[0] + (k - 1) * s * c * v[1] + c * np.sin(a) * v[2]
        y = (k - 1) * s * c * v[0] + (k * s * s + c * c) * v[1] + s * np.sin(a) * v[2]
        delay, twice = np.sin(np.pi / 2 * thickness / k * (x * x + y * y)), 2 * np.arctan2(y, x)
        signal = [delay * np.cos(twice), delay * np.sin(twice)]
        ways = [misplaced + w for w in (np.linspace(-slant / 2, slant / 2, 7) if slant else [0.0])]
        if q and any(ways):
            signal = [sum(shift(z, (s * w, c * w), order=1, mode="nearest") for w in ways) / len(ways) for z in signal]
        for i, r in enumerate(np.pi * np.arange(ANGLES) / ANGLES):
            light = LIGHT / 2 * (1 + np.sin(2 * r) * signal[0] - np.cos(2 * r) * signal[1])
            out[q, i] = rng.negative_binomial(np.maximum(light, 1e-9) / (GAIN - 1), 1 / GAIN)
    return out


def results(images):
    """The fibre axes found by every method."""
    methods = {"alone": (images, 0), **{f"radius {r}": (images, r) for r in (1, 2, 3)}, "images averaged 3x3": (uniform_filter(images, (0, 0, 3, 3)), 0)}
    for name, (seen, radius) in methods.items():
        found = bismuth.fit(seen, bismuth.five_tilts(TILT), GAIN, radius=radius)
        yield name, axis(found["direction"], found["inclination"])


def lean(found, own, other):
    """Median turn from the own fibre towards the other one, in percent of the angle between them."""
    alike = lambda a: a * np.where((a * own).sum(-1, keepdims=True) < 0, -1, 1)  # noqa: E731
    found, other = alike(found), alike(other)
    across = other - (own * other).sum(-1, keepdims=True) * own
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    return 100 * np.median(np.degrees(np.arctan2((found * across).sum(-1), (found * own).sum(-1))) / angle(own, other))


def drawn():
    print("== Two drawn bundles, within two pixels of their border: lean in % | mean angle to the true fibre in degrees ==")
    rng, n = np.random.default_rng(5), 512
    for thickness in (0.08, 0.2, 0.5):
        for gap in (3, 6, 10, 20, 40, 80):
            left = np.arange(n) < n // 2
            own, other = (axis(np.radians(30.0 + gap * side) * np.ones((n, 1)), np.full((n, n), np.radians(20))) for side in (~left, left))
            at = np.s_[:, n // 2 - 2:n // 2 + 2]
            row = [f"{name} {lean(found[at], own[at], other[at]):5.1f} | {angle(found, own)[at].mean():4.1f}" for name, found in results(views(own, np.full((n, n), thickness), rng))]
            print(f"retardation {np.sin(np.pi / 2 * thickness * np.cos(np.radians(20)) ** 2):.2f}, {gap:2d} deg apart:  " + "   ".join(row))


def stripes():
    print("\n== Stripes in even tissue, 20 degrees up instead of down: mean error in degrees, share with the wrong slope, share within the error bars ==")
    rng, n = np.random.default_rng(4), 256
    for retardation in (0.08, 0.24, 0.5):
        for wide in (1, 2, 3, 5, 7):
            inside = np.broadcast_to(np.arange(n) % 32 < wide, (n, n))
            slope = np.radians(np.where(inside, -20.0, 20.0))
            v, thickness = axis(np.full((n, n), 0.6), slope), np.full((n, n), np.arcsin(retardation) * 2 / np.pi / np.cos(np.radians(20)) ** 2)
            seen, row = views(v, thickness, rng), []
            for name, images, radius in (("alone", seen, 0), ("averaged 3x3", uniform_filter(seen, (0, 0, 3, 3)), 0), ("radius 3", seen, 3), ("radius 5", seen, 5)):
                f = bismuth.fit(images, bismuth.five_tilts(TILT), GAIN, radius=radius)
                found = np.where(np.cos(f["direction"] - 0.6) < 0, -1, 1) * f["inclination"]
                off, hit = angle(axis(f["direction"], f["inclination"]), v), np.abs(found - slope) < 1.96 * f["inclination_error"]
                row.append(f"{name} {off[inside].mean():4.1f} {(found > 0)[inside].mean():4.0%} {hit[inside].mean():4.0%}")
            print(f"retardation {retardation:.2f}, {wide} pixels:  " + "   ".join(row))


def border(v, signal):
    """Angle to the most different fibre up to two pixels away, that fibre, and where the slope jumps to its mirror image.
    Only pixels with a clear signal on both sides count."""
    most, other, jump = np.zeros(signal.shape), np.zeros(v.shape), np.zeros(signal.shape, bool)
    for step in ((0, 1), (1, 0), (0, -1), (-1, 0), (0, 2), (2, 0), (0, -2), (-2, 0)):
        w, clear = np.roll(v, step, (0, 1)), (signal > 0.1) & (np.roll(signal, step, (0, 1)) > 0.1)
        full = angle(v, w)
        gap = np.minimum(full, angle(v, w * [1, 1, -1])) * clear
        jump |= clear & (full > gap + 5)
        more = gap > most
        most[more], other[more] = gap[more], w[more]
    return most, other, jump


def chosen(transmittance, retardation, direction, side=SIDE):
    """Fibre axis, relative thickness and retardation in the window of the section with the most borders."""
    t, r, d = (np.asarray(bismuth.read(p)[0], np.float32) for p in (transmittance, retardation, direction))
    a = np.minimum(np.radians(bismuth.section(t, r)["inclination"].astype(float)), np.radians(80))
    phase = np.arcsin(np.clip(r.astype(float), 0, 0.999)) * 2 / np.pi
    a = np.where(phase / np.cos(a) ** 2 > 0.95, np.arccos(np.sqrt(np.minimum(phase / 0.95, 1))), a)
    v = axis(d, a)
    borders = border(v, r)[0] > 20
    windows = [np.s_[y:y + side, x:x + side] for y in range(0, r.shape[0] - side, side // 4) for x in range(0, r.shape[1] - side, side // 4)]
    at = max(windows, key=lambda w: borders[w].sum() * ((r[w] > 0).mean() > 0.98))
    r, d, a, phase = r[at], d[at], a[at], phase[at]
    # Put the jump of the direction from 180 to 0 degrees where the window has the fewest fibres.
    h = np.histogram(d, 36, (0, np.pi), weights=r)[0]
    cut = (np.argmin(h + np.roll(h, 1) + np.roll(h, -1)) + 0.5) * np.pi / 36
    return axis((d - cut) % np.pi + cut, a), phase / np.cos(a) ** 2, r


def section(*names):
    v, thickness, r = chosen(*names)
    gap, other, jump = border(v, r)
    use = ~binary_dilation(jump)
    use[:8], use[-8:], use[:, :8], use[:, -8:] = False, False, False, False
    calm = use & ~binary_dilation(gap > 20, iterations=2)
    groups = {"strong": calm & (r > 0.3), "medium": calm & (r > 0.1) & (r <= 0.3), "weak": calm & (r > 0.02) & (r <= 0.1), "borders": use & (gap > 20)}
    print(f"\n== {Path(names[1]).stem}, {SIDE} x {SIDE} pixels with the most borders: mean angle to the true fibre in degrees ==")
    print(f"pixels: {', '.join(f'{k} {g.sum()}' for k, g in groups.items())}; median angle at borders {np.median(gap[groups['borders']]):.0f} deg; left out at slope jumps {1 - use.mean():.0%}")
    for misplaced, slant in ((0, 0), (0.25, 0), (0.5, 0), (1, 0), (0, 2.2)):
        print(f"tilted views {misplaced} pixels out of place, slanted light crosses {slant} pixels\n{'':22s}" + "".join(f"{k:>9s}" for k in groups) + "   lean in %")
        for name, found in results(views(v, thickness, np.random.default_rng(7), misplaced, slant)):
            e, b = angle(found, v), groups["borders"]
            print(f"  {name:20s}" + "".join(f"{e[g].mean():9.2f}" for g in groups.values()) + f"{lean(found[b], v[b], other[b]):11.1f}", flush=True)


if __name__ == "__main__":
    section(*sys.argv[1:]) if len(sys.argv) > 1 else (drawn(), stripes())
