"""From five misplaced views to fibres: the published way against `align`, `upright` and `fit`, on simulated tissue.

Bundles of fibres lie in a section of 60 micrometres at any angle and depth. Light goes through 24 layers, in every one the
Stokes vector turns, and tilted light moves sideways on its way. The fit does not know of layers. The views are
those of the LMP-3D: pixels of 1.85 micrometres, 9 filter angles, tilted by 3.9 degrees, with its camera noise. Before the
analysis every tilted view is moved by about a pixel, turned and stretched a little.

python slant.py [seed] [plain | fine | steep | large]    needs numpy, scipy, and OpenCV for the published alignment
python slant.py seed name_NTransmittance name_Retardation name_direction
python slant.py seed sheets
With `real` after that, the camera has the noise found on the glass beside a measured section: weaker, and partly in common
with the next pixels. Measured tissue then also gets slopes like those of real sections. With `doubts`, the analysis is
repeated with wrong settings and damaged views, all aligned.

With images (those of neighbours.py) the tissue is measured: direction and retardation of the window with the most borders,
the inclination from PLImig's rules. Only the depth is made up: every fibre goes on straight along its own axis.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import affine_transform, correlate1d, gaussian_filter, map_coordinates, shift, uniform_filter
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent / "python"), str(here)]
import bismuth_pli as pli  # noqa: E402
from compare import angle, axis  # noqa: E402

PIXEL, THICK, LAYERS, ANGLES, TILT, GAIN, LIGHT = 1.85, 60.0, 24, 9, np.radians(3.9), 1.6, 4000.0
COMMON = 0.0  # what a pixel takes over from the noise of the next ones, as a share of its own
REAL = {"GAIN": 0.42, "COMMON": 0.347}
# Slopes in degrees that part the pixels into tenths, for retardations of 0 to 0.03, to 0.05 and so on. Measured with real
# tilts in sections 1, 9 and 15 of doi.org/10.26165/JUELICH-DATA/2C1HTE (CC0).
CLASSES = [0, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 1.01]
SLOPES = [[0, 1, 3, 5, 8, 11, 14, 19, 25, 36, 88], [0, 3, 6, 8, 12, 15, 19, 23, 30, 40, 86], [0, 3, 6, 9, 12, 16, 20, 25, 33, 50, 85],
          [0, 3, 7, 10, 14, 19, 25, 34, 44, 58, 79], [0, 4, 8, 13, 18, 24, 30, 38, 46, 55, 74], [0, 4, 7, 11, 15, 19, 24, 30, 36, 45, 72],
          [0, 3, 6, 9, 12, 15, 18, 22, 27, 32, 64], [0, 2, 4, 6, 8, 10, 12, 15, 18, 22, 38]]
DEPTH = ((np.arange(LAYERS) + 0.5) / LAYERS - 0.5) * THICK / PIXEL
KINDS = {"plain": {}, "fine": dict(thick=(3, 12), many=2.5), "steep": dict(steep=80), "large": dict(thick=(30, 90), many=0.5)}


def smooth(rng, shape, s):
    noise = gaussian_filter(rng.standard_normal(shape, np.float32), s, mode="wrap")
    return noise / noise.std()


def tissue(n, rng, thick=(5, 40), steep=60, many=1.0):
    """Fibre axis [3, layers, n, n], birefringence (1: a quarter wave through the whole section) and absorption. Gray
    matter turns slowly from place to place; bundles are cylinders with a texture that is constant along the fibres."""
    y, x = np.mgrid[:n, :n].astype(np.float32)
    d, a = 0.9 * smooth(rng, (n, n), 25), 0.4 * smooth(rng, (n, n), 25)
    v, b = np.empty((3, LAYERS, n, n), np.float32), np.empty((LAYERS, n, n), np.float32)
    v[:], b[:] = axis(d, a).transpose(2, 0, 1)[:, None], 0.08 * np.exp(0.3 * smooth(rng, (n, n), 6))
    mu = np.full_like(b, 0.25)
    for _ in range(int(many * 1.1e-4 * n * n)):
        phi, alpha, r = rng.uniform(0, np.pi), np.radians(rng.uniform(-steep, steep)), rng.uniform(*thick) / PIXEL
        along, e1 = axis(np.array(phi), np.array(alpha)), np.array([-np.sin(phi), np.cos(phi), 0])
        e2, centre = np.cross(along, e1), np.append(rng.uniform(0, n, 2), rng.uniform(DEPTH[0], DEPTH[-1]))
        strong, grain = rng.uniform(0.3, 0.7), smooth(rng, (128, 128), 1.5)
        for k in range(LAYERS):
            p = [x - centre[0], y - centre[1], DEPTH[k] - centre[2]]
            s1, s2 = (sum(q * e for q, e in zip(p, w)) for w in (e1, e2))
            i = np.nonzero(s1 * s1 + s2 * s2 < r * r)
            t1, t2 = s1[i], s2[i]
            bend = np.radians(4) * map_coordinates(grain, [(t1 / 3 + 50) % 128, (t2 / 3) % 128], order=1, mode="wrap")
            w = along[:, None] + bend * e1[:, None]
            v[:, k][(slice(None), *i)] = w / np.linalg.norm(w, axis=0)
            b[k][i] = strong * np.clip(1 + 0.25 * map_coordinates(grain, [t1 % 128, t2 % 128], order=1, mode="wrap"), 0.2, 2)
            mu[k][i] = 1.0
    return v, b, mu


def measured(n, *names):
    """Tissue whose middle layer is a measured section."""
    from neighbours import chosen
    v0, strength, signal = chosen(*names, n)
    if COMMON:  # The slopes keep their pattern, but as many are flat or steep as in real sections.
        old = np.arcsin(np.clip(np.abs(v0[..., 2]), 0, 1))
        new = old.copy()
        for low, high, slopes in zip(CLASSES, CLASSES[1:], np.radians(SLOPES)):
            at = np.nonzero((signal >= low) & (signal < high))
            rank = np.argsort(np.argsort(old[at], kind="stable"), kind="stable")
            new[at] = np.interp((rank + 0.5) / max(len(rank), 1), np.linspace(0, 1, 11), slopes)
        new = np.minimum(new, np.radians(80))
        strength = np.minimum(strength * np.cos(old) ** 2 / np.cos(new) ** 2, 1)
        v0 = np.concatenate([v0[..., :2] * (np.cos(new) / np.cos(old))[..., None], np.copysign(np.sin(new), v0[..., 2])[..., None]], -1)
    v0 = v0 * np.where(v0[..., 2:] < 0, -1, 1)
    y, x = np.mgrid[:n, :n].astype(np.float32)
    # Fibres that lie flatter than about 25 degrees go less far to the side than they should.
    way = v0[..., :2] * (v0[..., 2] / (v0[..., 2] ** 2 + 0.1))[..., None]
    v, b = np.empty((3, LAYERS, n, n), np.float32), np.empty((LAYERS, n, n), np.float32)
    for k in range(LAYERS):
        at = [np.rint(np.clip(q - DEPTH[k] * way[..., i], 0, n - 1)).astype(int) for q, i in ((y, 1), (x, 0))]
        v[:, k], b[k] = v0[tuple(at)].transpose(2, 0, 1), strength[tuple(at)]
    return v, b, np.minimum(0.25 + 1.5 * b, 1)


def look(v, b, mu, tilt, psi):
    """Transmittance and sin(retardation) exp(2i direction) of one view."""
    c, s, k = np.cos(psi), np.sin(psi), np.cos(tilt)
    S, way = np.zeros((3, *b.shape[1:]), np.float32), 0
    S[2] = 1
    for j in range(LAYERS):
        px = (k * c * c + s * s) * v[0, j] + (k - 1) * s * c * v[1, j] + c * np.sin(tilt) * v[2, j]
        py = (k - 1) * s * c * v[0, j] + (k * s * s + c * c) * v[1, j] + s * np.sin(tilt) * v[2, j]
        # Squares are moved, not the axis itself: v and -v are the same fibre.
        far, size = -DEPTH[j] * np.tan(tilt), np.pi / 2 * b[j] / LAYERS / k
        d1, d2, M = (shift(f, (-far * s, -far * c), order=1, mode="nearest") if tilt else f for f in (size * (px * px - py * py), size * 2 * px * py, mu[j]))
        d = np.hypot(d1, d2)
        n1, n2 = d1 / np.maximum(d, 1e-12), d2 / np.maximum(d, 1e-12)
        cross, dot = np.stack([n2 * S[2], -n1 * S[2], n1 * S[1] - n2 * S[0]]), (n1 * S[0] + n2 * S[1]) * (1 - np.cos(d))
        S = S * np.cos(d) + cross * np.sin(d)
        S[0] += n1 * dot
        S[1] += n2 * dot
        way = way + M / LAYERS / k
    T = np.exp(-way)
    blurred = [gaussian_filter(f, 0.6) for f in (T, -S[1] * T, S[0] * T)]
    return blurred[0], (blurred[1] + 1j * blurred[2]) / blurred[0]


def camera(T, U, rng):
    """Images [filter angle, rows, columns]."""
    rho = np.pi * np.arange(ANGLES)[:, None, None] / ANGLES
    mean = LIGHT / 2 * T * (1 + np.sin(2 * rho) * U.real - np.cos(2 * rho) * U.imag)
    if not COMMON:
        return rng.negative_binomial(np.maximum(mean, 1e-9) / (GAIN - 1), 1 / GAIN).astype(np.float32)
    noise = rng.standard_normal(mean.shape)
    for way in (1, 2):
        noise = correlate1d(noise, np.array([COMMON, 1, COMMON]) / np.sqrt(1 + 2 * COMMON ** 2), way)
    return (mean + np.sqrt(GAIN * mean) * noise).astype(np.float32)


def main_fibre(v, b):
    """The fibre to find, which is the main axis of all layers, and how much they agree: 1 if all have the same."""
    spread, axes = np.linalg.eigh(np.einsum("aknm,bknm,knm->nmab", v, v, b, optimize=True) / b.sum(0)[..., None, None])
    return axes[..., 2], spread[..., 2]


def moved(images, back, order):
    """Images moved with SciPy. back: from (row, column) of the result to the place it comes from."""
    return np.stack([affine_transform(i, back[:2, :2], back[:2, 2], order=order, mode="nearest") for i in images])


def photographed(v, b, mu, rng):
    """The five views without noise, the camera's images of them, and how far each one was moved: about a pixel."""
    n = b.shape[-1]
    with ThreadPoolExecutor(2) as pool:
        views = list(pool.map(lambda t: look(v, b, mu, *t), pli.five_tilts(TILT)))
    back, images = [np.eye(3)], [camera(*views[0], rng)]
    for T, U in views[1:]:
        m = np.eye(3)
        m[:2, :2] += 2e-4 * rng.standard_normal((2, 2))
        m[:2, 2] = rng.standard_normal(2) - (m[:2, :2] - np.eye(2)) @ [n / 2, n / 2]
        T1, re, im = moved(np.float32([T, (T * U).real, (T * U).imag]), m, 5)
        images.append(camera(T1, (re + 1j * im) / T1, rng))
        back.append(np.linalg.inv(m))
    return views, np.stack(images), back


def simulated(n, seed=1, kind="plain"):
    """Five images of a piece of tissue, its true fibres, and where the layers agree on one, for examples."""
    rng = np.random.default_rng(seed)
    v, b, mu = tissue(n, rng, **KINDS[kind])
    truth, pure = main_fibre(v, b)
    inner = np.zeros((n, n), bool)
    inner[16:-16, 16:-16] = pure[16:-16, 16:-16] > 0.9
    return photographed(v, b, mu, rng)[1], truth, inner


def key_points(flat, view):
    """The published alignment: OpenCV's ORB on images with equalized histograms, matched, then RANSAC. The images are
    smoothed, matches further apart than 30 pixels dropped and RANSAC runs long: with OpenCV's defaults it fails on some."""
    import cv2
    cv2.setRNGSeed(1)
    cv2.setNumThreads(2)
    orb = cv2.ORB_create(nfeatures=20000)
    level = [cv2.GaussianBlur(cv2.equalizeHist(np.uint8(np.clip(255 * (t - t.min()) / (t.max() - t.min()), 0, 255))), (0, 0), 2) for t in (flat, view)]
    (k0, d0), (k1, d1) = (orb.detectAndCompute(t, None) for t in level)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    a, b = (np.float32(q) for q in zip(*((k0[p.queryIdx].pt, k1[p.trainIdx].pt) for p in pairs)))
    near = np.linalg.norm(a - b, axis=1) < 30
    a, _ = cv2.estimateAffine2D(a[near], b[near], method=cv2.RANSAC, maxIters=50000, confidence=0.9999)
    return np.array([[a[1, 1], a[1, 0], a[1, 2]], [a[0, 1], a[0, 0], a[0, 2]], [0, 0, 1]])


def doubts(views, seed, truth, use):
    """Errors as measured and after `upright`, both with shared slopes, when the assumptions do not hold."""
    def show(name, images, tilt=TILT):
        tilts, row = pli.five_tilts(tilt), []
        for seen in (images, pli.upright(images, tilts, GAIN)):
            f = pli.fit_shared(seen, tilts, GAIN)
            row.append(np.nanmean(angle(axis(f["direction"], f["inclination"]), truth)[use]))
        print(f"{name:50s}{row[0]:8.2f}{row[1]:8.2f}", flush=True)

    def out(images, ways):
        return np.stack([images[0]] + [moved(i, np.array([[1, 0, y], [0, 1, x]]), 3) for i, (y, x) in zip(images[1:], ways)])

    rng = np.random.default_rng(seed)
    seen = np.stack([camera(T, U, rng) for T, U in views])
    print(f"\nshared slopes, strong and uneven tissue:{'':11s}as seen upright")
    show("as assumed", seen)
    for degrees in (3.4, 4.4):
        show(f"analysed with {degrees} degrees", seen, np.radians(degrees))
    for far in (0.1, 0.25):
        show(f"views {far} pixels too far out", out(seen, far * np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])))
        show(f"views {far} pixels off at random", out(seen, far * rng.standard_normal((4, 2))))
    show("light differs by 5%", seen * np.float32([1, 1.05, 0.97, 1.02, 0.95])[:, None, None, None])
    ramp = np.linspace(0.9, 1.1, seen.shape[-1], dtype=np.float32)
    show("light differs by 20% across two views", np.stack([seen[0], seen[1] * ramp, seen[2] * ramp[:, None], *seen[3:]]))
    show("a quarter of the light", np.stack([camera(T / 4, U, rng) for T, U in views]))
    show("one view with 4% of the light", np.stack([camera(T / (25 if q == 1 else 1), U, rng) for q, (T, U) in enumerate(views)]))
    soft = [[gaussian_filter(f, 1.0) for f in (T, (T * U).real, (T * U).imag)] for T, U in views]
    show("blurred by another pixel", np.stack([camera(T, (x + 1j * y) / T, rng) for T, x, y in soft]))


def sheets(seed, n=256):
    """Thin upright sheets of fibres that run along the sheet, 20 degrees down instead of up. Views are perfectly aligned."""
    print("sheets in even tissue: mean error in degrees, share of the sheet with the wrong slope")
    tilts, edge = pli.five_tilts(TILT), np.s_[8:-8, 8:-8]
    for retardation in (0.08, 0.15, 0.24, 0.5):
        for wide in (2, 3, 5, 7):
            rng, inside = np.random.default_rng(seed), np.broadcast_to(np.arange(n) % 32 < wide, (n, n))
            truth = axis(np.full((n, n), np.pi / 2), np.radians(np.where(inside, -20.0, 20.0)))
            v = np.repeat(np.float32(truth.transpose(2, 0, 1))[:, None], LAYERS, 1)
            b = np.full(v.shape[1:], np.arcsin(retardation) * 2 / np.pi / np.cos(np.radians(20)) ** 2, np.float32)
            seen = np.stack([camera(*look(v, b, np.full_like(b, 0.7), *t), rng) for t in tilts])
            still, kept, row = pli.upright(seen, tilts, GAIN), pli.upright(seen, tilts, GAIN, radius=0), []
            for name, images, how, radius in (("alone", seen, pli.fit, 0), ("averaged 3x3", uniform_filter(seen, (0, 0, 3, 3)), pli.fit, 0),
                                              ("upright, neighbours 3", still, pli.fit, 3), ("neighbours 5", still, pli.fit, 5), ("shared 3", still, pli.fit_shared, 3),
                                              ("shared 5", still, pli.fit_shared, 5), ("shared 7", still, pli.fit_shared, 7), ("upright with 0, shared 7", kept, pli.fit_shared, 7)):
                f = how(images, tilts, GAIN, radius=radius)
                found = axis(f["direction"], f["inclination"])
                wrong = np.sign(found[..., 1] * found[..., 2]) != np.sign(truth[..., 1] * truth[..., 2])
                row.append(f"{name} {angle(found, truth)[edge][inside[edge]].mean():4.1f} {wrong[edge][inside[edge]].mean():4.0%}")
            print(f"retardation {retardation:.2f}, {wide} pixels:  " + "   ".join(row), flush=True)


def main(seed=1, *kind, n=640):
    if kind == ("sheets",):
        return sheets(int(seed))
    kind, doubtful, real = [k for k in kind if k not in ("doubts", "real")], "doubts" in kind, "real" in kind
    globals().update(REAL if real else {})
    rng, tilts = np.random.default_rng(int(seed)), pli.five_tilts(TILT)
    v, b, mu = measured(n, *kind) if len(kind) == 3 else tissue(n, rng, **KINDS[kind[0] if kind else "plain"])
    kind = Path(kind[0] if kind else "plain").stem
    (truth, pure), strength = main_fibre(v, b), b.mean(0)
    moment = (DEPTH[:, None, None] * b * (v[0] + 1j * v[1]) ** 2).mean(0)
    rough = np.hypot(*map(np.abs, np.gradient(moment))) / np.maximum((b * (v[0] ** 2 + v[1] ** 2)).mean(0), 0.02)
    views, images, back = photographed(v, b, mu, rng)

    inner = np.zeros((n, n), bool)
    inner[16:-16, 16:-16] = pure[16:-16, 16:-16] > 0.9
    groups = {"all": strength > 0, "strong, uneven": (strength > 0.2) & (rough > 0.3), "weak, even": (strength < 0.1) & (rough < 0.15), "weak, uneven": (strength < 0.1) & (rough > 0.3)}
    groups = {k: g & inner for k, g in groups.items()}
    print(f"seed {seed}, {kind}{', real noise' if real else ''}: mean angle to the true fibre in degrees, by tissue\n{'':50s}" + "".join(f"{k + ' %.0f%%' % (100 * g.sum() / n / n):>20s}" for k, g in groups.items()) + "   off by > 20   in 2 bars")

    def line(name, views, radius=0, how=pli.fit):
        f = how(views, tilts, GAIN, radius=radius)
        off, out = angle(axis(f["direction"], f["inclination"]), truth), f"{name:50s}"
        for g in groups.values():
            out += f"{np.nanmean(off[g]):20.2f}"
        slope = np.degrees(np.arcsin(np.clip(np.sum(truth * axis(f["direction"], 0 * f["inclination"]), -1), -1, 1)))
        side = np.where(np.cos(f["direction"]) * truth[..., 0] + np.sin(f["direction"]) * truth[..., 1] < 0, -1, 1)
        true = np.arcsin(np.clip(side * truth[..., 2], -1, 1))
        hit = np.abs(f["inclination"] - true) < 1.96 * f["inclination_error"]
        print(out + f"{100 * np.mean(off[groups['all']] > 20):12.1f} %{100 * np.mean(hit[groups['all']]):10.0f} %", flush=True)
        return slope

    y, x = np.mgrid[:n:16, :n:16]
    p = np.stack([y, x, np.ones_like(x)]).reshape(3, -1)
    out = np.zeros((4, 2, p.shape[1], 3))
    out[0, 1], out[1, 0], out[2, 1], out[3, 0] = p.T, p.T, -p.T, -p.T
    out = out.reshape(-1, 3)

    def apart(name, maps):
        """How far the views are still apart. A common way outwards that changes slowly does no harm to `upright`."""
        left = np.stack([(m @ p - t @ p)[:2] for m, t in zip(maps, back[1:])])
        rest = left - (out @ np.linalg.lstsq(out, left.ravel(), rcond=None)[0]).reshape(left.shape)
        print(f"{name}: %.3f pixels left, %.3f without the common way outwards" % tuple(np.sqrt((q ** 2).sum(1).mean()) for q in (left, rest)))

    # The same interpolation as in `align`: splines keep more of the noise.
    ideal = np.stack([images[0]] + [pli.transform(i, np.linalg.inv(m), "cubic") for i, m in zip(images[1:], back[1:])])
    try:
        orb = [key_points(images[0].mean(0), i.mean(0)) for i in images[1:]]
        apart("ORB", orb)
        line("published (rebuilt): ORB, nearest, each alone", np.stack([images[0]] + [moved(i, m, 0) for i, m in zip(images[1:], orb)]))
    except ImportError:
        print("no OpenCV: the published alignment is left out")
    line("perfectly aligned, each pixel alone", ideal)
    for size in (3, 9):
        line(f"perfectly aligned, averaged over {size} x {size} pixels", uniform_filter(np.nan_to_num(ideal), (1, 1, size, size)))
    line("perfectly aligned, neighbours, radius 5", ideal, 5)
    found, matrices, error = pli.align(images)
    apart("align (expects an error of %.3f)" % error, [np.linalg.inv(m) for m in matrices[1:]])
    line("align, each pixel alone", found)
    line("align, neighbours, radius 5", found, 5)
    still = pli.upright(found, tilts, GAIN)
    line("align, upright, each pixel alone", still)
    line("align, upright, averaged over 9 x 9 pixels", uniform_filter(np.nan_to_num(still), (1, 1, 9, 9)))
    for radius in (3, 5):
        line(f"align, upright, neighbours, radius {radius}", still, radius)
    for radius in (3, 5, 7):
        line(f"align, upright, shared slopes, radius {radius}", still, radius, pli.fit_shared)
    if doubtful:
        doubts(views, int(seed), truth, groups["strong, uneven"])


if __name__ == "__main__":
    main(*sys.argv[1:])
