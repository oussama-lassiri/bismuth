"""PLImig's thresholds and myelin map (https://github.com/3d-pli/PLImig, commit db4075d) written in NumPy, on real pixels.

The reference for `pli::threshold`. Follows src/maskgeneration.cpp and src/toolbox.cpp, Copyright (c) 2021
Forschungszentrum Juelich / Jan Andre Reuter, under the MIT License in src/pli/LICENSE-PLImig.txt.
"""
import numpy as np
from scipy.special import erfc


def histogram(v, low, high, bins):
    low, high = np.float32(low), np.float32(high)
    v = v[(v >= low) & (v <= high)]
    return np.bincount(np.minimum(((v - low) / np.float32((high - low) / bins)).astype(np.int64), bins - 1), minlength=bins).astype(np.float32)


def normalized(h):
    low, high = h.min(), h.max()
    return (h - low) * np.float32(1 / (high - low) if high > low else 0)


def curvature(h, low, high):
    step, out = np.float32(abs(high - low) / len(h)), np.zeros_like(h)
    first, second = (h[2:] - h[:-2]) / (2 * step), (h[2:] - 2 * h[1:-1] + h[:-2]) / (step * step)
    out[1:-1] = second / (1 + first * first) ** np.float32(1.5)
    return out


def peaks(h, start, stop, least=0.01):
    found, kept = [], []
    if stop < start:
        return found
    start, stop = max(start, 0), min(stop, len(h))
    for i in range(start + 1, stop - 1):
        if h[i] > h[i - 1]:
            j = i + 1
            while j < len(h) and h[i] == h[j]:
                j += 1
            if j < len(h) and h[i] > h[j]:
                found.append((i + j - 1) // 2)
    for p in found:
        top, left, right = h[start:stop].max(), h[p], h[p]
        i = p - 1
        while i > 0 and h[i] <= h[p]:
            left, i = min(left, h[i]), i - 1
        i = p + 1
        while i < len(h) and h[i] <= h[p]:
            right, i = min(right, h[i]), i + 1
        if h[p] == top or (h[p] - max(left, right)) / top >= least:
            kept.append(p)
    return kept


def retardation_threshold(r):
    low, high = max(float(r.min()), 0.0), float(r.max())
    h = normalized(histogram(r, low + 1e-15, high, 256))
    first = (peaks(h, 0, 128) or [0])[-1]
    start_value, tail = first * (high - low) / 256 + low, h[first:]
    width = np.argmax(tail <= tail[0] * 0.5) if (tail <= tail[0] * 0.5).any() else len(tail)
    if tail[0] == 0:
        # Without a peak the lowest bin comes first. In PLImig a rounding error then makes the width 0 or the whole histogram.
        width = len(tail)
    start, stop = 0, int(np.ceil(64 * 20.0 * width / 256))
    for bins in (64, 128, 256):
        h = normalized(histogram(r, start_value, high, bins))
        bent = normalized(curvature(h, start_value, high))
        start = (peaks(h, start, stop) or [start])[-1]
        best = (peaks(bent, start, stop) or [start + int(np.argmax(bent[start:stop]))])[0]
        start, stop = max(0, (best - 2) * 2 - 1), min((best + 2) * 2 + 1, 2 * bins)
    return start_value + best * (high - start_value) / 256


def transmittance_threshold(t, reference, background):
    low, high = max(float(t.min()), 0.0), float(t.max())
    h = histogram(t, low, high, 256)
    start, stop = sorted((int(reference / (high - low) * 256), int(background / (high - low) * 256)))
    found = peaks(h, start, stop)
    if not found:
        return reference
    stop = start + int(np.argmin(h[start:found[0]]))
    return low + (peaks(curvature(h, low, high), start, stop) or [start])[0] * (high - low) / 256


def probability(t, r, reference, background, draws, seed):
    """The map and the two thresholds, from `draws` random draws of a quarter of all pixels."""
    rng, value = np.random.default_rng(seed + 100), (retardation_threshold(r), transmittance_threshold(t, reference, background))
    drawn = []
    for _ in range(draws):
        pick = rng.integers(0, r.size, r.size // 4)
        drawn.append((retardation_threshold(r[pick]), transmittance_threshold(t[pick], reference, background)))
    side = []
    for image, v, d in zip((r, t), value, np.array(drawn).reshape(-1, 2).T):
        above, below = d[d >= v], d[(d < v) & (d > 0)]
        side.append((image - v) / np.where(image < v, below.mean() if below.size else v, above.mean() if above.size else v))
    return 0.5 * erfc(np.sqrt(2) * (side[1] - side[0])), value


def section(n, seed):
    """Simulated transmittance and retardation: weakly and strongly myelinated tissue and background, masked in every other image."""
    rng = np.random.default_rng(seed)
    kind, s = rng.choice(3, n, p=[0.25, 0.45, 0.3]), rng.random(3)
    r = np.where(kind == 1, rng.gamma(2.5, 0.012 + 0.01 * s[0], n), (0.6 + 0.3 * s[1]) * rng.beta(1.2, 2.5, n))
    r = np.abs(np.sin(np.pi / 2 * r) + rng.normal(0, 0.012, n))
    r = np.where(kind == 0, 0.0 if seed % 2 == 0 else np.abs(rng.normal(0, 0.006, n)), r)
    t = np.where(kind == 1, rng.normal(0.62, 0.05 + 0.02 * s[2], n), rng.normal(0.30, 0.06, n))
    t = np.where(kind == 0, rng.normal(0.93, 0.006, n), np.clip(t, 0.05, 0.9))
    return t.astype(np.float32), r.astype(np.float32), 0.27, 0.90
