"""Tests python/bismuth_pli.py with simulated measurements. Needs numpy and the library:

    cargo build --release --manifest-path core/Cargo.toml --features pli-capi
    python3 tests/pli_python.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import bismuth_pli as pli  # noqa: E402

GAIN, TILT, ANGLES = 3.0, np.radians(5.0), 9


def measure(direction, inclination, thickness, rng):
    """Images [tilt, angle, ...pixels] with noise."""
    direction, inclination, thickness = np.broadcast_arrays(direction, inclination, thickness)
    v = np.stack([np.cos(inclination) * np.cos(direction), np.cos(inclination) * np.sin(direction), np.sin(inclination)])
    out = []
    for angle, towards in pli.five_tilts(TILT):
        c, s, k = np.cos(towards), np.sin(towards), np.cos(angle)
        x = (k * c * c + s * s) * v[0] + (k - 1) * s * c * v[1] + c * np.sin(angle) * v[2]
        y = (k - 1) * s * c * v[0] + (k * s * s + c * c) * v[1] + s * np.sin(angle) * v[2]
        delay = np.sin(np.pi / 2 * thickness / k * (x * x + y * y))
        light = [1250 * (1 + delay * np.sin(2 * (np.pi * i / ANGLES - np.arctan2(y, x)))) for i in range(ANGLES)]
        out.append([m + np.sqrt(GAIN * m) * rng.standard_normal(m.shape) for m in light])
    return np.array(out, np.float32)


def same(a, b):
    return all(np.array_equal(a[n], b[n], equal_nan=True) for n in pli.FIBRE.names)


rng = np.random.default_rng(1)
tilts = pli.five_tilts(TILT)

# Sections of a stack must not share neighbours. All show the same fibre, so a wrong neighbour would be accepted.
images = measure(np.full((2, 3, 12, 15), 0.7), 0.3, 0.6, rng)
for radius in (0, 1, 3):
    stack = pli.fit(images, tilts, GAIN, radius=radius)
    for at in np.ndindex(2, 3):
        assert same(stack[at], pli.fit(images[(slice(None), slice(None), *at)], tilts, GAIN, radius=radius)), (radius, at)
assert stack["pixels"][0, 1, 0].max() <= 22, "a pixel in the first row has at most 22 pixels of its own section in reach"
assert stack["pixels"][0, 1, 6].max() > 30

# Rows and columns are not mixed up, and a single row works too.
direction = np.where(np.arange(15) < 7, 0.5, 1.4) * np.ones((12, 1))
fibre = pli.fit(measure(direction, 0.3, 0.6, rng), tilts, GAIN, radius=2)
assert np.abs(fibre["direction"] - direction).max() < 0.1
assert pli.fit(images[:, :, 0, 0, 0], tilts, GAIN, radius=2).shape == (15,)

for wrong in (lambda: pli.fit(images[:4], tilts, GAIN), lambda: pli.fit(images[:, 0], tilts[:1], GAIN), lambda: pli.fit(images, tilts, -1.0)):
    try:
        wrong()
    except ValueError:
        continue
    raise AssertionError("wrong input was accepted")
print("pli_python: all passed")
