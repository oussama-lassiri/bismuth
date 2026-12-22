"""Tests python/bismuth_pli.py with simulated measurements. Needs numpy and the library:

    cargo build --release --manifest-path core/Cargo.toml --features pli-capi
    python3 tests/pli_python.py
"""
import os
import subprocess
import sys
import tempfile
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

# A disc of white matter in gray matter on glass. The program and the function give the same images, whatever the number of
# threads, and all ways of reading agree.
y, x = np.mgrid[:300, :260] / 280 - [[[0.53]], [[0.46]]]
away = np.hypot(y, x)
tail = 0.01 * rng.exponential(size=away.shape)
light = np.select([away > 0.45, away > 0.25], [0.995, 0.8 + 0.1 * np.sin(9 * x)], 0.35) + rng.uniform(-0.01, 0.01, away.shape)
delay = np.select([away > 0.45, away > 0.25], [0.002 + 0.2 * tail, 0.012 + tail], 0.15 + 2.4 * (0.25 - away) + tail)
light, delay = light.astype(np.float32), delay.astype(np.float32)
found = pli.section(light, delay)
assert np.mean(found["mask"] == np.select([away > 0.45, away > 0.25], [0, 100], 200)) > 0.97 and 0.34 < found["levels"]["dark"] < 0.36
kept = pli.section(light, delay, background=0.97, reference=0.4, transmittance_threshold=0.5, retardation_threshold=0.1)["levels"]
assert [kept[k] for k in ("background", "reference", "transmittance", "retardation")] == [0.97, 0.4, 0.5, 0.1]
assert np.array_equal(pli.median(light, mask=found["mask"]), found["transmittance"]) and not np.array_equal(pli.median(light), found["transmittance"])


def nifti(path, image, order):
    head = bytearray(352)
    np.array([348], order + "i4").tofile(path)
    for kind, at, values in (("i4", 0, [348]), ("i2", 40, [2, *image.shape[::-1], 1, 1, 1, 1, 1]), ("i2", 70, [16, 32]), ("f4", 108, [352, 1, 0])):
        data = np.array(values, order + kind).tobytes()
        head[at:at + len(data)] = data
    path.write_bytes(bytes(head) + image.astype(order + "f4").tobytes())


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for order in "<>":
        nifti(folder / "image.nii", light, order)
        assert np.array_equal(pli.read(folder / "image.nii")[0], light)
    try:
        import h5py
    except ImportError:
        print("pli_python: h5py is missing, the program was not tested")
    else:
        for name, image in (("S_NTransmittance", light), ("S_Retardation", delay)):
            with h5py.File(folder / f"{name}.h5", "w") as file:
                file["Image"] = image
                file["Image"].attrs["animal"] = "none"
        for threads in ("1", "7"):
            (folder / threads).mkdir()
            subprocess.run([sys.executable, pli.__file__, "--itra", folder / "S_NTransmittance.h5", "--iret", folder / "S_Retardation.h5", "-o", folder / threads,
                            "--detailed", *(["--tthres", "-1"] if threads == "7" else [])], check=True, env={**os.environ, "BISMUTH_NUM_THREADS": threads}, stdout=subprocess.DEVNULL)
            for name, key, image in (("S_Mask", "Image", found["mask"]), ("S_Mask", "Probability", found["probability"]), ("S_Inclination", "Image", found["inclination"]),
                                     ("S_Mask", "NoNerveFibers", found["fibreless"] * 255), ("S_Saturation", "Image", found["saturation"]), ("S_median5NTransmittance", "Image", pli.median(light))):
                image_read, attributes = pli.read(folder / threads / f"{name}.h5", key)
                assert np.array_equal(image_read, image), (name, key, threads)
                assert key != "Image" or attributes["animal"] == "none"
        assert pli.read(folder / "7" / "S_Mask.h5")[1]["i_rmax"] == found["levels"]["reference"]
        with h5py.File(folder / "7" / "S_Mask.h5") as file:
            assert np.array_equal(file["pyramid/00"], found["mask"])

# The image tools: a rotation there and back, vectors against colours, and an even histogram.
direction, inclination = rng.uniform(0, np.pi, (50, 60)), np.arcsin(rng.uniform(-1, 1, (50, 60)))
vectors = pli.unit_vectors(direction, inclination, direction > 1)
ready = np.ones((3,) + direction.shape, np.float32)
assert all(np.array_equal(a, b) and np.shares_memory(a, ready) for a, b in zip(pli.unit_vectors(direction, inclination, direction > 1, ready), vectors))
try:
    pli.unit_vectors(direction, inclination, out=ready.astype(float))
    raise SystemExit("memory of the wrong type was taken")
except ValueError:
    pass
assert np.allclose(np.linalg.norm(vectors, axis=0), direction > 1, atol=1e-6)
assert np.abs(pli.colours(direction, inclination, direction > 1, "rgb") - np.abs(np.moveaxis(vectors, 0, -1)) * 255).max() <= 1.001
assert pli.colour_sphere(64).shape == (64, 64, 3) and pli.colour_sphere(64, "rgb")[32, 32].tolist() == [0, 0, 255]
counts, azimuth, angle = pli.histogram(direction, inclination, around=6, steep=4)
assert counts.sum() == 3000 and len(azimuth) == 7 and len(angle) == 5
density = pli.histogram(rng.uniform(0, np.pi, 400_000), np.arcsin(rng.uniform(-1, 1, 400_000)), around=8, steep=5, density=True)[0]
assert np.abs(density * 2 * np.pi - 1).max() < 0.05
transmittance, turned, retardation = pli.modalities(np.stack([500 * (1 + 0.5 * np.sin(2 * (np.pi * i / 9 - direction))) for i in range(9)]))
assert np.allclose(transmittance, 1000) and np.allclose(turned, direction, atol=1e-5) and np.allclose(retardation, 0.5, atol=1e-6)
matrix = pli.affine_matrix([(0, 0), (0, 9), (9, 0)], [(3, 1), (3.5, 9.8), (11.9, 0.4)])
smooth = np.sin(np.mgrid[:80, :90][0] / 15) * np.cos(np.mgrid[:80, :90][1] / 12)
back = pli.transform(pli.transform(smooth, matrix, "cubic"), np.linalg.inv(matrix), "cubic")[20:-20, 20:-20]
assert np.abs(back - smooth[20:-20, 20:-20]).max() < 1e-3
for wrong in (lambda: pli.section(light, delay[:-1]), lambda: pli.colours(direction, inclination, kind="cmyk"), lambda: pli.median(light, 0), lambda: pli.read("image.png")):
    try:
        wrong()
    except ValueError:
        continue
    raise AssertionError("wrong input was accepted")
print("pli_python: all passed")
