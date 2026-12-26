"""Tests pli/python/bismuth_pli.py with simulated measurements. Needs numpy and the library, and h5py and hdf5plugin for the files:

    cargo build --release --manifest-path pli/Cargo.toml
    python3 pli/tests/python.py
"""
import json
import os
import subprocess
import sys
import tempfile
import warnings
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

# Views that lie apart come together, rows from bottom to top included. Moving them back must not change the result.
shape = (150, 140)
texture = [np.kron(rng.standard_normal((shape[0] // 5 + 2, shape[1] // 5 + 2)), np.ones((5, 5)))[:shape[0] + 4, :shape[1] + 4] for _ in range(2)]
views = measure(0.7 + 0.1 * texture[0], 0.3, 0.4, rng) * np.exp(-0.2 * texture[1]).astype(np.float32)
views = np.stack([views[q, :, 2 + r:2 + r + shape[0], 2 + c:2 + c + shape[1]] for q, (r, c) in enumerate(((0, 0), (1, 0), (-2, 1), (0, 2), (1, -1)))])
for down in (False, True):
    found, matrices, error = pli.align(views, down=down)
    assert error < 0.1
    assert np.abs(matrices[1:, :2, 2] - [[1, 0], [-2, 1], [0, 2], [1, -1]]).max() < 0.3 and np.array_equal(found[0], views[0])
    again, same_matrices, _ = pli.align(views, start=matrices, down=down)
    assert np.abs(same_matrices - matrices).max() < 0.05
still = pli.upright(found, tilts, GAIN)
assert still.shape == found.shape and np.array_equal(still[0], found[0]) and np.isfinite(still[:, :, 5:-5, 5:-5]).all()
fibre = pli.fit_shared(still, tilts, GAIN)
assert fibre.shape == shape and np.array_equal(np.isnan(fibre["direction"]), np.isnan(pli.fit(still, tilts, GAIN)["direction"]))
assert np.nanmedian(fibre["inclination_error"]) < 0.5 * np.nanmedian(pli.fit(still, tilts, GAIN)["inclination_error"])
results = "import sys, numpy as np, bismuth_pli as pli; v = np.load(sys.argv[1]); a, m, e = pli.align(v); u = pli.upright(a, pli.five_tilts(%r), %r); np.savez(sys.argv[2], a, m, e, u, pli.fit(u, pli.five_tilts(%r), %r, radius=2), pli.fit_shared(u, pli.five_tilts(%r), %r))" % (3 * (TILT, GAIN))
with tempfile.TemporaryDirectory() as folder:
    np.save(f"{folder}/views.npy", views)
    for threads in ("1", "7"):
        subprocess.run([sys.executable, "-c", results, f"{folder}/views.npy", f"{folder}/{threads}.npz"], check=True, env={**os.environ, "BISMUTH_NUM_THREADS": threads, "PYTHONPATH": str(Path(pli.__file__).parent)})
    one, seven = (np.load(f"{folder}/{threads}.npz") for threads in ("1", "7"))
    assert all(one[k].tobytes() == seven[k].tobytes() for k in one.files), "the number of threads changes the result"

with warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    pli.align(np.ones((5, 3, 130, 130), np.float32))
assert len(told) == 1, "views without structure must be reported"
# Pointers must be aligned even if the caller's array is not.
odd = np.frombuffer(b"\0" + images[:, :, 0, 0].tobytes(), np.float32, offset=1).reshape(images[:, :, 0, 0].shape)
assert same(pli.fit(odd, tilts, GAIN), pli.fit(images[:, :, 0, 0], tilts, GAIN)) and same(pli.fit_shared(odd, tilts, GAIN), pli.fit_shared(images[:, :, 0, 0], tilts, GAIN))

buffer = np.zeros((3, 4, 4), np.float32)
for wrong in (lambda: pli.align(views, start=np.tile(np.eye(3), (4, 1, 1))), lambda: pli.transform(buffer, np.eye(2)), lambda: pli.distributions(buffer, buffer, (1, 1)),
              lambda: pli.modalities(buffer, out=buffer), lambda: pli.unit_vectors(buffer[0], buffer[1], out=buffer), lambda: pli.transform(buffer, np.full((3, 3), np.nan)),
              lambda: pli.transform(buffer, [[1, 0, 0], [0, 1, 0], [0.01, 0, 1]]), lambda: pli.region(buffer[0], buffer[0], {**dict.fromkeys(pli.LEVELS, []), "radius": 5}, (0, 4), (0, 4))):
    try:
        wrong()
    except (ValueError, TypeError, np.linalg.LinAlgError):
        continue
    raise AssertionError("input that does not fit the library's memory was accepted")
for radius in (-1, 2.5):
    try:
        pli.fit(images[:, :, 0, 0], tilts, GAIN, radius=radius)
        raise AssertionError(f"a radius of {radius} was accepted")
    except pli.ctypes.ArgumentError:
        pass
hole = np.arange(16, dtype=np.float32).reshape(4, 4)
hole[1, 2] = np.nan
assert all(np.array_equal(pli.transform(hole, np.eye(3), mode), hole, equal_nan=True) for mode in ("nearest", "linear", "cubic")), "NaN spreads"
for wrong in (lambda: pli.fit(images[:4], tilts, GAIN), lambda: pli.fit(images[:, 0], tilts[:1], GAIN), lambda: pli.fit(images, tilts, -1.0),
              lambda: pli.upright(images[:, :, 0, 0], tilts[:4] + [(TILT, 0.0)], GAIN), lambda: pli.upright(images, tilts, GAIN), lambda: pli.align(images[:, :, 0, 0]),
              lambda: pli.fit_shared(images, tilts, GAIN), lambda: pli.fit_shared(images[:, :, 0, 0], tilts[:4], GAIN), lambda: pli.fit_shared(images[:, :, 0, 0], tilts, GAIN, radius=0)):
    try:
        wrong()
    except ValueError:
        continue
    raise AssertionError("wrong input was accepted")
try:
    pli.upright(images, tilts, GAIN, 0.0, 1, 20)  # `limit` in versions before 23 December 2026
except TypeError:
    pass
else:
    raise AssertionError("an old argument was taken for `down`")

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


# A part has the bits of the whole. Masks of any type work, and what lies outside of them does not count.
maps = [name for name in found if name != "levels"]
kinds = np.where(away > 0.45, 0, np.where(x < 0, 7, np.where(away > 0.25, 100, 200)))
masked = pli.section(light, delay, mask=kinds)
assert np.array_equal(masked["mask"][kinds >= 100], kinds[kinds >= 100]) and not masked["mask"][kinds == 0].any()
label = kinds == 0
junk = pli.section(np.where(label, 0.2, light), np.where(label, 0.9, delay), mask=kinds.astype(np.uint8))
assert junk["levels"] == masked["levels"] and all(np.array_equal(junk[name][~label], masked[name][~label]) for name in maps)
for whole, mask in ((found, None), (masked, kinds)):
    for rows, columns in (((0, 300), (0, 260)), ((0, 40), (200, 260)), ((120, 121), (77, 160)), ((290, 300), (0, 1))):
        part = pli.region(light, delay, whole["levels"], rows, columns, mask)
        assert all(np.array_equal(part[name], whole[name][slice(*rows), slice(*columns)]) for name in maps), (rows, columns)

# A section in strips has the bits of the whole, and errors in the caller's functions arrive.
for whole, mask in ((found, None), (masked, kinds)):
    for height in (1, 64, 299, 1000):
        parts = {name: np.full_like(image, 77) for name, image in {**whole, "median": light}.items() if name != "levels"}
        levels = pli.strips(light, delay, mask=mask, height=height, save=lambda first, end, results: [np.copyto(parts[name][first:end], image) for name, image in results.items()])
        assert levels == whole["levels"] and all(np.array_equal(parts[name], whole[name]) for name in maps) and np.array_equal(parts["median"], pli.median(light))
assert pli.strips(light.tolist(), delay, background=0.97, reference=0.4, transmittance_threshold=0.5, retardation_threshold=0.1) == kept


class Broken:
    shape = light.shape

    def __getitem__(self, part):
        raise KeyError("no such rows")


for wrong in (lambda: pli.strips(light, Broken()), lambda: pli.strips(light, delay, save=lambda *results: {}["no such name"])):
    try:
        wrong()
    except KeyError:
        continue
    raise AssertionError("an error was lost")


def nifti(path, image, order, slope=1, start=0):
    head = bytearray(352)
    np.array([348], order + "i4").tofile(path)
    for kind, at, values in (("i4", 0, [348]), ("i2", 40, [2, *image.shape[::-1], 1, 1, 1, 1, 1]), ("i2", 70, [16, 32]), ("f4", 108, [352, slope, start])):
        data = np.array(values, order + kind).tobytes()
        head[at:at + len(data)] = data
    path.write_bytes(bytes(head) + image.astype(order + "f4").tobytes())


with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for order in "<>":
        nifti(folder / "image.nii", light, order)
        assert np.array_equal(pli.read(folder / "image.nii")[0], light)
    for slope, start in ((0, 5), (np.nan, np.nan), (np.inf, 0)):  # no scaling
        nifti(folder / "image.nii", light, "<", slope, start)
        assert np.array_equal(pli.read(folder / "image.nii")[0], light), (slope, start)
    nifti(folder / "image.nii", light, "<", 2, 1)
    assert np.array_equal(pli.read(folder / "image.nii")[0], light * 2 + 1)
    # `part` means rows and columns, also when filter angles come before them or colours after them.
    stack = np.arange(9 * 10 * 12, dtype=np.float32).reshape(9, 10, 12)
    for image, want in ((stack, stack[:, 2:5, 3:4]), (stack[0], stack[0, 2:5, 3:4]), (stack[:, :, :3], stack[2:5, 3:4, :3])):
        np.save(folder / "stack.npy", image)
        assert np.array_equal(pli.read(folder / "stack.npy", part=np.s_[2:5, 3:4])[0], want), image.shape
    np.save(folder / "stack.npy", stack)
    assert np.array_equal(pli.read(folder / "stack.npy", part=np.s_[2:5])[0], stack[:, 2:5])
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
            subprocess.run([sys.executable, pli.__file__, "--itra", folder / "S_NTransmittance.h5", "--iret", folder / "S_Retardation.h5", "-o", folder / threads,
                            "--detailed", *(["--tthres", "-1"] if threads == "7" else [])], check=True, env={**os.environ, "BISMUTH_NUM_THREADS": threads}, stdout=subprocess.DEVNULL)
            for name, key, image in (("S_Mask", "Image", found["mask"]), ("S_Mask", "Probability", found["probability"]), ("S_Inclination", "Image", found["inclination"]),
                                     ("S_Mask", "NoNerveFibers", found["fibreless"] * 255), ("S_Saturation", "Image", found["saturation"]), ("S_median5NTransmittance", "Image", pli.median(light))):
                image_read, attributes = pli.read(folder / threads / f"{name}.h5", key)
                assert np.array_equal(image_read, image), (name, key, threads)
                assert key != "Image" or attributes["animal"] == "none"
        assert pli.read(folder / "7" / "S_Mask.h5")[1]["i_rmax"] == found["levels"]["reference"]

        # The layout that the group in Jülich writes now: a JSON file beside each image, values still to be divided, 2048 x 2048
        # chunks and Blosc. The results must be those of the older files, and must follow the same layout.
        blosc = pli._hdf5()[1]
        packed = blosc.Blosc(cname="lz4", clevel=5, shuffle=blosc.Blosc.BITSHUFFLE) if blosc else {}
        for kind, image, factor in (("transmittance", light, 4096), ("retardation", delay, 1)):
            with h5py.File(folder / f"0007_{kind}.h5", "w") as file:
                file.create_dataset("Image", data=image * np.float32(factor), chunks=image.shape, **packed)
                file["pyramid/00"], file["pyramid/01"] = h5py.SoftLink("/Image"), image[::2, ::2] * np.float32(factor)
            described = {"image_modality": (kind, "str"), "normalization_value": (factor, "float32"), "pixel_width": (1.25, "float"), "pixel_height": (1.5, "float"),
                         "samples_per_pixel": (1, "int"), "color_channels": (1, "int"), "maxintensity": (4096.0, "float"), "stitched": ("false", "bool"), "origin": ([1, 2], "int64")}
            (folder / f"0007_{kind}.json").write_text(json.dumps({key: {"value": value, "dtype": name} for key, (value, name) in described.items()}))
        image_read, attributes = pli.read(folder / "0007_transmittance.h5")
        assert np.array_equal(image_read, light) and attributes["stitched"] is False and attributes["origin"].tolist() == [1, 2]
        assert not {"normalization_value", "maxintensity"} & set(attributes), "they describe the stored values"
        image_read, attributes = pli.read(folder / "0007_transmittance.h5", "/pyramid/01")
        assert np.array_equal(image_read, light[::2, ::2]) and (attributes["pixel_width"], attributes["pixel_height"]) == (2.5, 3.0)
        pli.write(folder / "half.h5", image_read, {**attributes, "samples_per_pixel": 9})
        with h5py.File(folder / "half.h5") as file:
            assert [file["Image"].attrs[key] for key in ("image_height", "image_width", "samples_per_pixel", "pixel_width")] == [150, 130, 1, 2.5]
        subprocess.run([sys.executable, pli.__file__, "--itra", folder / "0007_transmittance.h5", "--iret", folder / "0007_retardation.h5", "-o", folder / "new", "--detailed"],
                       check=True, stdout=subprocess.DEVNULL)
        for name, kind, image in (("Mask", "mask", found["mask"]), ("Inclination", "inclination", found["inclination"]), ("median5NTransmittance", "transmittance", pli.median(light))):
            with h5py.File(folder / "new" / f"0007_{name}.h5") as file:
                levels = [file[f"pyramid/{number:02}"][()] for number in range(len(file["pyramid"]))]
                assert file["Image"].chunks == (300, 260) and np.array_equal(file["Image"], image) and file["pyramid/01"].chunks is None
                assert file["pyramid"].attrs["scales"].tolist() == [1, 0.5, 0.25] and [level.shape for level in levels] == [(300, 260), (150, 130), (75, 65)]
                assert file["Image"].id.get_create_plist().get_nfilters() == bool(blosc)
            if kind == "transmittance":
                assert np.allclose(levels[2], image.reshape(75, 4, 65, 4).mean(axis=(1, 3)), rtol=1e-5)
            else:
                assert np.array_equal(levels[2], image[::4, ::4])
            described = json.loads((folder / "new" / f"0007_{name}.json").read_text())
            described = {key: item["value"] for key, item in described.items() if item["dtype"] in ("int", "float", "str", "bool")}
            wanted = {"image_modality": kind, "image_height": 300, "image_width": 260, "samples_per_pixel": 1, "color_channels": 1, "pixel_width": 1.25, "pixel_height": 1.5,
                      "stitched": False, "origin": [1, 2], "minintensity": image.min(), "maxintensity": image.max()}
            assert {key: described[key] for key in wanted} == wanted and "normalization_value" not in described

        # A part of the files, with the levels that the program left in its results, and a mask from a file.
        files = folder / "0007_transmittance.h5", folder / "0007_retardation.h5"
        part = pli.region(*files, folder / "new" / "0007_Mask.h5", (100, 180), (30, 260))
        assert all(np.array_equal(part[name], found[name][100:180, 30:260]) for name in maps)
        assert np.array_equal(pli.read(files[0], "/pyramid/01", np.s_[5:9, 3:4])[0], light[10:18:2, 6:8:2])
        pli.write(folder / "tissue.h5", kinds.astype(np.uint8), {"image_modality": "mask"})
        subprocess.run([sys.executable, pli.__file__, "--itra", files[0], "--iret", files[1], "--mask", folder / "tissue.h5", "-o", folder / "masked"], check=True, stdout=subprocess.DEVNULL)
        assert np.array_equal(pli.read(folder / "masked" / "0007_Mask.h5")[0], masked["mask"])
        part = pli.region(*files, folder / "masked" / "0007_Inclination.h5", (0, 50), (0, 60), folder / "tissue.h5")
        assert np.array_equal(part["inclination"], masked["inclination"][:50, :60])

        # Little memory changes no file. Results of any size are written block by block; 5000 rows need three blocks.
        subprocess.run([sys.executable, pli.__file__, "--itra", files[0], "--iret", files[1], "-o", folder / "strips", "--detailed", "--memory", "0"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert sorted(path.name for path in (folder / "strips").iterdir()) == sorted(path.name for path in (folder / "new").iterdir())
        for path in (folder / "new").glob("*.json"):
            assert path.read_text() == (folder / "strips" / path.name).read_text()
            with h5py.File(path.with_suffix(".h5")) as one, h5py.File(folder / "strips" / path.with_suffix(".h5").name) as other:
                assert list(one) == list(other) and list(one["pyramid"]) == list(other["pyramid"]) and dict(one["Image"].attrs).keys() == dict(other["Image"].attrs).keys()
                assert all(np.array_equal(one[key][()], other[key][()], equal_nan=True) for key in (*(set(one) - {"pyramid"}), *(f"pyramid/{level}" for level in one["pyramid"])))
        assert pli.strips(*files) == found["levels"]
        long = rng.random((5001, 131), np.float32)
        for kind in ("transmittance", "retardation"):
            pli.write(folder / "long.h5", long, {"image_modality": kind})
            writer = pli._Writer(folder / "pieces.h5", kind, Image=(long.shape, long.dtype))
            for first, end in ((0, 1), (1, 2038), (2038, 2048), (2048, 4500), (4500, 5001)):
                writer.add(Image=long[first:end])
            writer.close({"image_modality": kind})
            smaller = long[::2, ::2]
            if kind == "transmittance":
                more = np.pad(long, ((0, 1), (0, 1)), "edge")
                smaller = (more[::2, ::2] + more[::2, 1::2] + more[1::2, ::2] + more[1::2, 1::2]) / 4
            for path in (folder / "long.h5", folder / "pieces.h5"):
                assert np.array_equal(pli.read(path)[0], long) and np.array_equal(pli.read(path, "/pyramid/01")[0], smaller), (path, kind)
        assert not list(folder.glob("**/*.part"))

        # Older files: only a transmittance is still to be divided, a mask has merely copied the value.
        for kind, factor in ((b"Transmittance", 2), (b"NTransmittance", 1), (b"Mask", 1)):
            with h5py.File(folder / "old.h5", "w") as file:
                file["Image"] = np.full((70, 71), 200, np.uint8)
                file["Image"].attrs.update({"image_modality": np.bytes_(kind), "normalization_value": np.array([2.0]), "spacing": [1.5, 1.25]})
            image_read, attributes = pli.read(folder / "old.h5")
            assert image_read[0, 0] == 200 / factor and (attributes["pixel_height"], attributes["pixel_width"]) == (1.5, 1.25)

        # Raw images hold the filter angles last. Colours, odd sizes and unusual attributes go through, also without hdf5plugin.
        raw = rng.random((40, 41, 9), np.float32)
        with h5py.File(folder / "raw.h5", "w") as file:
            file["Image"] = raw
        (folder / "raw.json").write_text(json.dumps({"samples_per_pixel": {"value": 9, "dtype": "int"}}))
        assert np.array_equal(pli.read(folder / "raw.h5")[0], np.moveaxis(raw, 2, 0))
        sys.modules["hdf5plugin"] = None
        colours = pli.colours(direction := rng.uniform(0, 3, (129, 131)), direction / 2)
        pli.write(folder / "colours.h5", colours, {"image_modality": "fom", "none": np.nan, "long": list(range(50_000)), "words": ["a", "ü"], "more": {"a": 1}})
        del sys.modules["hdf5plugin"]
        image_read, attributes = pli.read(folder / "colours.h5")
        assert np.array_equal(image_read, colours) and attributes["color_channels"] == 3 and np.isnan(attributes["none"])
        assert len(attributes["long"]) == 50_000 and attributes["words"].tolist() == ["a", "ü"] and attributes["more"] == '{"a": 1}'
        assert "NaN" not in (folder / "colours.json").read_text(), "JSON has no such word"
        pli.write(folder / "odd.h5", light[:129, :131], {"image_modality": "NTransmittance"})
        assert np.isclose(pli.read(folder / "odd.h5", "/pyramid/01")[0][64, 65], light[128, 130]), "the last pixel stands alone"
        for wrong in (lambda: pli.write(folder / "raw.h5", raw), lambda: pli.write(folder / "image.png", light)):
            try:
                wrong()
            except ValueError:
                continue
            raise AssertionError("wrong output was accepted")

# The image tools: a rotation there and back, vectors against colours, and an even histogram.
direction, inclination = rng.uniform(0, np.pi, (50, 60)), np.arcsin(rng.uniform(-1, 1, (50, 60)))
vectors = pli.unit_vectors(direction, inclination, direction > 1)
ready = np.ones((3,) + direction.shape, np.float32)
assert all(np.array_equal(a, b) and np.shares_memory(a, ready) for a, b in zip(pli.unit_vectors(direction, inclination, direction > 1, ready), vectors))
inside = ready.view(np.uint8).reshape(-1)[:direction.size].reshape(direction.shape)
for wrong in (lambda: pli.unit_vectors(direction, inclination, out=ready.astype(float)), lambda: pli.unit_vectors(direction, inclination, inside, ready)):
    try:
        wrong()
        raise SystemExit("memory of the wrong type, or that of the mask, was taken")
    except ValueError:
        pass
assert np.allclose(np.linalg.norm(vectors, axis=0), direction > 1, atol=1e-6)
assert np.abs(pli.colours(direction, inclination, direction > 1, "rgb") - np.abs(np.moveaxis(vectors, 0, -1)) * 255).max() <= 1.001
assert pli.colour_sphere(64).shape == (64, 64, 3) and pli.colour_sphere(64, "rgb")[32, 32].tolist() == [0, 0, 255]
one, room = np.ones(1, np.float32), np.zeros(3, np.float32)
for kind, status in ((-1, 1), (0, 0), (1, 0), (2, 0), (3, 1)):
    assert pli._lib.bismuth_pli_orientation(1, one.ctypes.data, one.ctypes.data, None, kind, room.ctypes.data) == status, kind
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
for wrong in (lambda: pli.section(light, delay[:-1]), lambda: pli.colours(direction, inclination, kind="cmyk"), lambda: pli.median(light, 0), lambda: pli.read("image.png"),
              lambda: pli.section(light, delay, mask=kinds[1:]), lambda: pli.region(light, delay, found["levels"], (5, 5), (0, 9)), lambda: pli.region(light, delay, found["levels"], (290, 301), (0, 9))):
    try:
        wrong()
    except ValueError:
        continue
    raise AssertionError("wrong input was accepted")

# A mask of classes means the same in every function, whatever its type is.
classes = (np.arange(600).reshape(20, 30) % 4).astype(np.uint8)
noise = rng.random((20, 30), np.float32)
for kind in (np.int32, np.int64, np.float32):
    assert np.array_equal(pli.median(noise, mask=classes.astype(kind)), pli.median(noise, mask=classes)), kind
deep = np.full((1, 2, 2), 0.3, np.float32)
for value in (0.5, 256, -1):
    assert np.array_equal(pli.distributions(deep, deep, (1, 2, 2), 2, mask=np.full(deep.shape, value)), pli.distributions(deep, deep, (1, 2, 2), 2)), value

# Views further off than align reaches in a small image: it says so, though it cannot find them.
wave = np.fft.fftfreq(168) ** 2
base = np.fft.ifft2(np.fft.fft2(np.random.default_rng(0).standard_normal((168, 168))) * np.exp(-8 * np.pi**2 * (wave[:, None] + wave[None]))).real
base, noise = 1000 * np.exp(0.6 * base / base.std()), np.random.default_rng(1)
far = np.stack([base[20 + r:148 + r, 20 + c:148 + c] + 3 * noise.standard_normal((128, 128)) for r, c in ((0, 0), (6, 0), (0, -6), (-6, 6), (6, 6))])
with warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    off = pli.align(far[:, None])[2]
assert 0.25 < off < np.inf and len(told) == 1, (off, len(told))

# One retardation without a number must not change which other pixels are fibreless.
for value in (np.nan, np.inf):
    hole = delay.copy()
    hole[150, 120] = value
    other = pli.section(light, hole)
    assert abs(other["levels"]["usual"] - found["levels"]["usual"]) < 1e-4, (value, other["levels"]["usual"])
    assert np.count_nonzero(other["fibreless"] != found["fibreless"]) < 10
    assert pli.strips(light, hole, height=64) == other["levels"]

# The program refuses to write over an input or two results to one file, before it opens any.
with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for name in ("a/S_NTransmittance.npy", "a/S_Retardation.npy", "b/S_NTransmittance.npy", "out/S_Mask.h5"):
        (folder / name).parent.mkdir(exist_ok=True)
        with open(folder / name, "wb") as file:
            np.save(file, np.ones((8, 8), np.float32))
    one, two, delayed = folder / "a/S_NTransmittance.npy", folder / "b/S_NTransmittance.npy", folder / "a/S_Retardation.npy"
    drawn = (folder / "out/S_Mask.h5").read_bytes()
    for given in (["--itra", one, "--iret", delayed, "--mask", folder / "out/S_Mask.h5"], ["--itra", one, two, "--iret", delayed, delayed]):
        done = subprocess.run([sys.executable, pli.__file__, *given, "-o", folder / "out"], capture_output=True, text=True)
        assert done.returncode == 2 and "would overwrite" in done.stderr, done.stderr
    assert (folder / "out/S_Mask.h5").read_bytes() == drawn

# A library that is named but not there is an error, not a reason to load another one.
def imported(library):
    return subprocess.run([sys.executable, "-c", "import bismuth_pli"], capture_output=True, text=True,
                          env={**os.environ, "BISMUTH_LIB": str(library), "PYTHONPATH": str(Path(pli.__file__).parent)}).stderr


assert "ImportError: BISMUTH_LIB" in imported("/nonexistent/libbismuth_pli.so")
# A library without the number of this interface, as older builds are, is not called. NumPy's own stands in for one.
other = next(p for p in Path(np.__file__).parent.rglob("_multiarray_umath*") if p.suffix in (".so", ".pyd"))
assert "built from another version" in (told := imported(other)), told

# A pixel without a number has no direction either.
waves = np.stack([500 * (1 + 0.5 * np.sin(2 * (np.pi * i / 9 - 1.2))) * np.ones(20) for i in range(9)])
waves[4, 11] = np.nan
assert all(np.isnan(v[11]) and np.isfinite(v[10]) for v in pli.modalities(waves))

# Three filter angles give no scatter around the sine curve, so the example cannot measure the camera's gain from them.
try:
    import matplotlib  # noqa: F401
except ImportError:
    print("pli_python: matplotlib is missing, the example was not tested")
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import tilted_views
    try:
        tilted_views.camera_gain(np.full((3, 8, 8), 100, np.float32))
    except SystemExit as stop:
        assert "--gain" in str(stop)
    else:
        raise AssertionError("a gain was measured from three angles")

# Images without rows or columns are refused as the other functions refuse them.
for empty in ((0, 5), (5, 0)):
    try:
        pli.transform(np.ones(empty, np.float32), np.eye(3))
    except ValueError:
        continue
    raise AssertionError(f"an image of {empty} was taken")

# The inclination of `section` is in degrees. The functions that take radians say so, and only then.
level = np.zeros(found["mask"].shape, np.float32)
for call in (pli.colours, pli.unit_vectors, pli.histogram, lambda d, i, mask: pli.distributions(d[None], i[None], (1, 16, 16), mask=mask[None])):
    for steep, warned in ((found["inclination"], 1), (np.radians(found["inclination"]), 0)):
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            call(level, steep, mask=found["mask"])
        assert len(told) == warned, (call, warned, len(told))

# A transmittance that was not divided by the light of the glass slide gets a warning, from the whole and in strips.
for factor, warned in ((3000, 1), (1, 0)):
    for call in (pli.section, lambda t, r, mask: pli.strips(t, r, mask=mask, height=64)):
        for mask in (None, kinds):
            with warnings.catch_warnings(record=True) as told:
                warnings.simplefilter("always")
                call(light * factor, delay, mask=mask)
            assert len(told) == warned, (factor, len(told))

# The wheel carries Bismuth's own licence beside PLImig's.
package = Path(__file__).resolve().parents[1]
assert (package / "LICENSE").read_bytes() == (package.parent / "LICENSE").read_bytes() and '"LICENSE",' in (package / "pyproject.toml").read_text()
print("pli_python: all passed")
