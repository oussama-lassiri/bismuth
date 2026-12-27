"""Tests that pli/python/bismuth_pli.py refuses damaged input and leaves no unfinished files. Needs what python.py needs:

    cargo build --release --manifest-path pli/Cargo.toml
    python3 pli/tests/wave2_python.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import bismuth_pli as pli  # noqa: E402


def refused(call, *words, kind=ValueError):
    try:
        call()
    except kind as error:
        assert all(word in str(error) for word in words), error
    else:
        raise AssertionError(f"{words}: taken")


image = np.arange(20, dtype=np.float32).reshape(4, 5)
for wrong in (np.float32(1), image[0], image[None]):
    refused(lambda: pli.median(wrong), "rows, columns")
assert pli.median(image).shape == image.shape
refused(lambda: pli.modalities(np.float32(1)), "filter angle")
refused(lambda: pli.region(image, image, {**dict.fromkeys(pli.LEVELS, 0.5), "radius": -1}, (0, 2), (0, 2)), "radius")


def nifti(order="<", size=348, shape=(2, 5, 4), kind=16, offset=352.0):
    head = bytearray(352)
    for of, at, values in (("i4", 0, [size]), ("i2", 40, [*shape, *[1] * (8 - len(shape))]), ("i2", 70, [kind]), ("f4", 108, [offset, 1, 0])):
        data = np.array(values, order + of).tobytes()
        head[at:at + len(data)] = data
    return bytes(head) + image.astype(order + "f4").tobytes()


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "image.nii"

    def stored(data):
        path.write_bytes(data)
        return pli.read(path)[0]

    for order in "<>":
        assert np.array_equal(stored(nifti(order)), image)
    for data, word in ((b"", "NIfTI-1"), (nifti()[:300], "NIfTI-1"), (nifti(size=540), "NIfTI-1"), (nifti(shape=(0, 5, 4)), "axes"), (nifti(shape=(-3, 5, 4)), "axes"),
                       (nifti(shape=(8, 5, 4)), "axes"), (nifti(shape=(2, 5, -4)), "axes"), (nifti(shape=(2, 0, 4)), "axes"), (nifti(kind=32), "type 32"), (nifti()[:-1], "cut off"),
                       (nifti(shape=(7, *[32767] * 7)), "cut off"), *((nifti(offset=offset), "cut off") for offset in (0, 347, -352, 356, 1e30, np.nan, np.inf))):
        refused(lambda: stored(data), str(path), word)

try:
    import h5py
except ImportError:
    print("wave2_python: h5py is missing, the files that are written were not tested")
    sys.exit()

like = {"Image": (image.shape, image.dtype)}
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "image.h5"
    left = lambda: sorted(found.name for found in Path(folder).iterdir())

    # Two programs that write the same file do not write into each other's.
    with pli._Writer(path, "mask", **like) as one, pli._Writer(path, "mask", **like) as other:
        assert one.part != other.part and len(left()) == 2
        one.add(Image=image)
        other.add(Image=image + 1)
        one.close({})
        assert np.array_equal(pli.read(path)[0], image)
        other.close({})
        assert np.array_equal(pli.read(path)[0], image + 1)
    assert left() == ["image.h5", "image.json"]

    # What fails half way leaves the earlier file alone and nothing beside it.
    before = path.read_bytes()
    refused(lambda: pli.write(path, image, Probability=image[:0]))
    refused(lambda: pli.write(path, image, {"image_modality": "mask"}, **{"Image/below": image}), kind=TypeError)

    def fail():
        with pli._Writer(path, "mask", **like) as writer:
            writer.add(Image=image[:2])
            writer.close({})
    refused(fail, "not complete")
    assert left() == ["image.h5", "image.json"] and path.read_bytes() == before
    with h5py.File(path) as file:
        assert np.array_equal(file["Image"][()], image + 1)

print("wave2_python: all passed")
