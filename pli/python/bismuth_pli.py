"""3D-PLI tools of Bismuth for NumPy arrays.

Build the library once, then import this file:

    cargo build --release --manifest-path pli/Cargo.toml

It is looked for in $BISMUTH_LIB, next to this file and in target/release of the package. Angles are in radians unless noted.

As a program it takes the place of PLImig's PLImigPipeline, with the same options, file names, datasets and attributes:

    python bismuth_pli.py --itra NTransmittance.h5 --iret Retardation.h5 -o folder [--detailed]

It reads and writes HDF5 files as the group lays them out now (see read and write).
"""
import ctypes
import json
import os
import re
from pathlib import Path

if __name__ == "__main__":  # Huge pages would first have to be put together, which can take longer than the analysis.
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    _threads = os.environ.get("BISMUTH_NUM_THREADS", "")
    os.environ.setdefault("BLOSC_NTHREADS", str(min(8, int(_threads) if _threads.isdigit() and int(_threads) else os.cpu_count() or 1)))
import numpy as np

_here = Path(__file__).resolve().parent
_places = [os.environ.get("BISMUTH_LIB"), _here / "libbismuth_pli.so", _here.parent / "target/release/libbismuth_pli.so"]
_lib = ctypes.CDLL(str(next((p for p in _places if p and Path(p).exists()), "libbismuth_pli.so")))
_size, _real, _pointer = ctypes.c_size_t, ctypes.c_double, ctypes.c_void_p
_lib.bismuth_pli_fit.argtypes = [_size, _pointer, _size, _real, _real, _size, _pointer, _size, _size, _real, _pointer]
_lib.bismuth_pli_odf.argtypes = [_pointer] * 5 + [_size, _pointer]
_lib.bismuth_pli_probability.argtypes = [_size, _pointer, _pointer, _real, _real, _real, _size, ctypes.c_uint64, _pointer, _pointer]
_lib.bismuth_pli_median.argtypes = [_size, _pointer, _pointer, _size, _size, _pointer]
_lib.bismuth_pli_section.argtypes = [_size, _size, _pointer, _pointer, _pointer, _size, _real, _real, _size, ctypes.c_uint64, _pointer, _pointer, _pointer]
_lib.bismuth_pli_region.argtypes = [_size, _size, _pointer, _pointer, _pointer, _size, _pointer, _pointer, _pointer]
_lib.bismuth_pli_modalities.argtypes = [_size, _real, _size] + [_pointer] * 4
_lib.bismuth_pli_orientation.argtypes = [_size, _pointer, _pointer, _pointer, ctypes.c_int, _pointer]
_lib.bismuth_pli_histogram.argtypes = [_size, _pointer, _pointer, _pointer, _size, _size, _pointer]
_lib.bismuth_pli_transform.argtypes = [_size, _size, _size, _pointer, _pointer, ctypes.c_int, _pointer]

FIBRE = np.dtype([(name, np.float32) for name in (
    "direction", "inclination", "thickness", "direction_error", "inclination_error", "thickness_error", "axis_error", "deviation", "pixels")])


def _check(code):
    if code:
        raise ValueError("Bismuth rejected the input; the reason is on standard error")


def _array(a, kind=np.float32):
    return np.ascontiguousarray(a, dtype=kind)


def _images(*images, mask=None):
    """The images as f32 and the mask as bytes, all of one size, with the mask's address or None."""
    images = [_array(a) for a in images]
    mask = None if mask is None else _array(np.asarray(mask) if np.asarray(mask).dtype == np.uint8 else np.asarray(mask) != 0, np.uint8)
    if any(a.shape != images[0].shape for a in images + ([] if mask is None else [mask])):
        raise ValueError("all images must have the same size")
    return images, mask, None if mask is None else mask.ctypes.data


def fit(images, tilts, gain, offset=0.0, radius=0, limit=7.8):
    """Fibre orientation, thickness and their errors for every pixel.

    images: array [tilt, filter angle, ...pixels]; the last two dimensions are rows and columns.
    tilts: (angle inside the tissue, direction) of every tilt.
    gain: variance of the camera signal divided by its mean. Returns a structured array of type FIBRE.
    radius: with 1 or more, a pixel is fitted together with the neighbours up to this many pixels away that show the same
    fibre. A neighbour is left out if the pixel's fibre raises the neighbour's error by more than about `limit`.
    Neighbours always lie in the same section.
    """
    images, tilts = _array(images), _array(tilts, np.float64).reshape(-1, 2)
    if images.ndim < 3 or images.shape[0] != len(tilts):
        raise ValueError("images must be [tilt, filter angle, ...pixels] with one entry in tilts per tilt")
    out = np.empty(images.shape[2:], FIBRE)
    if radius and images.ndim > 4:
        for section in np.ndindex(images.shape[2:-2]):
            out[section] = fit(images[(slice(None), slice(None), *section)], tilts, gain, offset, radius, limit)
        return out
    _check(_lib.bismuth_pli_fit(len(tilts), tilts.ctypes.data, images.shape[1], offset, gain, out.size, images.ctypes.data,
                                images.shape[-1], radius, limit, out.ctypes.data))
    return out


def five_tilts(angle):
    """One flat measurement and tilts by `angle` (inside the tissue) towards 0, 90, 180 and 270 degrees."""
    return [(0.0, 0.0)] + [(angle, np.pi / 2 * q) for q in range(4)]


def distributions(direction, inclination, block, bands=6, mask=None):
    """Spherical-harmonic coefficients of the fibre axes in every block of pixels.

    direction, inclination, mask: arrays [sections, rows, columns]. block: size of a block in the same order.
    Returns [sections, rows, columns, coefficients] over blocks, in the order fastPLI uses.
    """
    direction, inclination = _array(direction), _array(inclination)
    if direction.ndim != 3 or direction.shape != inclination.shape or (mask is not None and np.shape(mask) != direction.shape):
        raise ValueError("direction, inclination and mask must be [sections, rows, columns] of the same size")
    if min(block) < 1 or bands % 2 or not 0 <= bands <= 32:
        raise ValueError("blocks of at least one pixel and even bands up to 32")
    shape, block = _array(direction.shape, np.uintp), _array(block, np.uintp)
    out = np.empty([-(-int(s) // int(b)) for s, b in zip(shape, block)] + [(bands // 2 + 1) * (bands + 1)], np.float32)
    mask = None if mask is None else _array(mask, np.uint8)
    _check(_lib.bismuth_pli_odf(shape.ctypes.data, block.ctypes.data, direction.ctypes.data, inclination.ctypes.data,
                                None if mask is None else mask.ctypes.data, bands, out.ctypes.data))
    return out


def myelin_probability(transmittance, retardation, reference, background, part=0.25, draws=200, seed=1):
    """Probability that a pixel is strongly myelinated, with bootstrapped thresholds as in PLImig.

    reference: mean transmittance of the most strongly myelinated region. background: transmittance of the glass slide.
    As in PLImig, the transmittance threshold depends on the darkest pixel. Compare only images with the same smallest
    value, for example with the background set to 0 in all of them.
    Returns the map and the thresholds as (value, mean above, mean below) for retardation and transmittance.
    """
    transmittance, retardation = _array(transmittance), _array(retardation)
    if transmittance.shape != retardation.shape:
        raise ValueError("transmittance and retardation must have the same size")
    out, found = np.empty(transmittance.shape, np.float32), np.empty(6)
    _check(_lib.bismuth_pli_probability(out.size, transmittance.ctypes.data, retardation.ctypes.data, reference, background,
                                        part, draws, seed, found.ctypes.data, out.ctypes.data))
    return out, {"retardation": tuple(found[:3]), "transmittance": tuple(found[3:])}


def median(image, radius=5, mask=None):
    """Median over the round window of PLImig. With a mask of bytes, only pixels with the same mask value count."""
    (image,), mask, address = _images(image, mask=mask)
    out = np.empty_like(image)
    _check(_lib.bismuth_pli_median(image.size, image.ctypes.data, address, image.shape[-1], radius, out.ctypes.data))
    return out


LEVELS = ("background", "reference", "transmittance", "transmittance_above", "transmittance_below",
          "retardation", "retardation_above", "retardation_below", "gray", "dark", "strong", "weak", "clear", "least", "usual")


def _analyse(transmittance, retardation, mask, run):
    """Calls run with the inputs and with memory for the results, and returns these."""
    if mask is not None and np.asarray(mask).dtype != np.uint8:  # keeps the known kinds of tissue
        mask = np.asarray(mask)
        mask = np.where((mask == 100) | (mask == 200), mask, mask != 0).astype(np.uint8)
    (transmittance, retardation), mask, address = _images(transmittance, retardation, mask=mask)
    if transmittance.ndim != 2:
        raise ValueError("transmittance and retardation must be [rows, columns]")
    out = {name: np.empty(transmittance.shape, np.float32) for name in ("transmittance", "retardation", "probability", "inclination")}
    out.update({name: np.empty(transmittance.shape, np.uint8) for name in ("mask", "saturation", "fibreless")})
    images, marks = (_pointer * 4)(*(a.ctypes.data for a in list(out.values())[:4])), (_pointer * 3)(*(a.ctypes.data for a in list(out.values())[4:]))
    _check(run((transmittance.size, transmittance.shape[1], transmittance.ctypes.data, retardation.ctypes.data, address), (images, marks)))
    return out


def section(transmittance, retardation, background=None, reference=None, transmittance_threshold=None, retardation_threshold=None,
            radius=5, region=1e-4, part=0.25, draws=200, seed=1, mask=None):
    """Masks, myelin map and inclination of a section, with the steps and rules of PLImig.

    transmittance: relative to the light without tissue. The levels are found in the images unless they are given.
    region: size of the region with the strongest retardation, as a part of the tissue.
    mask: from another program. 0 leaves a pixel out, 100 is gray and 200 white matter, and any other value is tissue whose
    kind is looked for. What the images show where it is 0, such as labels, has no influence on the tissue in the results.
    Returns a dictionary with the images transmittance (after a median filter that keeps gray and white matter apart),
    retardation (without background), probability (of strong myelination; 0 or 1 where the mask gives the kind), inclination
    (in degrees), mask (0 background, 100 gray, 200 white matter), saturation and fibreless, and with the levels, named as in
    LEVELS, and the radius. From these numbers `region` computes any part again.
    """
    levels = np.full(len(LEVELS), np.nan)
    levels[:4] = [np.nan if v is None else v for v in (background, reference, transmittance_threshold, retardation_threshold)]
    out = _analyse(transmittance, retardation, mask, lambda images, results: _lib.bismuth_pli_section(*images, radius, region, part, draws, seed, levels.ctypes.data, *results))
    out["levels"] = {**dict(zip(LEVELS, levels.tolist())), "radius": radius}
    return out


def region(transmittance, retardation, levels, rows, columns, mask=None):
    """The images that `section` gives for a part of a section, with the same bits, from this part of the measurement alone.

    transmittance, retardation, mask: images or names of files; of HDF5 files only the part is read. The mask must be the one
    that the whole section was analysed with, if there was one.
    levels: of the whole section, from `section`, or the name of a result file of this program. rows, columns: first and end.
    """
    if isinstance(levels, (str, Path)):
        levels = dict(zip((*LEVELS, "radius"), read(levels, part=np.s_[:1, :1])[1]["bismuth_levels"]))
    radius, numbers = int(levels["radius"]), np.array([levels[name] for name in LEVELS], np.float64)
    (top, bottom), (left, right) = rows, columns
    if not (0 <= top < bottom and 0 <= left < right):
        raise ValueError("rows and columns must be (first, end) with first < end")
    # The median filters look at 2 * radius pixels around the part. At the border of the section slices end by themselves.
    up, before = min(top, 2 * radius), min(left, 2 * radius)
    around = np.s_[top - up:bottom + 2 * radius, left - before:right + 2 * radius]
    parts = [None if image is None else read(image, part=around)[0] if isinstance(image, (str, Path)) else image[around] for image in (transmittance, retardation, mask)]
    out = _analyse(*parts, lambda images, results: _lib.bismuth_pli_region(*images, radius, numbers.ctypes.data, *results))
    out = {name: image[up:up + bottom - top, before:before + right - left].copy() for name, image in out.items()}
    if out["mask"].shape != (bottom - top, right - left):
        raise ValueError("the part reaches beyond the section")
    return out


def _three(shape, out):
    """Memory for three images: new, or the caller's, which saves the time that the system needs to clear new memory."""
    if out is None:
        return np.empty((3,) + shape, np.float32)
    if out.shape != (3,) + shape or out.dtype != np.float32 or not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError(f"out must be a float32 array of the shape {(3,) + shape} without gaps")
    return out


def modalities(images, offset=0.0, out=None):
    """Transmittance (twice the mean, as in fastPLI), direction and retardation from images [filter angle, ...pixels].
    out: float32 array [3, ...pixels] that takes the results."""
    images = _array(images)
    out = _three(images.shape[1:], out)
    _check(_lib.bismuth_pli_modalities(len(images), offset, out[0].size, images.ctypes.data, *(o.ctypes.data for o in out)))
    return tuple(out)


def colours(direction, inclination, mask=None, kind="hsv"):
    """Colour image [...pixels, 3] of the orientations. "hsv": the hue shows the direction, steep fibres are dark.
    "rgb": red, green and blue show the parts along x, y and z."""
    (direction, inclination), mask, address = _images(direction, inclination, mask=mask)
    out = np.empty(direction.shape + (3,), np.uint8)
    _check(_lib.bismuth_pli_orientation(direction.size, direction.ctypes.data, inclination.ctypes.data, address, ("hsv", "rgb").index(kind), out.ctypes.data))
    return out


def colour_sphere(size=128, kind="hsv"):
    """The colours of all orientations as an image, to serve as a legend."""
    x, y = (np.mgrid[:size, :size] - size // 2) / (size // 2)
    flat = np.hypot(x, y)
    return colours(np.arctan2(y, x) % np.pi, np.arccos(np.minimum(flat, 1)), flat <= 1, kind)


def unit_vectors(direction, inclination, mask=None, out=None):
    """Parts of the fibre axes along x, y and z; 0 where the mask is. out: float32 array [3, ...pixels] that takes them."""
    (direction, inclination), mask, _ = _images(direction, inclination, mask=mask)
    out = _three(direction.shape, out)
    _check(_lib.bismuth_pli_orientation(direction.size, direction.ctypes.data, inclination.ctypes.data, None, 2, out.ctypes.data))
    if mask is not None:
        out[:, mask == 0] = 0
    return tuple(out)


def histogram(direction, inclination, mask=None, around=100, steep=50, density=False):
    """Counts of the fibre axes [azimuth, angle to the normal] and the edges of both. An axis is counted where it points up.
    density: divide by the number of axes and by the solid angle of each bin."""
    (direction, inclination), mask, address = _images(direction, inclination, mask=mask)
    out = np.empty((around, steep), np.uint64)
    _check(_lib.bismuth_pli_histogram(direction.size, direction.ctypes.data, inclination.ctypes.data, address, around, steep, out.ctypes.data))
    azimuth, angle = np.linspace(0, 2 * np.pi, around + 1), np.linspace(0, np.pi / 2, steep + 1)
    if density:
        out = out / max(1, int(out.sum())) / (-np.diff(np.cos(angle)) * azimuth[1])
    return out, azimuth, angle


def affine_matrix(before, after):
    """The 3 by 3 matrix that moves three points (row, column) to three others."""
    before, after = (np.vstack([np.asarray(p, float).T, np.ones(3)]) for p in (before, after))
    return after @ np.linalg.inv(before)


def transform(images, matrix, mode="linear"):
    """Moves images [..., rows, columns] by a 3 by 3 matrix acting on (row, column, 1).
    mode: "nearest" repeats the border; "linear" and "cubic" give NaN outside the image."""
    images, back = _array(images), _array(np.linalg.inv(matrix)[:2], np.float64)
    out = np.empty_like(images)
    rows, columns = images.shape[-2:]
    _check(_lib.bismuth_pli_transform(images.size // (rows * columns), rows, columns, images.ctypes.data, back.ctypes.data,
                                      ("nearest", "linear", "cubic").index(mode), out.ctypes.data))
    return out


def _hdf5():
    """h5py, and hdf5plugin or None. Importing hdf5plugin lets h5py read and write files compressed with Blosc."""
    import h5py
    try:
        import hdf5plugin
    except ImportError:
        hdf5plugin = None
    return h5py, hdf5plugin


def _plain(value):
    """An HDF5 attribute, with bytes as text and an array of one element as that element."""
    array = np.asarray(value)
    array = np.char.decode(array, "utf-8", "replace") if array.dtype.kind == "S" else array
    return array.item() if array.size == 1 else array


def _decode(item):
    """The value of an entry {"value": ..., "dtype": ...} of a JSON file, or the entry itself if it has another form."""
    if not isinstance(item, dict) or "value" not in item:
        return item
    value, kind = item["value"], str(item.get("dtype", ""))
    if isinstance(value, list):
        return np.array(value, kind or None)
    if value is None or not kind:
        return value
    if "bool" in kind:
        return str(value).lower() in ("true", "1")
    return next((convert(value) for word, convert in (("str", str), ("int", int), ("float", float)) if word in kind), value)


def _encode(value):
    """The value in plain Python types, and the name of its type for a JSON file."""
    value = np.asarray(json.dumps(value, default=str) if isinstance(value, dict) else value)
    value = value if value.dtype.kind in "biuf" else value.astype(str)
    return value.tolist(), {"b": "bool", "i": "int", "u": "int", "f": "float"}.get(value.dtype.kind, "str")


def _read_hdf5(path, dataset, part):
    h5py, hdf5plugin = _hdf5()
    with h5py.File(path, "r") as file:
        name = dataset.strip("/")
        if name == "Image" and name not in file:
            name = "pyramid/00"
        try:
            image = file[name][() if part is None else part]
        except OSError as error:
            if hdf5plugin is None:
                raise OSError(f"{path} cannot be read. If it is compressed with Blosc, install hdf5plugin.") from error
            raise
        attributes = {key: _plain(value) for key, value in file[name].attrs.items()}
        if name != "Image" and not name.startswith("pyramid/"):
            return image, attributes
        full = file["Image" if "Image" in file else "pyramid/00"]
        attributes = {**{key: _plain(value) for key, value in full.attrs.items()}, **attributes}
        step = round(full.shape[0] / file[name].shape[0])
    beside = Path(path).with_suffix(".json")
    if beside.exists():
        described = json.loads(beside.read_text(encoding="utf-8"))
        if not isinstance(described, dict):
            raise ValueError(f"{beside} does not describe an image")
        attributes.update((key, _decode(item)) for key, item in described.items())
    # Without a JSON file only a Transmittance is still to be divided: NTransmittance, Mask and others may have copied the value.
    factor = attributes.get("normalization_value") or 1
    if factor > 0 and factor != 1 and (beside.exists() or str(attributes.get("image_modality")).lower() == "transmittance"):
        image = image.astype(np.float32, copy=False)
        image /= np.float32(factor)
    for key in ("normalization_value", "minintensity", "maxintensity", "minimum", "maximum"):
        attributes.pop(key, None)
    if "pixel_width" not in attributes and np.size(attributes.get("spacing")) == 2:
        attributes["pixel_height"], attributes["pixel_width"] = attributes["spacing"]
    if step > 1:  # a smaller level
        for key in ("spacing", "scale", "image_height", "image_width"):
            attributes.pop(key, None)
        attributes.update({key: attributes[key] * step for key in ("pixel_height", "pixel_width") if key in attributes})
    angles_last = image.ndim > 2 and image.shape[2] == attributes.get("samples_per_pixel") != 1
    return np.moveaxis(image, 2, 0) if angles_last else image, attributes


def read(path, dataset="/Image", part=None):
    """An image from an HDF5, NIfTI, TIFF or NumPy file, and its attributes. HDF5 needs h5py, TIFF tifffile.

    part: rows and columns to read, such as np.s_[1000:1512, 0:512]. Of an HDF5 file no more than needed is read then.

    HDF5 files can be those that the Fibre Architecture group in Jülich writes now, with the attributes in a JSON file beside them
    and compressed, which needs hdf5plugin, or older ones. The image is divided by its normalization_value. Several filter
    angles come first: [filter angle, rows, columns]. pixel_height and pixel_width are in micrometres."""
    name = str(path).lower()
    if name.endswith((".h5", ".hdf5")):
        return _read_hdf5(path, dataset, part)
    if part is not None:
        image, attributes = read(path)
        return image[part], attributes
    if name.endswith((".tif", ".tiff")):
        import tifffile
        return tifffile.imread(path), {}
    if name.endswith(".npy"):
        return np.load(path), {}
    if not name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"unknown file type: {path}")
    import gzip
    with (gzip.open if name.endswith(".gz") else open)(path, "rb") as file:
        data = file.read()
    order = "<" if data[:4] == (348).to_bytes(4, "little") else ">"
    head = lambda kind, at, count=1: np.frombuffer(data, order + kind, count, at)
    kinds = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}
    shape = head("i2", 40, 8)
    image = head(kinds[int(head("i2", 70)[0])], int(head("f4", 108)[0]), int(np.prod(shape[1:1 + shape[0]], dtype=np.int64)))
    slope, start = head("f4", 112, 2)
    image = image.reshape(shape[1:1 + shape[0]][::-1]).squeeze()
    return (image if slope in (0, 1) and start == 0 else image * slope + start), {}


def write(path, image, attributes=None, **more):
    """Writes an image [rows, columns] or [rows, columns, colours] as the viewers and servers of the Fibre Architecture group in
    Jülich read it: an HDF5 file with smaller levels for display, and a JSON file beside it with the attributes. Needs h5py,
    and compresses the image if hdf5plugin is installed.

    attributes: such as those from read. image_modality is the kind of image, in the group's words: transmittance, retardation,
    direction, inclination (both in degrees), mask. pixel_height and pixel_width are in micrometres.
    more: further datasets for the same file."""
    path, image, attributes = Path(path), np.asarray(image), dict(attributes or {})
    if path.suffix not in (".h5", ".hdf5") or image.ndim not in (2, 3) or image.size == 0 or (image.ndim == 3 and image.shape[2] not in (3, 4)):
        raise ValueError("write needs a name ending in .h5 and an image [rows, columns] or [rows, columns, 3 or 4]")
    h5py, hdf5plugin = _hdf5()
    packed = hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.BITSHUFFLE) if hdf5plugin else {}
    # In the group's published files the smaller levels of the transmittance are means, all others show every second pixel.
    kind = str(attributes.get("image_modality", "")).lower()
    kind = "transmittance" if kind.endswith("transmittance") else kind
    levels = [image]
    while min(levels[-1].shape[:2]) >= 128:  # The viewers leave out levels below 64 pixels.
        last = levels[-1]
        if kind == "transmittance" and image.dtype.kind == "f":
            low, right = (np.minimum(np.arange(1, n + 1, 2), n - 1) for n in last.shape[:2])
            below = last[low]
            levels.append((last[::2, ::2] + last[::2, right] + below[:, ::2] + below[:, right]) / 4)
        else:
            levels.append(last[::2, ::2])
    limits = {"minintensity": np.nanmin(image), "maxintensity": np.nanmax(image)}
    attributes.update(limits, image_height=image.shape[0], image_width=image.shape[1], samples_per_pixel=1, color_channels=image.shape[2] if image.ndim == 3 else 1)
    simple = {key: _encode(value) for key, value in attributes.items()}
    with h5py.File(path, "w") as file:
        for key, data in {"Image": image, **more}.items():
            data = np.asarray(data)
            file.create_dataset(key, data=data, chunks=tuple(min(n, 2048) for n in data.shape[:2]) + data.shape[2:], **packed)
        file["pyramid/00"] = h5py.SoftLink("/Image")
        for number, level in enumerate(levels[1:], 1):
            file[f"pyramid/{number:02}"] = level
        file["pyramid"].attrs.update({"scales": [0.5 ** n for n in range(len(levels))], **limits})
        # Older tools read the attributes here. HDF5 takes none above 64 KB.
        file["Image"].attrs.update({key: value for key, (value, _) in simple.items() if len(str(value)) < 10000})
    simple["image_modality"], described = (kind, "str"), {}
    for key, (value, name) in simple.items():
        if name == "float" and not np.isfinite(value).all():  # JSON has no word for them, but the group's readers take "nan" as a number.
            value = np.asarray(value).astype(str).tolist()
        described[key] = {"value": value, "dtype": name, **({"unit": "um"} if key in ("pixel_height", "pixel_width") else {})}
    path.with_suffix(".json").write_text(json.dumps(described, indent=1), encoding="utf-8")


def _main():
    import argparse
    parser = argparse.ArgumentParser(description="Masks, myelin map and inclination of brain sections from 3D-PLI.")
    parser.add_argument("--itra", nargs="+", required=True, metavar="FILE", help="transmittance files, relative to the light without tissue or with its normalization_value")
    parser.add_argument("--iret", nargs="+", required=True, metavar="FILE", help="retardation files, in the same order")
    parser.add_argument("--mask", nargs="+", metavar="FILE", help="masks from another program, in the same order: 0 leave out, 100 gray matter, 200 white matter, else tissue")
    parser.add_argument("-o", "--output", required=True, type=Path, help="folder for the results")
    parser.add_argument("-d", "--dataset", default="/Image", help="HDF5 dataset to read")
    parser.add_argument("--detailed", action="store_true", help="also write where the inclination saturates and where no fibres are seen")
    for names, text in ((("--tthres", "--ilower"), "transmittance between white and gray matter"), (("--rthres",), "retardation between white and gray matter"),
                        (("--tref", "--irmax"), "transmittance of the region with the strongest retardation"), (("--tback", "--iupper"), "transmittance between gray matter and background")):
        parser.add_argument(*names, type=float, help=text)
    parser.add_argument("--seed", type=int, default=1, help="seed of the random draws")
    args = parser.parse_args()
    if len(args.itra) != len(args.iret):
        parser.error("as many retardation as transmittance files needed")
    if args.mask and len(args.mask) != len(args.itra):
        parser.error("as many masks as transmittance files needed")
    args.output.mkdir(parents=True, exist_ok=True)
    for transmittance, retardation, mask in zip(args.itra, args.iret, args.mask or [None] * len(args.itra)):
        (t, attributes), (r, _) = read(transmittance, args.dataset), read(retardation, args.dataset)
        # As in PLImig, a negative level is looked for in the images.
        given = [None if v is None or v < 0 else v for v in (args.tback, args.tref, args.tthres, args.rthres)]
        found = section(t, r, *given, seed=args.seed, mask=None if mask is None else read(mask)[0])
        name = Path(transmittance).name
        for end in (".gz", ".nii", ".h5", ".hdf5", ".tiff", ".tif", ".npy"):
            name = name.removesuffix(end)
        name = re.sub("NTransmittance|Transmittance|(?<![a-z])n?transmittance", "Mask", name)
        name = name if "Mask" in name else name + "_Mask"
        level = found["levels"]
        attributes["bismuth_levels"] = list(level.values())  # for region
        limits = {"i_lower": level["transmittance"], "r_thres": level["retardation"], "i_rmax": level["reference"], "i_upper": level["background"]}
        fibres = {"im": level["dark"], "ic": level["gray"], "rmax_white": level["strong"], "rmax_gray": level["weak"]}
        files = {"median5NTransmittance": ({"Image": median(t)}, {"median_kernel_size": 5}),
                 "Mask": ({"Image": found["mask"], "Probability": found["probability"]}, limits),
                 "Inclination": ({"Image": found["inclination"]}, fibres)}
        if args.detailed:
            files["Mask"][0]["NoNerveFibers"] = found["fibreless"] * np.uint8(255)
            files["Saturation"] = ({"Image": found["saturation"]}, fibres)
        for kind, (images, values) in files.items():
            write(args.output / (name.replace("Mask", kind) + ".h5"), images.pop("Image"),
                  {**attributes, **values, "image_modality": kind, "software": "bismuth_pli.py"}, **images)
        print(name, *(f"{key} {value:.6g}" for key, value in {**limits, **fibres}.items()))


if __name__ == "__main__":
    _main()
