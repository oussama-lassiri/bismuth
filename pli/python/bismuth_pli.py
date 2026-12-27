"""3D-PLI tools of Bismuth for NumPy arrays.

Install it with `pip install .` in the folder pli, or build the library alone and import this file:

    cargo build --release --manifest-path pli/Cargo.toml

It is looked for in $BISMUTH_LIB, next to this file and in target/release of the package. Angles are in radians unless noted.

As a program it takes the place of PLImig's PLImigPipeline, with the same options, file names, datasets and attributes:

    python -m bismuth_pli --itra NTransmittance.h5 --iret Retardation.h5 -o folder [--detailed]

It reads and writes HDF5 files as the group lays them out now (see read and write). Sections that are too large for the memory
are computed strip by strip, with the same results.
"""
import contextlib
import ctypes
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path

if __name__ == "__main__":  # Huge pages would first have to be put together, which can take longer than the analysis.
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    _threads = os.environ.get("BISMUTH_NUM_THREADS", "")
    os.environ.setdefault("BLOSC_NTHREADS", str(min(8, int(_threads) if _threads.isdigit() and int(_threads) else os.cpu_count() or 1)))
    with contextlib.suppress(AttributeError, TypeError):  # HDF5 takes memory for every chunk. The C library shall keep it instead of clearing it anew.
        for _what, _bytes in ((-1, 256 << 20), (-3, 32 << 20)):  # M_TRIM_THRESHOLD and M_MMAP_THRESHOLD
            ctypes.CDLL(None).mallopt(_what, _bytes)
import numpy as np

_here = Path(__file__).resolve().parent
_name = {"win32": "bismuth_pli.dll", "darwin": "libbismuth_pli.dylib"}.get(sys.platform, "libbismuth_pli.so")
_chosen = os.environ.get("BISMUTH_LIB")
if _chosen and not Path(_chosen).exists():
    raise ImportError(f"BISMUTH_LIB names {_chosen}, which does not exist")
_places = [_chosen, _here / _name, _here.parent / "target/release" / _name]
try:
    _lib = ctypes.CDLL(str(next((p for p in _places if p and Path(p).exists()), _name)))
except OSError as error:
    raise ImportError(f"{_name} not found or not usable; run `pip install .` in the folder pli of the repository") from error
_real, _pointer = ctypes.c_double, ctypes.c_void_p


_INTERFACE = 1  # as bismuth_pli_interface in src/capi.rs
if getattr(_lib, "bismuth_pli_interface", lambda: 0)() != _INTERFACE:
    raise ImportError(f"{_lib._name} was built from another version of bismuth-pli: build it again with `pip install .` "
                      "or `cargo build --release` in the folder pli")


class _size(ctypes.c_size_t):
    """A size that rejects negative numbers, which ctypes would turn into huge ones, and fractions."""
    @classmethod
    def from_param(cls, value):
        if not (0 <= value < 2**48 and value == int(value)):
            raise ValueError(f"{value} is not a possible size")
        return ctypes.c_size_t(int(value))


_lib.bismuth_pli_fit.argtypes = [_size, _pointer, _size, _real, _real, _size, _pointer, _size, _size, _real, _pointer]
_lib.bismuth_pli_fit_shared.argtypes = [_size, _pointer, _size, _real, _real, _size, _pointer, _size, _size, _pointer]
_lib.bismuth_pli_upright.argtypes = [_size, _pointer, _size, _real, _real, _size, _pointer, _size, ctypes.c_int, _size, _pointer]
_lib.bismuth_pli_align.argtypes = [_size, _size, _pointer, ctypes.c_int, _pointer, _pointer]
_lib.bismuth_pli_odf.argtypes = [_pointer] * 5 + [_size, _pointer]
_lib.bismuth_pli_probability.argtypes = [_size, _pointer, _pointer, _real, _real, _real, _size, ctypes.c_uint64, _pointer, _pointer]
_lib.bismuth_pli_median.argtypes = [_size, _pointer, _pointer, _size, _size, _pointer]
_lib.bismuth_pli_section.argtypes = [_size, _size, _pointer, _pointer, _pointer, _size, _real, _real, _size, ctypes.c_uint64, _pointer, _pointer, _pointer]
_LOAD = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, _pointer, _pointer, _pointer)
_SAVE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(_pointer), ctypes.POINTER(_pointer), _pointer)
_lib.bismuth_pli_strips.argtypes = [_size, _size, _size, _LOAD, ctypes.c_int, _SAVE, _size, _real, _real, _size, ctypes.c_uint64, _pointer]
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
    return np.require(np.ascontiguousarray(a, dtype=kind), requirements=["C", "A"])


def _kinds(mask):
    """A mask of any type as bytes. Whole numbers from 0 to 255 keep their value; any other but 0 counts as 1."""
    mask = np.asarray(mask)
    if mask.dtype == np.uint8:
        return mask
    with np.errstate(invalid="ignore"):
        return np.where((mask >= 0) & (mask <= 255) & (mask == np.floor(mask)), mask, mask != 0).astype(np.uint8)


def _in_radians(inclination, mask=None):
    """Warns if an inclination is clearly in degrees, as `section` returns it. Looks at some pixels only, to cost no time."""
    step = inclination.size // 10000 | 1
    some = inclination.ravel()[::step]
    if mask is not None:
        some = some[mask.ravel()[::step] != 0]
    if (np.isfinite(some) & (np.abs(some) > np.pi)).any():
        warnings.warn("the inclination looks like degrees, as `section` returns it, but radians are expected: use np.radians", stacklevel=3)


def _matrices(a, *shape):
    """Affine matrices, checked: the library reads as many numbers as it expects."""
    a = np.asarray(a, np.float64)
    if a.shape != shape or not np.isfinite(a).all() or not (a[..., 2, :] == [0, 0, 1]).all():
        raise ValueError(f"finite affine matrices of the shape {shape} with a last row of 0, 0, 1 needed")
    return a


def _images(*images, mask=None):
    """The images as f32 and the mask as bytes, all of one size, with the mask's address or None."""
    images = [_array(a) for a in images]
    mask = None if mask is None else _array(_kinds(mask), np.uint8)
    if any(a.shape != images[0].shape for a in images + ([] if mask is None else [mask])):
        raise ValueError("all images must have the same size")
    return images, mask, None if mask is None else mask.ctypes.data


def fit(images, tilts, gain, offset=0.0, radius=0, limit=20.0):
    """Fibre orientation, thickness and their errors for every pixel.

    images: array [tilt, filter angle, ...pixels]; the last two dimensions are rows and columns.
    tilts: (angle inside the tissue, direction) of every tilt.
    gain: variance of the camera signal divided by its mean. Returns a structured array of type FIBRE.
    radius: with 1 or more, a pixel is fitted together with the neighbours up to this many pixels away that show the same
    fibre. 5 gives the least noise. Sheets of fibres thinner than about five pixels can vanish if they differ in slope
    alone: 3 is safer for them, and 0 fits every pixel alone. Neighbours always lie in the same section.
    limit: a neighbour is left out if the pixel's fibre raises the neighbour's error by more than about this. Equal fibres
    stay below 7.8 in 95 of 100 cases. The larger limit also lets fibres in that differ a little, which lowers the error of
    the result; with 7.8, thin sheets in strong tissue are safer.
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


def fit_shared(images, tilts, gain, offset=0.0, radius=7):
    """Like `fit`, but direction and slope are learned from the neighbours one after the other. For tissue that changes a lot.

    images: one section, [tilt, filter angle, rows, columns], as `upright` returns them. The other arguments are those of
    `fit`. Neighbours whose directions differ still help with the slope, which a single pixel hardly shows. What they
    predict counts only as far as it is surer than the pixel's own measurement. Sheets of two or three pixels can vanish
    in tissue with a weak signal if they differ in slope alone; a radius of 3 is safer for them.
    `pixels` of the result says how many times smaller the variance of the part out of the plane is than from the pixel
    alone. For relative thicknesses up to 1.
    """
    images, tilts = _array(images), _array(tilts, np.float64).reshape(-1, 2)
    if images.ndim != 4 or images.shape[0] != len(tilts):
        raise ValueError("images must be [tilt, filter angle, rows, columns] with one entry in tilts per tilt")
    out = np.empty(images.shape[2:], FIBRE)
    _check(_lib.bismuth_pli_fit_shared(len(tilts), tilts.ctypes.data, images.shape[1], offset, gain, out.size, images.ctypes.data,
                                       images.shape[-1], radius, out.ctypes.data))
    return out


def align(images, start=None, down=False):
    """Aligns four tilted views with the flat one. Returns the moved images, five matrices for `transform`, and the error.

    images: [tilt, filter angle, rows, columns], tilts as from `five_tilts`, at least 128 rows and columns.
    start: five 3 by 3 matrices to begin with, for views further off than about 5 pixels in images with less than 192 rows or
    columns, 8 pixels from 192 on and 10 from 384 on. Further off the search can fail, and then the error is often understated.
    down: as for `upright`. Slanted light shifts the depths of the tissue against each other. That does not mislead this
    method, except for a common way outwards of up to a few tenths of a pixel, which `upright` removes. Moved images are NaN
    outside of what the camera saw. The error is what to expect in pixels, without the common way outwards. It is infinite
    if a view does not resemble the flat one. A warning comes if it is above a quarter of a pixel.
    """
    images = _array(images)
    if images.ndim != 4 or len(images) != 5 or not images.shape[1]:
        raise ValueError("images must be [tilt, filter angle, rows, columns] of five tilts")
    back = np.linalg.inv(_matrices(np.tile(np.eye(3), (5, 1, 1)) if start is None else start, 5, 3, 3))[:, :2].copy()
    views, error = _array(images.mean(1)), np.zeros(1)
    _check(_lib.bismuth_pli_align(*images.shape[2:], views.ctypes.data, down, back.ctypes.data, error.ctypes.data))
    if not error[0] < np.inf:
        warnings.warn("the views are not aligned: at least one does not resemble the flat one", stacklevel=2)
    elif error[0] > 0.25:
        warnings.warn(f"the views may be {error[0]:.2f} pixels apart, too far for `upright`: give `start` or larger images", stacklevel=2)
    moves = np.linalg.inv(np.concatenate([back, np.tile([[[0.0, 0.0, 1.0]]], (5, 1, 1))], 1))
    return np.stack([images[0]] + [transform(i, m, "cubic") for i, m in zip(images[1:], moves[1:])]), moves, float(error[0])


def upright(images, tilts, gain, offset=0.0, radius=1, *, down=False):
    """The images without the sideways way that slanted light takes through the tissue, for `fit_shared` or `fit`.

    Tilted by 3.9 degrees, light moves sideways by two pixels of the LMP-3D on its way through 60 micrometres. `fit` reads
    that as inclination wherever the tissue changes from pixel to pixel. Views from opposite sides tell the two apart.
    images: aligned views of one section, [tilt, filter angle, rows, columns], with tilts from `five_tilts`. Columns must
    run towards 0 degrees and rows towards 90, or towards 270 with `down`. The wrong choice does harm, and so do views
    that lie a quarter of a pixel apart: use `align`. Pixels without light or close to saturation stay as they are. Parts
    of an image that are computed on their own should overlap by 40 pixels.
    radius: neighbours up to this many pixels away help to find the inclination between the rounds. A larger radius gives a
    little less noise and erases more structures of two or three pixels in weak tissue. With 0 even tissue is noisier.
    """
    images, tilts = _array(images), _array(tilts, np.float64).reshape(-1, 2)
    if images.ndim != 4 or images.shape[0] != len(tilts):
        raise ValueError("images must be [tilt, filter angle, rows, columns] with one entry in tilts per tilt")
    out = np.empty_like(images)
    _check(_lib.bismuth_pli_upright(len(tilts), tilts.ctypes.data, images.shape[1], offset, gain, images[0, 0].size, images.ctypes.data,
                                    images.shape[-1], down, radius, out.ctypes.data))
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
    if len(block) != 3 or min(block) < 1 or bands % 2 or not 0 <= bands <= 32:
        raise ValueError("blocks [sections, rows, columns] of at least one pixel and even bands up to 32")
    shape, block = _array(direction.shape, np.uintp), _array(block, np.uintp)
    out = np.empty([-(-int(s) // int(b)) for s, b in zip(shape, block)] + [(bands // 2 + 1) * (bands + 1)], np.float32)
    mask = None if mask is None else _array(_kinds(mask), np.uint8)
    _in_radians(inclination, mask)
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
    """Median over the round window of PLImig. With a mask, of any type, only pixels with the same mask value count: whole
    numbers from 0 to 255 are kept apart, any other value but 0 counts as 1."""
    (image,), mask, address = _images(image, mask=mask)
    if image.ndim != 2:
        raise ValueError("image must be [rows, columns]")
    out = np.empty_like(image)
    _check(_lib.bismuth_pli_median(image.size, image.ctypes.data, address, image.shape[-1], radius, out.ctypes.data))
    return out


LEVELS = ("background", "reference", "transmittance", "transmittance_above", "transmittance_below",
          "retardation", "retardation_above", "retardation_below", "gray", "dark", "strong", "weak", "clear", "least", "usual")


_IMAGES, _MARKS = ("transmittance", "retardation", "probability", "inclination"), ("mask", "saturation", "fibreless")


def _normalised(levels):
    """Warns if the level between glass and gray matter, near 1 for a relative transmittance, is far above it."""
    if levels[0] > 2:
        warnings.warn(f"the transmittance is not relative to the light without tissue (the glass begins at {levels[0]:.4g}): "
                      "divide it by that of the empty slide, or the masks and inclinations are wrong", stacklevel=3)


def _analyse(transmittance, retardation, mask, run):
    """Calls run with the inputs and with memory for the results, and returns these."""
    (transmittance, retardation), mask, address = _images(transmittance, retardation, mask=mask)
    if transmittance.ndim != 2:
        raise ValueError("transmittance and retardation must be [rows, columns]")
    out = {name: np.empty(transmittance.shape, np.float32) for name in _IMAGES}
    out.update({name: np.empty(transmittance.shape, np.uint8) for name in _MARKS})
    images, marks = (_pointer * 4)(*(out[name].ctypes.data for name in _IMAGES)), (_pointer * 3)(*(out[name].ctypes.data for name in _MARKS))
    _check(run((transmittance.size, transmittance.shape[1], transmittance.ctypes.data, retardation.ctypes.data, address), (images, marks)))
    return out


def _given(background, reference, transmittance, retardation):
    """Memory for the levels, with those that are given."""
    levels = np.full(len(LEVELS), np.nan)
    levels[:4] = [np.nan if v is None else v for v in (background, reference, transmittance, retardation)]
    return levels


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
    levels = _given(background, reference, transmittance_threshold, retardation_threshold)
    out = _analyse(transmittance, retardation, mask, lambda images, results: _lib.bismuth_pli_section(*images, radius, region, part, draws, seed, levels.ctypes.data, *results))
    _normalised(levels)
    out["levels"] = {**dict(zip(LEVELS, levels.tolist())), "radius": radius}
    return out


def strips(transmittance, retardation, background=None, reference=None, transmittance_threshold=None, retardation_threshold=None,
           radius=5, region=1e-4, part=0.25, draws=200, seed=1, mask=None, save=None, height=2048):
    """What `section` does, for sections that are too large for the memory. Returns the levels; all results have the same bits.

    transmittance, retardation, mask: names of files, or anything with a shape of which slices are arrays, such as datasets of
    h5py. Everything is read `height` rows at a time, five times and once more with `save`. Of the files only HDF5 and NumPy
    files are read in parts; the others are in memory as a whole.
    save: called with the first row, the end and the results for these rows, from the top to the bottom. The results are named as
    in `section`, with the transmittance after a plain median filter as "median". They must be copied to be kept.
    Memory: about 31 bytes for every pixel of `height` rows and, in measured sections, up to 0.5 bytes for every pixel in all.
    """
    levels, errors = _given(background, reference, transmittance_threshold, retardation_threshold), []

    def careful(work):  # An exception must not pass through the library.
        def call(*values):
            try:
                work(*values)
            except BaseException as error:
                errors.append(error)
            return len(errors)
        return call

    with _opened(transmittance, retardation, mask) as images:
        rows, columns = shape = images[0].shape if len(images[0].shape) == 2 else (0, 0)
        if not rows * columns or any(image is not None and image.shape != shape for image in images):
            raise ValueError("transmittance, retardation and mask must be [rows, columns] of the same size")

        def view(address, first, end, kind=np.float32):
            data = (ctypes.c_char * ((end - first) * columns * np.dtype(kind).itemsize)).from_address(address)
            return np.frombuffer(data, kind).reshape(end - first, columns)

        def load(first, end, *to):
            for image, address in zip(images[:2], to):
                view(address, first, end)[:] = image[first:end]
            if images[2] is not None:
                view(to[2], first, end, np.uint8)[:] = _kinds(images[2][first:end])

        def give(first, end, floats, marks, plain):
            found = {name: view(address, first, end) for name, address in zip((*_IMAGES, "median"), (*floats[:4], plain))}
            found.update({name: view(address, first, end, np.uint8) for name, address in zip(_MARKS, marks[:3])})
            for image in found.values():
                image.flags.writeable = False
            save(first, end, found)

        code = _lib.bismuth_pli_strips(rows, columns, height, _LOAD(careful(load)), mask is not None, _SAVE(careful(give)) if save else _SAVE(),
                                       radius, region, part, draws, seed, levels.ctypes.data)
    if errors:
        raise errors[0]
    _check(code)
    _normalised(levels)
    return {**dict(zip(LEVELS, levels.tolist())), "radius": radius}


def region(transmittance, retardation, levels, rows, columns, mask=None):
    """The images that `section` gives for a part of a section, with the same bits, from this part of the measurement alone.

    transmittance, retardation, mask: images or names of files; of HDF5 files only the part is read. The mask must be the one
    that the whole section was analysed with, if there was one.
    levels: of the whole section, from `section`, or the name of a result file of this program. rows, columns: first and end.
    """
    if isinstance(levels, (str, Path)):
        levels = dict(zip((*LEVELS, "radius"), read(levels, part=np.s_[:1, :1])[1]["bismuth_levels"]))
    radius, numbers = int(levels["radius"]), np.array([float(levels[name]) for name in LEVELS])
    if radius < 0:
        raise ValueError("the radius in levels must not be negative")
    (top, bottom), (left, right) = rows, columns
    if not (0 <= top < bottom and 0 <= left < right):
        raise ValueError("rows and columns must be (first, end) with first < end")
    # The median filters look at 2 * radius pixels around the part. At the border of the section slices end by themselves.
    up, before = min(top, 2 * radius), min(left, 2 * radius)
    around = np.s_[top - up:bottom + 2 * radius, left - before:right + 2 * radius]
    with _opened(transmittance, retardation, mask) as images:
        parts = [None if image is None else image[around] for image in images]
    out = _analyse(*parts, lambda images, results: _lib.bismuth_pli_region(*images, radius, numbers.ctypes.data, *results))
    out = {name: image[up:up + bottom - top, before:before + right - left].copy() for name, image in out.items()}
    if out["mask"].shape != (bottom - top, right - left):
        raise ValueError("the part reaches beyond the section")
    return out


def _three(shape, out, *images):
    """Memory for three images: new, or the caller's, which saves the time that the system needs to clear new memory."""
    if out is None:
        return np.empty((3,) + shape, np.float32)
    if out.shape != (3,) + shape or out.dtype != np.float32 or not out.flags.carray or any(np.may_share_memory(out, i) for i in images):
        raise ValueError(f"out must be a float32 array of the shape {(3,) + shape} without gaps, and not a part of the input")
    return out


def modalities(images, offset=0.0, out=None):
    """Transmittance (twice the mean, as in fastPLI), direction and retardation from images [filter angle, ...pixels].
    out: float32 array [3, ...pixels] that takes the results."""
    if np.ndim(images) < 1:  # _array would make it one filter angle
        raise ValueError("images must be [filter angle, ...pixels]")
    images = _array(images)
    out = _three(images.shape[1:], out, images)
    _check(_lib.bismuth_pli_modalities(len(images), offset, out[0].size, images.ctypes.data, *(o.ctypes.data for o in out)))
    return tuple(out)


def colours(direction, inclination, mask=None, kind="hsv"):
    """Colour image [...pixels, 3] of the orientations. "hsv": the hue shows the direction, steep fibres are dark.
    "rgb": red, green and blue show the parts along x, y and z."""
    (direction, inclination), mask, address = _images(direction, inclination, mask=mask)
    _in_radians(inclination, mask)
    out = np.empty(direction.shape + (3,), np.uint8)
    _check(_lib.bismuth_pli_orientation(direction.size, direction.ctypes.data, inclination.ctypes.data, address, ("hsv", "rgb").index(kind), out.ctypes.data))
    return out


def colour_sphere(size=128, kind="hsv"):
    """The colours of all orientations as an image [x, y, 3], to serve as a legend. For matplotlib:
    imshow(colour_sphere().swapaxes(0, 1), origin="lower")."""
    x, y = (np.mgrid[:size, :size] - size // 2) / (size // 2)
    flat = np.hypot(x, y)
    return colours(np.arctan2(y, x) % np.pi, np.arccos(np.minimum(flat, 1)), flat <= 1, kind)


def unit_vectors(direction, inclination, mask=None, out=None):
    """Parts of the fibre axes along x, y and z; 0 where the mask is. out: float32 array [3, ...pixels] that takes them."""
    (direction, inclination), mask, _ = _images(direction, inclination, mask=mask)
    _in_radians(inclination, mask)
    out = _three(direction.shape, out, direction, inclination, mask)
    _check(_lib.bismuth_pli_orientation(direction.size, direction.ctypes.data, inclination.ctypes.data, None, 2, out.ctypes.data))
    if mask is not None:
        out[:, mask == 0] = 0
    return tuple(out)


def histogram(direction, inclination, mask=None, around=100, steep=50, density=False):
    """Counts of the fibre axes [azimuth, angle to the normal] and the edges of both. An axis is counted where it points up.
    density: divide by the number of axes and by the solid angle of each bin."""
    (direction, inclination), mask, address = _images(direction, inclination, mask=mask)
    _in_radians(inclination, mask)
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
    images, back = _array(images), _array(np.linalg.inv(_matrices(matrix, 3, 3))[:2], np.float64)
    out = np.empty_like(images)
    rows, columns = images.shape[-2:]
    if not rows * columns:
        raise ValueError("images of at least one row and one column needed")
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


class _File:
    """An image in an HDF5 file, with the attributes that `read` returns. Slices read no more than they need."""

    def __init__(self, path, dataset):
        h5py, self.plugin = _hdf5()
        self.path, self.file = path, h5py.File(path, "r")
        name = dataset.strip("/")
        if name == "Image" and name not in self.file:
            name = "pyramid/00"
        self.data = self.file[name]
        self.shape, self.factor, self.angles_last = self.data.shape, 1, False
        self.attributes = {key: _plain(value) for key, value in self.data.attrs.items()}
        if name == "Image" or name.startswith("pyramid/"):
            self._describe(self.file["Image" if "Image" in self.file else "pyramid/00"])

    def _describe(self, full):
        """Completes the attributes from those of the full image and from the JSON file."""
        attributes = self.attributes = {**{key: _plain(value) for key, value in full.attrs.items()}, **self.attributes}
        step = round(full.shape[0] / self.shape[0])
        beside = Path(self.path).with_suffix(".json")
        if beside.exists():
            described = json.loads(beside.read_text(encoding="utf-8"))
            if not isinstance(described, dict):
                raise ValueError(f"{beside} does not describe an image")
            attributes.update((key, _decode(item)) for key, item in described.items())
        # Without a JSON file only a Transmittance is still to be divided: NTransmittance, Mask and others may have copied the value.
        factor = attributes.get("normalization_value") or 1
        if factor > 0 and (beside.exists() or str(attributes.get("image_modality")).lower() == "transmittance"):
            self.factor = factor
        for key in ("normalization_value", "minintensity", "maxintensity", "minimum", "maximum"):
            attributes.pop(key, None)
        if "pixel_width" not in attributes and np.size(attributes.get("spacing")) == 2:
            attributes["pixel_height"], attributes["pixel_width"] = attributes["spacing"]
        if step > 1:  # a smaller level
            for key in ("spacing", "scale", "image_height", "image_width"):
                attributes.pop(key, None)
            attributes.update({key: attributes[key] * step for key in ("pixel_height", "pixel_width") if key in attributes})
        self.angles_last = len(self.shape) > 2 and self.shape[2] == attributes.get("samples_per_pixel") != 1

    def __getitem__(self, part):
        try:
            image = self.data[part]
        except OSError as error:
            if self.plugin is None:
                raise OSError(f"{self.path} cannot be read. If it is compressed with Blosc, install hdf5plugin.") from error
            raise
        if self.factor != 1:
            image = image.astype(np.float32, copy=False)
            image /= np.float32(self.factor)
        return np.moveaxis(image, 2, 0) if self.angles_last else image


def _nifti(path):
    import gzip
    with (gzip.open if str(path).lower().endswith(".gz") else open)(path, "rb") as file:
        data = file.read()
    order = {(348).to_bytes(4, "little"): "<", (348).to_bytes(4, "big"): ">"}.get(data[:4])
    if order is None or len(data) < 348:
        raise ValueError(f"{path} is not a NIfTI-1 file: it does not begin with a header of 348 bytes")
    head = lambda kind, at, count=1: np.frombuffer(data, order + kind, count, at)
    kinds = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}
    (axes, *shape), kind, offset = head("i2", 40, 8).tolist(), int(head("i2", 70)[0]), float(head("f4", 108)[0])
    shape = shape[:max(axes, 0)]
    if not 1 <= axes <= 7 or min(shape) < 1:
        raise ValueError(f"{path} has a damaged header: {axes} axes of the lengths {shape}")
    if kind not in kinds:
        raise ValueError(f"{path} has numbers of the NIfTI type {kind}, which cannot be read")
    size = math.prod(shape)  # in Python's integers, which do not overflow
    if not 348 <= offset <= len(data) - size * np.dtype(kinds[kind]).itemsize:  # NaN fails too
        raise ValueError(f"{path} is damaged or cut off: {size} pixels from byte {offset:g} on do not fit into {len(data)} bytes")
    image = head(kinds[kind], int(offset), size)
    slope, start = head("f4", 112, 2)
    image = image.reshape(shape[::-1]).squeeze()
    unscaled = slope == 0 or not np.isfinite(slope) or (slope == 1 and start == 0)  # NIfTI-1: a slope of 0 means no scaling
    return image if unscaled else image * slope + start


def _open(image, dataset="/Image"):
    """Something with a shape of which slices are arrays, from the name of a file or from an image."""
    if not isinstance(image, (str, Path)):
        return image if image is None or hasattr(image, "shape") else np.asarray(image)
    name = str(image).lower()
    if name.endswith((".h5", ".hdf5")):
        return _File(image, dataset)
    if name.endswith((".tif", ".tiff")):
        import tifffile
        return tifffile.imread(image)
    if name.endswith(".npy"):
        return np.load(image, mmap_mode="r")
    if name.endswith((".nii", ".nii.gz")):
        return _nifti(image)
    raise ValueError(f"unknown file type: {image}")


@contextlib.contextmanager
def _opened(*images, dataset="/Image"):
    images = [_open(image, dataset) for image in images]
    try:
        yield images
    finally:
        for image in images:
            if isinstance(image, _File):
                image.file.close()


def read(path, dataset="/Image", part=None):
    """An image from an HDF5, NIfTI, TIFF or NumPy file, and its attributes. HDF5 needs h5py, TIFF tifffile.

    part: rows and columns to read, such as np.s_[1000:1512, 0:512]. Of an HDF5 file no more than needed is read then.

    HDF5 files can be those that the Fibre Architecture group in Jülich writes now, with the attributes in a JSON file beside them
    and compressed, which needs hdf5plugin, or older ones. The image is divided by its normalization_value. Several filter
    angles come first: [filter angle, rows, columns]. pixel_height and pixel_width are in micrometres."""
    with _opened(path, dataset=dataset) as (image,):
        part = () if part is None else part if isinstance(part, tuple) else (part,)
        if not isinstance(image, _File):  # filter angles come before the rows, colours after the columns
            part = (slice(None),) * (len(image.shape) - 2 - (len(image.shape) > 2 and image.shape[-1] in (3, 4))) + part
        found = image[part]
        return np.array(found) if isinstance(found, np.memmap) else found, getattr(image, "attributes", {})


class _Writer:
    """Writes what `write` describes, any number of rows at a time. The file gets its name when it is complete. Until then it has
    one that no other program uses. At the end of a `with` block a file that is not complete is removed."""

    def __init__(self, path, kind, **like):
        """kind: the image_modality. like: the shape and the type of every dataset, first of all of Image."""
        self.path, (shape, dtype) = Path(path), like["Image"]
        if self.path.suffix not in (".h5", ".hdf5") or len(shape) not in (2, 3) or 0 in shape or (len(shape) == 3 and shape[2] not in (3, 4)):
            raise ValueError("write needs a name ending in .h5 and an image [rows, columns] or [rows, columns, 3 or 4]")
        h5py, plugin = _hdf5()
        packed = plugin.Blosc(cname="lz4", clevel=5, shuffle=plugin.Blosc.BITSHUFFLE) if plugin else {}
        kind = str(kind or "").lower()
        self.kind = "transmittance" if kind.endswith("transmittance") else kind
        # In the group's published files the smaller levels of the transmittance are means, all others show every second pixel.
        self.means = self.kind == "transmittance" and np.dtype(dtype).kind == "f"
        self.part = self.path.with_name(f"{self.path.name}.{os.getpid()}-{os.urandom(4).hex()}.part")
        self.file = h5py.File(self.part, "x")
        try:
            self._lay_out(h5py, like, packed)
        except BaseException:
            self.discard()
            raise

    def _lay_out(self, h5py, like, packed):
        shape, dtype = like["Image"]
        self.data = {name: self.file.create_dataset(name, shape, dtype, chunks=tuple(min(n, 2048) for n in shape[:2]) + shape[2:], **packed)
                     for name, (shape, dtype) in like.items()}
        self.file["pyramid/00"] = h5py.SoftLink("/Image")
        self.levels = [self.data["Image"]]
        while min(shape[:2]) >= 128:  # The viewers leave out levels below 64 pixels.
            shape = ((shape[0] + 1) // 2, (shape[1] + 1) // 2, *shape[2:])
            self.levels.append(self.file.create_dataset(f"pyramid/{len(self.levels):02}", shape, dtype))
        self.block = max(2048, 2 ** (len(self.levels) - 1))  # rows written at once: whole chunks, and whole rows of the last level
        self.done, self.waiting, self.limits = dict.fromkeys(like, 0), {}, None

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.discard()

    def discard(self):
        """Removes the file, unless `close` has given it its name."""
        try:
            self.file.close()
        finally:
            self.part.unlink(missing_ok=True)

    def add(self, **images):
        """The next rows of these datasets."""
        for name, image in images.items():
            while len(image):
                kept = self.done[name] % self.block
                first = self.done[name] - kept
                size = min(self.block, len(self.data[name]) - first)
                new, image = image[:size - kept], image[size - kept:]
                self.done[name] += len(new)
                if len(new) < size:  # Compressed chunks can only be written whole.
                    if name not in self.waiting:
                        self.waiting[name] = np.empty((self.block, *new.shape[1:]), new.dtype)
                    self.waiting[name][kept:kept + len(new)] = new
                    new = self.waiting[name][:size]
                if self.done[name] == first + size:
                    self._put(name, first, new)

    def _put(self, name, first, image):
        self.data[name][first:first + len(image)] = image
        if name != "Image":
            return
        limits = [f.reduce(image, axis=None) for f in (np.fmin, np.fmax)]
        self.limits = limits if self.limits is None else [f(a, b) for f, a, b in zip((np.fmin, np.fmax), self.limits, limits)]
        for level in self.levels[1:]:
            if self.means:
                low, right = (np.minimum(np.arange(1, n + 1, 2), n - 1) for n in image.shape[:2])
                below = image[low]
                image = (image[::2, ::2] + image[::2, right] + below[:, ::2] + below[:, right]) / 4
            else:
                image = image[::2, ::2]
            first //= 2
            level[first:first + len(image)] = image

    def close(self, attributes):
        if any(self.done[name] != len(data) for name, data in self.data.items()):
            raise ValueError(f"{self.path} is not complete")
        shape, limits = self.data["Image"].shape, dict(zip(("minintensity", "maxintensity"), self.limits))
        attributes = {**attributes, **limits, "image_height": shape[0], "image_width": shape[1], "samples_per_pixel": 1, "color_channels": shape[2] if len(shape) == 3 else 1}
        simple = {key: _encode(value) for key, value in attributes.items()}
        self.file["pyramid"].attrs.update({"scales": [0.5 ** n for n in range(len(self.levels))], **limits})
        # Older tools read the attributes here. HDF5 takes none above 64 KB.
        self.file["Image"].attrs.update({key: value for key, (value, _) in simple.items() if len(str(value)) < 10000})
        self.file.close()
        self.part.replace(self.path)
        simple["image_modality"], described = (self.kind, "str"), {}
        for key, (value, name) in simple.items():
            if name == "float" and not np.isfinite(value).all():  # JSON has no word for them, but the group's readers take "nan" as a number.
                value = np.asarray(value).astype(str).tolist()
            described[key] = {"value": value, "dtype": name, **({"unit": "um"} if key in ("pixel_height", "pixel_width") else {})}
        self.path.with_suffix(".json").write_text(json.dumps(described, indent=1), encoding="utf-8")


def write(path, image, attributes=None, **more):
    """Writes an image [rows, columns] or [rows, columns, colours] as the viewers and servers of the Fibre Architecture group in
    Jülich read it: an HDF5 file with smaller levels for display, and a JSON file beside it with the attributes. Needs h5py,
    and compresses the image if hdf5plugin is installed.

    attributes: such as those from read. image_modality is the kind of image, in the group's words: transmittance, retardation,
    direction, inclination (both in degrees), mask. pixel_height and pixel_width are in micrometres.
    more: further datasets for the same file."""
    attributes, images = attributes or {}, {name: np.asarray(data) for name, data in {"Image": image, **more}.items()}
    with _Writer(path, attributes.get("image_modality"), **{name: (data.shape, data.dtype) for name, data in images.items()}) as writer:
        writer.add(**images)
        writer.close(attributes)


def _available():
    """Three quarters of the memory that is free now, in GB."""
    try:
        return 0.75e-6 * next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return np.inf


def _height(rows, columns, memory):
    """Rows to compute at once, so that the program needs at most this many GB. Strips have at least 64 rows."""
    pixels = rows * columns
    if 30 * pixels < memory * 1e9:
        return rows
    height = 2048
    while height > 64 and columns * (35 * height + 20 * 2048) + 0.6 * pixels > memory * 1e9:
        height //= 2
    return height


def _result_name(transmittance):
    """The name of the mask file that goes with a transmittance file, without its ending."""
    name = Path(transmittance).name
    for end in (".gz", ".nii", ".h5", ".hdf5", ".tiff", ".tif", ".npy"):
        name = name.removesuffix(end)
    name = re.sub("NTransmittance|Transmittance|(?<![a-z])n?transmittance", "Mask", name)
    return name if "Mask" in name else name + "_Mask"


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
    parser.add_argument("--memory", type=float, metavar="GB", help="compute larger sections in strips, with the same results (default: three quarters of the free memory on Linux, no limit elsewhere)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random draws")
    args = parser.parse_args()
    if len(args.itra) != len(args.iret):
        parser.error("as many retardation as transmittance files needed")
    if args.mask and len(args.mask) != len(args.itra):
        parser.error("as many masks as transmittance files needed")
    args.output.mkdir(parents=True, exist_ok=True)
    taken = {Path(given).resolve() for given in (*args.itra, *args.iret, *(args.mask or []))}
    taken |= {given.with_suffix(".h5") for given in taken if given.suffix == ".hdf5"}  # they share the JSON file
    for name in map(_result_name, args.itra):
        for kind in ["median5NTransmittance", "Mask", "Inclination"] + ["Saturation"] * args.detailed:
            path = (args.output / (name.replace("Mask", kind) + ".h5")).resolve()
            if path in taken:
                parser.error(f"{path} would overwrite an input or another result: choose another folder or other names")
            taken.add(path)
    for transmittance, retardation, mask in zip(args.itra, args.iret, args.mask or [None] * len(args.itra)):
        name = _result_name(transmittance)
        # The files with their datasets and what they show.
        files = {"median5NTransmittance": {"Image": "median"}, "Mask": {"Image": "mask", "Probability": "probability"}, "Inclination": {"Image": "inclination"}}
        if args.detailed:
            files["Mask"]["NoNerveFibers"], files["Saturation"] = "fibreless", {"Image": "saturation"}
        writers = {}

        def save(first, end, found):
            if args.detailed:
                found["fibreless"] = found["fibreless"] * np.uint8(255)
            for kind, images in files.items():
                if first == 0:
                    path = args.output / (name.replace("Mask", kind) + ".h5")
                    writers[kind] = unfinished.enter_context(_Writer(path, kind, **{key: (shape, found[what].dtype) for key, what in images.items()}))
                writers[kind].add(**{key: found[what] for key, what in images.items()})

        with contextlib.ExitStack() as unfinished:  # what is not complete at the end is removed
            with _opened(transmittance, retardation, dataset=args.dataset) as (t, r), _opened(mask) as (mask,):
                shape, attributes = t.shape, dict(getattr(t, "attributes", {}))
                # As in PLImig, a negative level is looked for in the images.
                settings = [None if v is None or v < 0 else v for v in (args.tback, args.tref, args.tthres, args.rthres)]
                height = _height(*shape[:2], _available() if args.memory is None else args.memory)
                if height < shape[0]:
                    print(f"{name}: too large for the memory at once, computed in strips of {height} rows", file=sys.stderr)
                    level = strips(t, r, *settings, seed=args.seed, mask=mask, save=save, height=height)
                else:
                    t = t[()]
                    found = section(t, r[()], *settings, seed=args.seed, mask=None if mask is None else mask[()])
                    level, found["median"] = found.pop("levels"), median(t)
                    save(0, shape[0], found)
            attributes["bismuth_levels"] = list(level.values())  # for region
            limits = {"i_lower": level["transmittance"], "r_thres": level["retardation"], "i_rmax": level["reference"], "i_upper": level["background"]}
            fibres = {"im": level["dark"], "ic": level["gray"], "rmax_white": level["strong"], "rmax_gray": level["weak"]}
            for kind, writer in writers.items():
                values = {"median5NTransmittance": {"median_kernel_size": 5}, "Mask": limits}.get(kind, fibres)
                writer.close({**attributes, **values, "image_modality": kind, "software": "bismuth_pli.py"})
            print(name, *(f"{key} {value:.6g}" for key, value in {**limits, **fibres}.items()))


if __name__ == "__main__":
    _main()
