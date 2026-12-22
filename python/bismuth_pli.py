"""3D-PLI tools of Bismuth for NumPy arrays.

Build the library once, then import this file:

    cargo build --release --manifest-path core/Cargo.toml --features pli-capi

It is looked for in $BISMUTH_LIB, next to this file and in core/target/release. Angles are in radians.
"""
import ctypes
import os
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
_places = [os.environ.get("BISMUTH_LIB"), _here / "libbismuth.so", _here.parent / "core/target/release/libbismuth.so"]
_lib = ctypes.CDLL(str(next((p for p in _places if p and Path(p).exists()), "libbismuth.so")))
_size, _real, _pointer = ctypes.c_size_t, ctypes.c_double, ctypes.c_void_p
_lib.bismuth_pli_fit.argtypes = [_size, _pointer, _size, _real, _real, _size, _pointer, _size, _size, _real, _pointer]
_lib.bismuth_pli_odf.argtypes = [_pointer] * 5 + [_size, _pointer]
_lib.bismuth_pli_probability.argtypes = [_size, _pointer, _pointer, _real, _real, _real, _size, ctypes.c_uint64, _pointer, _pointer]

FIBRE = np.dtype([(name, np.float32) for name in (
    "direction", "inclination", "thickness", "direction_error", "inclination_error", "thickness_error", "axis_error", "deviation", "pixels")])


def _check(code):
    if code:
        raise ValueError("Bismuth rejected the input; the reason is on standard error")


def _array(a, kind=np.float32):
    return np.ascontiguousarray(a, dtype=kind)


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
