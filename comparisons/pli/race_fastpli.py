"""Races Bismuth's 3D-PLI tools against fastPLI's analysis functions on a measured brain section.

    python comparisons/pli/race_fastpli.py path/to/fastpli name_NTransmittance name_Retardation name_direction

The three images are files that bismuth_pli.read understands; the direction is in radians. fastPLI is
https://github.com/3d-pli/fastpli (tested: 39cb21a). Needs numpy, scipy and numba.

fastPLI's functions use one core, so they are timed on one core against Bismuth with one thread. For all cores, its work is
split over as many processes as there are threads. They already run, hold the images and write their part of the result to
memory shared with the caller. Every time is the median of several runs that take turns, after a first run that compiles
fastPLI's functions. One core gets the middle 1000 x 1000 pixels of the section and all cores the middle 2000 x 2000. The
one core is the same for both programs: the one with the highest clock rate. On one core both programs return new arrays;
on all cores both write three images to memory that is ready.
"""
import json
import multiprocessing
import os
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parents[1] / "python"), str(here)]
import bismuth_pli as bismuth  # noqa: E402
import compare  # noqa: E402

THREADS = int(os.environ.get("BISMUTH_NUM_THREADS", os.cpu_count()))
work, shared, angles = {}, {}, []  # Filled before the processes start, so all of them have them.


def fastest():
    """The core with the highest clock rate; processors may have slow ones too."""
    rate = lambda c: Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")  # noqa: E731
    return max(os.sched_getaffinity(0), key=lambda c: int(rate(c).read_text()) if rate(c).exists() else 0)


def prepare(checkout, transmittance, retardation, direction):
    """The same measured pixels in the layout that each program wants."""
    warnings.filterwarnings("ignore")
    rofl, _, odf = compare.load(checkout)
    epa, images, orientation, affine = (compare.importlib.import_module("fastpli_analysis." + n) for n in ("epa", "images", "orientation", "affine_transformation"))
    t, r, d = (np.asarray(bismuth.read(p)[0], np.float32) for p in (transmittance, retardation, direction))
    found = bismuth.section(t, r)
    inclination, tissue = np.radians(found["inclination"]), found["mask"] > 0
    side = 1000 if THREADS == 1 else 2000
    middle = tuple(slice((s - side) // 2, (s + side) // 2) for s in t.shape)
    t, r, d, i, tissue = (np.ascontiguousarray(a[middle]) for a in (t, r, d, inclination, tissue))
    angles[:] = d, i
    rho, rng = np.pi * np.arange(9) / 9, np.random.default_rng(1)
    turned = np.stack([5000 * t * (1 + r * np.sin(2 * (a - d))) for a in rho]).astype(np.float32)
    turned += np.sqrt(3 * turned) * rng.standard_normal(turned.shape, np.float32)
    turned_last = np.ascontiguousarray(np.moveaxis(turned, 0, -1))
    setup = "9 angles, 3.9 deg"
    # Some pixels of tissue, measured with tilts; the birefringence is that of white matter.
    some = np.flatnonzero(tissue)[::300 if THREADS == 1 else 40]
    tilted = compare.measure(d.ravel()[some], i.ravel()[some], np.full(len(some), 0.6), setup, rng)
    tilted_last = np.ascontiguousarray(np.moveaxis(tilted, -1, 0)).astype(float)
    blocks = [a.reshape(side // 10, 10, side // 10, 10).swapaxes(1, 2).reshape(-1, 100) for a in (d, i)]
    small = r[:300, :300]
    matrix = np.array([[0.99, 0.08, 3.0], [-0.08, 0.99, 25.0], [0, 0, 1]])
    fit_theirs = lambda part: np.array([rofl.rofl(p, tilt_angle=compare.SETUPS[setup][1], gain=compare.GAIN)[:8] for p in tilted_last[part]], float)  # noqa: E731
    ready = None if THREADS == 1 else np.ones((3,) + d.shape, np.float32)
    # name: (pixels, Bismuth, fastPLI for a part of the first axis or None if it needs the whole, length of that axis, pixels fastPLI gets)
    return {
        "transmittance, direction, retardation": (d.size, lambda: bismuth.modalities(turned, out=ready), lambda p: epa.epa(turned_last[p]), side, d.size),
        "orientation colours, hue and black": (d.size, lambda: bismuth.colours(d, i, tissue), lambda p: images.fom_hsv_black(d[p], i[p], tissue[p]), side, d.size),
        "orientation colours, axes": (d.size, lambda: bismuth.colours(d, i, tissue, "rgb"), lambda p: images.fom_rgb(d[p], i[p], tissue[p]), side, d.size),
        "unit vectors": (d.size, lambda: bismuth.unit_vectors(d, i, out=ready), lambda p: images.unit_vectors(d[p], i[p]), side, d.size),
        "orientation histogram": (d.size, lambda: bismuth.histogram(d, i), lambda p: orientation.histogram(d[p], np.pi / 2 - i[p])[0], side, d.size),
        "fibre distributions, 100 pixels each": (d.size, lambda: bismuth.distributions(d[None], i[None], (1, 10, 10), 6), lambda p: odf.compute(blocks[0][p], blocks[1][p], bands=6), d.size // 100, d.size),
        "fibre from tilted measurements": (len(some), lambda: bismuth.fit(tilted, bismuth.five_tilts(compare.SETUPS[setup][1]), compare.GAIN), fit_theirs, len(some), None),
        "affine, nearest pixel": (d.size, lambda: bismuth.transform(r, matrix, "nearest"), lambda p: affine.apply(r, matrix, "nearest"), None, d.size),
        "affine, linear": (small.size, lambda: bismuth.transform(small, matrix, "linear"), lambda p: affine.apply(small, matrix, "linear"), None, small.size),
        "affine, cubic": (small.size, lambda: bismuth.transform(small, matrix, "cubic"), lambda p: affine.apply(small, matrix, "cubic"), None, small.size),
    }


def piece(job):
    name, part = job
    found = work[name][2](part)
    if name in shared:
        for out, own in zip(shared[name], found if isinstance(found, tuple) else (found,)):
            if own.shape != out.shape:  # Histograms of parts would still have to be added up; that is not counted.
                out[part] = own


def race():
    global work
    if THREADS == 1:
        os.sched_setaffinity(0, {fastest()})
    work = prepare(*sys.argv[1:5])
    if THREADS > 1:
        for name, (_, _, theirs, length, _) in work.items():
            if length:
                found = theirs(slice(0, 8))
                shared[name] = []
                for own in found if isinstance(found, tuple) else (found,):
                    shape = own.shape if "histogram" in name else (length, *own.shape[1:])
                    memory = multiprocessing.RawArray("b", int(np.prod(shape)) * own.itemsize)
                    shared[name].append(np.frombuffer(memory, own.dtype).reshape(shape))
    rows = {}
    with multiprocessing.get_context("fork").Pool(THREADS) if THREADS > 1 else open(os.devnull) as pool:
        for name, (pixels, mine, theirs, length, given) in work.items():
            alone = length is None or THREADS == 1
            parts = [(name, slice(k * length // (4 * THREADS), (k + 1) * length // (4 * THREADS))) for k in range(4 * THREADS)] if not alone else [(name, slice(0, length))]
            run = (lambda: piece(parts[0])) if alone else (lambda: pool.map(piece, parts, 1))
            count, times = given or length, ([], [])
            if alone and length:
                piece((name, slice(0, 2)))
            elif not alone:
                pool.map(piece, [(name, slice(0, 2))] * (8 * THREADS), 1)
            else:
                run()
            for turn in range(5):
                for out, f, n in ((times[0], mine, pixels), (times[1], run, count)):
                    if turn > 2 and sum(times[1]) * count > 5e9:
                        continue
                    start = time.perf_counter()
                    f()
                    out.append((time.perf_counter() - start) / n * 1e9)
            rows[name] = [statistics.median(t) for t in times] + [alone and THREADS > 1]
    print(json.dumps(rows))


def agreement():
    """How far the results are apart, and from the exact ones where these are known."""
    todo = prepare(*sys.argv[1:5])
    everything = slice(None)
    both = lambda name: (todo[name][1](), todo[name][2](everything))  # noqa: E731
    print("\nLargest difference between the two programs:")
    for a, b, name in zip(*both("transmittance, direction, retardation"), ("transmittance", "direction", "retardation")):
        gap = np.abs(a - b) if name != "direction" else np.minimum(np.abs(a - b), np.pi - np.abs(a - b))
        print(f"  {name}: {gap.max():.1e} of up to {np.abs(b).max():.4g}")
    for name in ("orientation colours, hue and black", "orientation colours, axes"):
        a, b = both(name)
        print(f"  {name}: {np.abs(a.astype(int) - b).max()} of 255, in {np.mean(a != b):.4%} of the values")
    a, b = both("unit vectors")
    print(f"  unit vectors: {max(np.abs(x - y).max() for x, y in zip(a, b)):.1e}")
    # In f32 fastPLI turns axes at exactly 0 degrees by half a circle, against its own rule, so here it gets f64.
    d, i = angles
    a = bismuth.histogram(d, i)
    b = compare.importlib.import_module("fastpli_analysis.orientation").histogram(d.astype(float), np.where(i >= np.float32(np.pi / 2), 0, np.pi / 2 - i.astype(float)))[0]
    print(f"  orientation histogram: {np.abs(a[0].astype(float) - b).sum() / 2:.0f} of {b.sum():.0f} axes in another bin")
    a, b = both("fibre distributions, 100 pixels each")
    print(f"  fibre distributions: {np.abs(a.reshape(b.shape) - b).max():.1e}")
    a, b = both("affine, nearest pixel")
    print(f"  affine, nearest pixel: {np.mean(a != b):.4%} of the pixels differ")
    affine = compare.importlib.import_module("fastpli_analysis.affine_transformation")
    y, x = np.mgrid[:200, :200].astype(float)
    wave = lambda y, x: np.sin(y / 4) * np.cos(x / 5)  # noqa: E731
    matrix = bismuth.affine_matrix([(0, 0), (0, 100), (100, 0)], [(5, -8), (13, 91), (104, -1)])
    back = np.linalg.inv(matrix)
    exact = wave(back[0, 0] * y + back[0, 1] * x + back[0, 2], back[1, 0] * y + back[1, 1] * x + back[1, 2])
    print("Error of moved images against the exact wave (root mean square):")
    for mode in ("linear", "cubic"):
        a, b = bismuth.transform(wave(y, x), matrix, mode), affine.apply(wave(y, x), matrix, mode)
        inside = np.isfinite(a) & np.isfinite(b)
        print(f"  {mode}: Bismuth {np.sqrt(np.mean((a - exact)[inside] ** 2)):.1e}, fastPLI {np.sqrt(np.mean((b - exact)[inside] ** 2)):.1e}")


if __name__ == "__main__":
    if "--race" in sys.argv:
        race()
    else:
        tables = [json.loads(subprocess.run([sys.executable, __file__, *sys.argv[1:5], "--race"], check=True, stdout=subprocess.PIPE, env={**os.environ, "BISMUTH_NUM_THREADS": str(t)}).stdout)
                  for t in (1, os.cpu_count())]
        print(f"{'nanoseconds per pixel':40}{'one core: Bismuth, fastPLI':>34}{'all cores: Bismuth, fastPLI':>36}")
        for name in tables[0]:
            print(f"{name:40}" + "".join(f"{a:12.2f}{b:12.1f}{b / a:8.0f} x" + ("* " if single else "  ") for a, b, single in (t[name] for t in tables)))
        print("* fastPLI's function needs the whole image and cannot be split; one core.")
        agreement()
