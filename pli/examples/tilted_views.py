"""Fibre directions from one flat and four tilted views.

    python tilted_views.py
        shows what the method does on a small piece of simulated tissue, where the true fibres are known

    python tilted_views.py flat.h5 to0.h5 to90.h5 to180.h5 to270.h5
        analyses your own images: the flat view, then those tilted towards 0, 90, 180 and 270 degrees

Every file holds the images of all filter angles, evenly spread over 180 degrees and already corrected for the brightness
of lamp and camera, as [filter angle, rows, columns] or [rows, columns, filter angle]. HDF5, NIfTI and .npy files work, and
TIFF with tifffile installed. The results are HDF5 files and a picture, fibres.png. Read them with bismuth_pli.read, or with
h5py after `import hdf5plugin`.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

here = Path(__file__).resolve().parent
try:
    import bismuth_pli as pli
except ImportError:  # not installed: take the one beside this file
    sys.path.insert(0, str(here.parent / "python"))
    import bismuth_pli as pli


def analyse(images, tilt, gain, down=False, radius=7):
    """The whole method. images: [view, filter angle, rows, columns]. Returns the fibres and the aligned images."""
    tilts = pli.five_tilts(np.radians(tilt))
    aligned, _, error = pli.align(images, down=down)                        # 1. bring the views together
    print(f"views aligned to about {error:.2f} pixels")
    corrected = pli.upright(aligned, tilts, gain, down=down)                # 2. take out the sideways way of slanted light
    if radius == 0:
        return pli.fit(corrected, tilts, gain), aligned
    return pli.fit_shared(corrected, tilts, gain, radius=radius), aligned   # 3. find the fibres with help from the neighbours


def load(names):
    """The images of all files, [view, filter angle, rows, columns], and what the first one says about itself."""
    images, about = zip(*(pli.read(name) for name in names))
    if any(i.ndim != 3 or i.shape != images[0].shape for i in images):
        sys.exit("every file must hold the images of all filter angles, in the same size; found " + ", ".join(str(i.shape) for i in images))
    images = np.stack(images).astype(np.float32)
    if images.shape[3] < min(images.shape[1:3]):  # the filter angles come last
        images = np.moveaxis(images, 3, 1)
    print("%d filter angles, %d rows, %d columns" % images.shape[1:])
    return images, about[0]


def camera_gain(flat):
    """The variance of the camera signal divided by its mean, from what the flat view scatters around its sine curves."""
    if len(flat) < 4:  # a sine curve passes through any three points
        sys.exit("the camera gain cannot be measured from three filter angles: give it with --gain")
    angles = 2 * np.pi * np.arange(len(flat)) / len(flat)
    waves = [np.tensordot(wave(angles), flat, 1) * 2 / len(flat) for wave in (np.cos, np.sin)]
    curve = flat.mean(0) + sum(wave(angles)[:, None, None] * part for wave, part in zip((np.cos, np.sin), waves))
    return float(((flat - curve) ** 2).sum() / (len(flat) - 3) / flat.mean(0).sum())


def check(aligned, tilt, gain, down):
    """Tells if the images speak against the order of the views or the direction of the rows."""
    rows, columns = (slice(max(0, n // 2 - 256), n // 2 + 256) for n in aligned.shape[2:])
    part, tilts = aligned[:, :, rows, columns], pli.five_tilts(np.radians(tilt))

    def misfit(images, order=(1, 2, 3, 4)):
        return np.nanmean(pli.fit(images, [tilts[0]] + [tilts[i] for i in order], gain)["deviation"])

    found = {order: misfit(part, order) for order in ((1, 2, 3, 4), (2, 3, 4, 1), (1, 4, 3, 2), (2, 1, 4, 3))}
    best = min(found, key=found.get)
    if best != (1, 2, 3, 4):
        print("WARNING: the views fit better as tilts towards", ", ".join(f"{90 * (i - 1)}" for i in best), "degrees. Is their order right?")
    elif misfit(pli.upright(part, tilts, gain, down=not down)) < misfit(pli.upright(part, tilts, gain, down=down)):
        print("WARNING: the images fit better", "without --down" if down else "with --down: do 90 degrees point up in them?")


def picture(path, down, *panels):
    """Every panel is a name, a direction and an inclination in radians. 90 degrees point up in it."""
    figure, axes = plt.subplots(1, len(panels) + 1, figsize=(4 * len(panels) + 2, 4.4), width_ratios=[4] * len(panels) + [1.8], layout="constrained")
    for place, (name, direction, inclination) in zip(axes, panels):
        place.imshow(pli.colours(direction, inclination, np.isfinite(inclination)), origin="upper" if down else "lower", interpolation="nearest")
        place.set_title(name, fontsize=16)
        place.axis("off")
    axes[-1].imshow(pli.colour_sphere(256).swapaxes(0, 1), origin="lower")
    axes[-1].set_title("colour: direction\ndark: steep", fontsize=13)
    axes[-1].axis("off")
    figure.get_layout_engine().set(h_pad=0.12)
    figure.savefig(path, dpi=110)


def demonstration(folder):
    sys.path.insert(0, str(here.parent / "comparisons"))
    from slant import TILT, simulated
    from compare import angle, axis
    print("simulating a piece of tissue ...")
    images, truth, sure = simulated(400, seed=1)
    gain = camera_gain(images[0])
    fibres, aligned = analyse(images, np.degrees(TILT), gain)
    check(aligned, np.degrees(TILT), gain, False)
    alone = pli.fit(aligned, pli.five_tilts(TILT), gain)
    names = []
    for name, found in (("each pixel alone", alone), ("bismuth-pli", fibres)):
        off = np.nanmean(angle(axis(found["direction"], found["inclination"]), truth)[sure])
        names.append(f"{name}: {off:.1f}° off")
        print(names[-1], "on average")
    direction, inclination = np.arctan2(truth[..., 1], truth[..., 0]), np.arcsin(np.clip(truth[..., 2], -1, 1))
    picture(folder / "fibres.png", False, ("true fibres (simulated)", np.float32(direction % np.pi), np.float32(np.abs(inclination))),
            (names[0], alone["direction"], alone["inclination"]), (names[1], fibres["direction"], fibres["inclination"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views", nargs="*", help="five files: the flat view and those tilted towards 0, 90, 180 and 270 degrees")
    parser.add_argument("--tilt", type=float, default=3.9, help="tilt inside the tissue in degrees (default: %(default)s, the LMP-3D)")
    parser.add_argument("--gain", type=float, help="variance of the camera signal divided by its mean (default: measured in the flat view)")
    parser.add_argument("--down", action="store_true", help="90 degrees point up in the image, so that rows run towards 270 degrees")
    parser.add_argument("--radius", type=int, default=7, help="use neighbours up to this many pixels away; 3 is safer for thin fibre sheets, 0 fits every pixel alone (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, default=Path("fibres"), help="folder for the results (default: %(default)s)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.views:
        demonstration(args.output)
    elif len(args.views) != 5:
        parser.error("five files needed, the flat view first")
    else:
        images, about = load(args.views)
        gain = args.gain or camera_gain(images[0])
        print(f"camera gain {gain:.2f}")
        fibres, aligned = analyse(images, args.tilt, gain, args.down, args.radius)
        check(aligned, args.tilt, gain, args.down)
        for name in ("direction", "inclination", "inclination_error"):
            pli.write(args.output / f"{name}.h5", np.degrees(fibres[name]), {**about, "image_modality": name})
        pli.write(args.output / "thickness.h5", fibres["thickness"], {**about, "image_modality": "relative thickness"})
        picture(args.output / "fibres.png", args.down, ("fibre direction", fibres["direction"], fibres["inclination"]))
    print("results are in", args.output.resolve())


if __name__ == "__main__":
    main()
