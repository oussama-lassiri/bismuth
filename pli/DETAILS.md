# bismuth-pli in detail

The [front page](README.md) shows how to install and use it. This page lists what is in it, how it handles files and large sections, and where its limits are.

## What is in it

bismuth-pli computes nerve fibre orientations and tissue maps from 3D polarized light imaging (3D-PLI) of brain sections, with the published methods of the Fibre Architecture group at Forschungszentrum Jülich. It runs on the processor alone and needs nothing but [Bismuth](../README.md), which gives it its threads. In Rust the package is `bismuth_pli`:

- `section::analyse` does the work of the group's PLImig on a whole section: it separates background, gray and white matter, and computes the probability of strong myelination, the inclination, and maps of saturated and fibreless pixels. It takes masks from other programs. `section::strips` does the same for sections that are larger than the memory, and `section::region` computes any part of a section again.
- `tilt::fit` finds direction, inclination, relative thickness and their errors for every pixel from a flat and several tilted measurements. It minimizes the same error as the group's ROFL method.
- `shared::fit_shared` learns direction and slope from the neighbours one after the other, so that neighbours with other directions still help with the slope. It gave the smallest errors in our tests on simulated tissue.
- `tilt::fit_together` fits a pixel together with those neighbours that show the same fibre. It is `fit` with a radius in Python.
- `align::align` brings the tilted views together with the flat one, to a few hundredths of a pixel. It searches less far in small images: from views up to about 5 pixels off below 192 rows or columns, 8 pixels from 192 on and 10 from 384 on, on textured test images with whole-pixel shifts. Further off it can fail, and the error it states can then be far too small, down to 0.06 pixels for a miss of 0.6. Python warns above a quarter of a pixel; pass `start` matrices for views that lie further apart.
- `slant::upright` takes the sideways way of slanted light out of the views. Without that, a fit reads it as inclination.
- `odf::distributions` describes how the fibres in a block of pixels are spread, in spherical harmonics.
- `threshold` separates strongly from weakly myelinated tissue with bootstrapped thresholds, as PLImig does.
- `maps` computes transmittance, direction and retardation from the rotating filter, orientation colours, unit vectors and histograms, and moves images with an affine matrix. The conventions are those of fastPLI.
- `filter::median` is the exact median in a circle, for the whole image or within each tissue class.

The same from Python, after `pip install .` in this folder. Without pip, build the library with `cargo build --release` and put the folder `python` on Python's path.

```python
import numpy as np, bismuth_pli as pli

tilts = pli.five_tilts(np.radians(3.9))          # angle inside the tissue
images, moves, error = pli.align(images)         # images: [tilt, filter angle, rows, columns]; error in pixels
images = pli.upright(images, tilts, gain=1.6)    # gain: variance of the camera signal divided by its mean
fibre = pli.fit_shared(images, tilts, gain=1.6)  # with help from the neighbours; pli.fit takes each pixel alone
fibre["inclination"], fibre["inclination_error"]

section = pli.section(transmittance, retardation) # transmittance: relative to the light without tissue
section["mask"], section["probability"], section["inclination"]
```

## The program for whole sections

`bismuth_pli` also runs as a program with the options and output files of PLImigPipeline:

```sh
python -m bismuth_pli --itra NTransmittance.h5 --iret Retardation.h5 -o results
```

It reads and writes the HDF5 files that the group uses today: Blosc compression in chunks of 2048 × 2048 pixels, smaller levels for display, and a JSON file with the attributes beside each image. Values are divided by their `normalization_value`. Older files with the attributes inside still work, and so do NIfTI, TIFF and NumPy images as input. Four of the group's own readers open the results: the napari viewer, the landmark tool, the image server and h5rawpy. No file from the microscopes was at hand; the layout comes from the group's public code. Install `h5py` and `hdf5plugin`. Without `hdf5plugin` the results are not compressed, and compressed files cannot be read, not even by h5py.

## Sections larger than the memory

The program computes a section that does not fit strip by strip, with the same bits in every file. `--memory GB` sets the limit. Without it, the limit on Linux is three quarters of the memory that is free, so give it where a job may use only a part of the machine. On other systems there is no limit without `--memory`: the whole section is computed at once. A section of 17063 × 22190 pixels then takes 22 seconds and 2.5 GB instead of 12 seconds and 10.5 GB, from the compressed files to the results. A section of the full size of an LMP-3D scan, 118,697 × 85,055 or 10 billion pixels, would need about 280 GB at once. In strips it took 6.7 GB and 8 minutes on 8 threads, without files: we enlarged a measured section to this size, as we have none that large. In Python this is `pli.strips`, which takes names of files or anything that can be sliced, such as datasets of h5py:

```python
levels = pli.strips("Transmittance.h5", "Retardation.h5", save=lambda first, end, images: ...)
```

## Masks from another program

PLImig's rules expect tissue on clean glass. Pass a mask with `--mask` or `section(..., mask=...)` where there are labels, nail polish or damage, or where a neural network has already told gray from white matter. In the mask, 0 leaves a pixel out, 100 is gray and 200 white matter as in PLImig, and any other value is tissue whose kind is still looked for. Check these codes: some programs swap 100 and 200. What lies outside has no influence on the tissue. With a drawn label and rim on 11 and 13% of two measured sections, 4 and 24% of the tissue got the wrong kind without a mask, and none changed with one. Where the mask gives the kind, the myelin map is 0 or 1, without the smooth transition between them.

## Any part, when it is needed

The levels need the whole section once, in memory or in strips. After that `region` computes any part from these 16 numbers, with the same bits as the whole, and reads only this part of the files. So the images need not be stored:

```python
whole = pli.section(transmittance, retardation)
json.dump(whole["levels"], open("levels.json", "w"))
part = pli.region("Transmittance.h5", "Retardation.h5", whole["levels"], rows=(1000, 1512), columns=(2000, 2512))
```

The program saves the levels with its results, so the name of a result file works in their place.

## Files

In Python, `pli.read` and `pli.write` handle files for any image:

```python
images, about = pli.read("raw.h5")               # [filter angle, rows, columns] if there are several angles
transmittance, direction, retardation = pli.modalities(images)
pli.write("direction.h5", np.degrees(direction), {**about, "image_modality": "direction"})
```

## Speed

On two measured brain sections of 17 million pixels, PLImig needs 8.8 and 9.1 seconds with a GeForce RTX 5080. Bismuth needs 0.12 and 0.16 seconds on the processor alone, or 1.1 and 1.4 on one thread. Against ten of fastPLI's analysis functions it is 2 to 2,000 times faster. fastPLI's tilted fit is the group's public code; its own sections run through a program for graphics cards that we could not race. [The comparison](comparisons/README.md) has all numbers and conditions, and says where results differ: PLImig's median filter is not exact, which moves the borders between glass, gray and white matter in some sections.

The full analysis of tilted views takes 5.4 seconds for one tile of 2048 × 2048 pixels, with five views, nine filter angles and 4 cores:

| Step | 4 cores, whole tile | 1 core, per million pixels |
|---|---:|---:|
| `align` | 1.3 s | 0.9 s |
| `upright` | 2.0 s | 1.0 s |
| `fit_shared` | 2.1 s | 1.7 s |
| for comparison: `fit`, each pixel alone | 1.1 s | 0.8 s |
| for comparison: `fit` with `radius=5` | 7.3 s | 6.2 s |

These are medians of three runs (five on one core) on simulated tissue, with the images already in memory. The tile was put together from copies of a piece of 512 × 512 pixels, and the times on one core were measured on that piece. The whole test took 3.7 GB of memory for the tile.

## Tilted views, pixel by pixel

At 3.9 degrees, light moves sideways by two pixels of the LMP-3D while it crosses a section. D. Schmitz names such shifts as the likely reason why the tilted fit gives plausible bundles but unreliable single pixels. In six simulated tissues with the noise of a measured section, `align`, `upright` and `fit_shared` together lower the mean error of the fibre axis from 11.8 degrees, for the published way as we rebuilt it, to 2.7. Most of that comes from using neighbours: a plain average over 9 × 9 pixels reaches 4.3, and 3.8 after `align` and `upright`. The difference is largest in weak tissue that changes from pixel to pixel: 8.4 degrees, against 19 for that average.

A pixel shows the direction of its fibres well and their slope badly, because a tilt of 3.9 degrees changes its signal little. In real tissue the direction changes from pixel to pixel, so few neighbours show the same fibre. `fit_shared` therefore learns the two one after the other. It first takes the direction from the pixel and similar neighbours, then finds the slope that suits the pixel's views, and then learns this slope from the neighbours whatever their direction is. A neighbour counts less the noisier it is and the more it differs. The noise that neighbours have in common is measured from the images.

[The comparison](comparisons/README.md#slanted-light) has the conditions and the limits. We found no measured views with tilts, so this still has to be shown on real ones.

## What is tested, and known limits

`section`, `maps` and `filter` are tested on measured sections, the tilted fits, `align` and `upright` on simulated measurements only. The error bars of `fit` were within 3% of the real scatter in even tissue at 25 degrees, for single pixels and with neighbours. They are too small in these cases: by 40% for steep fibres in very weak tissue (thickness 0.08, 60 degrees), by up to a third after `upright`, by a quarter to 70% with a radius of 5 where neighbours differ by about a degree at random, and to less than half where neighbours have noise in common, as in resampled images.

Those of `fit_shared` allow for that. Two error bars of the inclination should cover 95% of the pixels: they cover 97 to 100% in simulated bundles and 67 to 92% in tissue made from measured sections, where `fit` with a radius of 5 covers 26 to 52%. In perfectly even tissue they are two to four times too large. Above 80 degrees they mean little, because there it is hard to tell which end of a fibre points up. At 80 degrees in very weak tissue (thickness 0.1) with strong noise, `fit` with a radius of 5 is off by 3 degrees and `fit_shared` by 5; with the noise of a measured section it is 8 against 4.

Neighbours leave the edges of wide fibre bundles sharp, but sheets of fibres thinner than about five pixels can vanish in weak tissue if only their slope differs, and the error bars do not always warn. The comparison shows when. `radius=3` is safer for them than 7, and `pli.fit` shows each pixel alone. The transmittance threshold follows PLImig's rule, which depends on the darkest pixel, so compare only images with the same smallest value.

## Test it

```sh
cargo test
python3 tests/python.py    # after the release build; needs numpy; with h5py and hdf5plugin it tests the files too
python3 tests/example.py   # the example; needs scipy and matplotlib
```
