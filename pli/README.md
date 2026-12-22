# bismuth-pli

bismuth-pli turns 3D polarized light images (3D-PLI) of brain sections into maps of nerve fibres: which way they run in every pixel, and how steeply. It builds on the published methods of the Fibre Architecture group at Forschungszentrum Jülich. It is free, runs on an ordinary computer and needs no graphics card.

![Three maps of the same tissue: the true fibres, a noisy map with each pixel analysed alone, and a clean map from bismuth-pli](images/tilted-views.jpg)

*Simulated tissue, where the true fibres are known. Middle: one flat and four tilted views, aligned, with each pixel analysed alone. Right: bismuth-pli with the same images. The numbers are the mean error.*

## What it does

- **Tilted views:** finds the direction and slope of the fibres from one flat and four tilted views. It brings the views together, corrects the sideways shift of light that crosses the section at an angle, and lets each pixel learn from its neighbours. Neighbours whose fibres run in another direction still help with the slope.
- **Whole sections:** separates gray matter, white matter and background, and maps myelin and slope from flat images, by the rules of the group's program PLImig. Sections that are larger than the memory work too.
- **Tools:** colour maps, histograms, filters and orientation distributions, by the conventions of fastPLI.

## Install

You need Python 3.9 or newer and [Rust](https://rustup.rs) 1.88 or newer.

```sh
git clone https://github.com/oussama-lassiri/bismuth
cd bismuth/pli
python3 -m venv .venv && source .venv/bin/activate    # an environment of its own
pip install ".[examples]"
```

This takes about a minute. We test it on Linux. It also compiles for macOS and Windows, but we have not run it there.

## Try it

```sh
python examples/tilted_views.py
```

This simulates a small piece of tissue, analyses it in a few seconds and saves the picture above as `fibres/fibres.png`.

## Use your own tilted views

Give the same program five files, the flat view first:

```sh
python examples/tilted_views.py flat.h5 to0.h5 to90.h5 to180.h5 to270.h5 --tilt 3.9
```

| What | How it should be |
|---|---|
| Files | HDF5, NIfTI or `.npy`; TIFF after `pip install tifffile` |
| Content | the images of all filter angles, evenly spread over 180°, at least 128 × 128 pixels |
| Brightness | corrected for lamp and camera, not yet aligned |
| Order | flat, then tilted towards 0°, 90°, 180° and 270° |
| `--tilt` | the angle inside the tissue, 3.9° for the LMP-3D |
| `--down` | add it if 90° points up in your images |

The folder `fibres` then holds the direction, the slope (inclination), its error and the relative thickness as HDF5 files, and a picture. The program warns you if the images suggest another order of the views or the other setting of `--down`. It cannot tell whether 0° and 180° *and* 90° and 270° are both swapped: all slopes then have the wrong sign.

In Python it is three steps:

```python
import numpy as np
import bismuth_pli as pli

# images: an array [view, filter angle, rows, columns]
# gain: the variance of the camera signal divided by its mean
tilts = pli.five_tilts(np.radians(3.9))
images, moves, error = pli.align(images)
images = pli.upright(images, tilts, gain=1.6)
fibres = pli.fit_shared(images, tilts, gain=1.6)

fibres["direction"], fibres["inclination"], fibres["inclination_error"]  # in radians
```

## Analyse a whole flat section

```sh
python -m bismuth_pli --itra NTransmittance.h5 --iret Retardation.h5 -o results
```

`NTransmittance.h5` is the transmittance divided by that of the empty slide. The program takes the options of PLImigPipeline and writes the same kinds of files: the mask, the myelin map and the inclination. `python -m bismuth_pli --help` lists the options.

## How accurate is it?

Mean error of the fibre direction in space, on six simulated tissues. We took two kinds of camera noise: what we found on the glass beside a measured section, and the stronger noise that D. Schmitz measured on a prototype of the LMP-3D.

| Method | Noise of a section | Stronger noise |
|---|---:|---:|
| Published method, each pixel alone, as we rebuilt it from the theses | 11.8° | 17.5° |
| Average over 9 × 9 pixels, after our alignment and correction | 3.8° | 3.6° |
| bismuth-pli | **2.7°** | **2.6°** |

Please keep in mind:

- **Tilted views are only simulated so far,** partly from measured sections. We found no public ones. If you have some, we would love to test it on them.
- **We could not compare with the group's current program** for tilted views, because it is not public. It may do better than our copy of the published method.
- **Thin sheets of fibres are a weak point in weak tissue.** Sheets under about 5 pixels that differ from their surroundings only in slope can get the wrong slope. `--radius 3` is safer for them.
- **The error bars are estimates.** In tissue made from measured sections they are somewhat too small, in very even tissue up to four times too large.

## Read more

- [Details](DETAILS.md): all functions, file formats, masks, large sections, speed and known limits
- [Comparisons](comparisons/README.md): every test against PLImig, fastPLI and the published methods, with its conditions
- [Example](examples/tilted_views.py): the program used above

Questions and problems are welcome as a [GitHub issue](https://github.com/oussama-lassiri/bismuth/issues).

MIT licence. Parts follow PLImig, whose licence is [here](LICENSE-PLImig.txt). bismuth-pli is an independent project and is not affiliated with Forschungszentrum Jülich.
