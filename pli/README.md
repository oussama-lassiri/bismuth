# bismuth-pli

Computes nerve fibre orientations and tissue maps from 3D polarized light imaging (3D-PLI) of brain sections, with the published methods of the Fibre Architecture group at Forschungszentrum Jülich. It runs on the processor alone and needs nothing but [Bismuth](../README.md), which gives it its threads. In Rust the package is `bismuth_pli`:

- `section::analyse` does the work of the group's PLImig on a whole section: it separates background, gray and white matter, and computes the probability of strong myelination, the inclination, and maps of saturated and fibreless pixels. It takes masks from other programs. `section::strips` does the same for sections that are larger than the memory, and `section::region` computes any part of a section again.
- `tilt::fit` finds direction, inclination, relative thickness and their errors for every pixel from a flat and several tilted measurements. It minimizes the same error as the group's ROFL method.
- `tilt::fit_together` fits a pixel together with those neighbours that show the same fibre.
- `align::align` brings the tilted views together with the flat one, to a few hundredths of a pixel.
- `slant::upright` takes the sideways way of slanted light out of the views. Without that, a fit reads it as inclination.
- `odf::distributions` describes how the fibres in a block of pixels are spread, in spherical harmonics.
- `threshold` separates strongly from weakly myelinated tissue with bootstrapped thresholds, as PLImig does.
- `maps` computes transmittance, direction and retardation from the rotating filter, orientation colours, unit vectors and histograms, and moves images with an affine matrix. The conventions are those of fastPLI.
- `filter::median` is the exact median in a circle, for the whole image or within each tissue class.

Use them from Python:

```sh
cargo build --release --manifest-path pli/Cargo.toml
```

```python
import numpy as np, bismuth_pli as pli          # pli/python/bismuth_pli.py

tilts = pli.five_tilts(np.radians(3.9))          # angle inside the tissue
images, moves, error = pli.align(images)         # images: [tilt, filter angle, rows, columns]; error in pixels
images = pli.upright(images, tilts, gain=1.6)    # gain: variance of the camera signal divided by its mean
fibre = pli.fit(images, tilts, gain=1.6, radius=5)
fibre["inclination"], fibre["inclination_error"]

section = pli.section(transmittance, retardation) # transmittance: relative to the light without tissue
section["mask"], section["probability"], section["inclination"]
```

`pli/python/bismuth_pli.py` also runs as a program with the options and output files of PLImigPipeline:

```sh
python pli/python/bismuth_pli.py --itra NTransmittance.h5 --iret Retardation.h5 -o results
```

It reads and writes the HDF5 files that the group uses today: Blosc compression in chunks of 2048 × 2048 pixels, smaller levels for display, and a JSON file with the attributes beside each image. Values are divided by their `normalization_value`. Older files with the attributes inside still work, and so do NIfTI, TIFF and NumPy images as input. Four of the group's own readers open the results: the napari viewer, the landmark tool, the image server and h5rawpy. No file from the microscopes was at hand; the layout comes from the group's public code. Install `h5py` and `hdf5plugin`. Without `hdf5plugin` the results are not compressed, and compressed files cannot be read, not even by h5py.

**Sections larger than the memory.** The program computes a section that does not fit strip by strip, with the same bits in every file. `--memory GB` sets the limit; without it, it is three quarters of the memory that is free, so give it where a job may use only a part of the machine. A section of 17063 × 22190 pixels then takes 22 seconds and 2.5 GB instead of 12 seconds and 10.5 GB, from the compressed files to the results. A section of the full size of an LMP-3D scan, 118,697 × 85,055 or 10 billion pixels, would need about 280 GB at once. In strips it took 6.7 GB and 8 minutes on 8 threads, without files: we enlarged a measured section to this size, as we have none that large. In Python this is `pli.strips`, which takes names of files or anything that can be sliced, such as datasets of h5py:

```python
levels = pli.strips("Transmittance.h5", "Retardation.h5", save=lambda first, end, images: ...)
```

**Masks from another program.** PLImig's rules expect tissue on clean glass. Pass a mask with `--mask` or `section(..., mask=...)` where there are labels, nail polish or damage, or where a neural network has already told gray from white matter. In the mask, 0 leaves a pixel out, 100 is gray and 200 white matter as in PLImig, and any other value is tissue whose kind is still looked for. Check these codes: some programs swap 100 and 200. What lies outside has no influence on the tissue. With a drawn label and rim on 11 and 13% of two measured sections, 4 and 24% of the tissue got the wrong kind without a mask, and none changed with one. Where the mask gives the kind, the myelin map is 0 or 1, without the smooth transition between them.

**Any part, when it is needed.** The levels need the whole section once, in memory or in strips. After that `region` computes any part from these 16 numbers, with the same bits as the whole, and reads only this part of the files. So the images need not be stored:

```python
whole = pli.section(transmittance, retardation)
json.dump(whole["levels"], open("levels.json", "w"))
part = pli.region("Transmittance.h5", "Retardation.h5", whole["levels"], rows=(1000, 1512), columns=(2000, 2512))
```

The program saves the levels with its results, so the name of a result file works in their place.

In Python, `pli.read` and `pli.write` handle files for any image:

```python
images, about = pli.read("raw.h5")               # [filter angle, rows, columns] if there are several angles
transmittance, direction, retardation = pli.modalities(images)
pli.write("direction.h5", np.degrees(direction), {**about, "image_modality": "direction"})
```

On two measured brain sections of 17 million pixels, PLImig needs 8.8 and 9.1 seconds with a GeForce RTX 5080. Bismuth needs 0.12 and 0.16 seconds on the processor alone, or 1.1 and 1.4 on one thread. Against ten of fastPLI's analysis functions it is 2 to 2,000 times faster. fastPLI's tilted fit is the group's public code; its own sections run through a program for graphics cards that we could not race. [The comparison](comparisons/README.md) has all numbers and conditions, and says where results differ: PLImig's median filter is not exact, which moves the borders between glass, gray and white matter in some sections.

**Tilted views, pixel by pixel.** At 3.9 degrees, light moves sideways by two pixels of the LMP-3D while it crosses a section. The group names this as the reason why its tilted fit is plausible for whole bundles but not for single pixels. `align`, `upright` and neighbours together lower the mean error of the fibre axis in six simulated tissues from 17.5 degrees, for the published way as we rebuilt it, to 3.8. Most of that comes from using neighbours: averaging 9 × 9 pixels of perfectly aligned views reaches 4.1. What averaging cannot do is tissue that changes from pixel to pixel, and there the shift is what counts. Without `upright` the error is 3.4 degrees in strong and 20 in weak uneven tissue, with it 2.3 and 11. [The comparison](comparisons/README.md#slanted-light) has the conditions, simpler methods and the limits. No measured views with tilts were available, so this still has to be shown on real ones.

`section`, `maps` and `filter` are tested on measured sections, the tilted fit, `align` and `upright` on simulated measurements only. The error bars of a single pixel are within 3% of the real scatter where the model holds. With neighbours (`radius` of 1 or more) they were 4 to 9% too small in our tests with equal fibres, and up to 35% where fibres differ by about a degree. After `upright` the real scatter was up to 1.5 times the bar in strong, even tissue. These are examples, not bounds. Neighbours leave the edges of wide fibre bundles sharp, but sheets of fibres thinner than about five pixels can vanish if only their slope differs. The table in the comparison shows when; `radius=0` shows each pixel alone. The transmittance threshold follows PLImig's rule, which depends on the darkest pixel, so compare only images with the same smallest value.

## Test it

```sh
cargo test --manifest-path pli/Cargo.toml
python3 pli/tests/python.py    # after the release build; needs numpy; with h5py and hdf5plugin it tests the files too
```
