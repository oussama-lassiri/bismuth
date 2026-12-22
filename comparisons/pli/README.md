# 3D-PLI analysis against PLImig and fastPLI

The Fibre Architecture group at Forschungszentrum Jülich publishes two programs for 3D polarized light imaging. [PLImig](https://github.com/3d-pli/PLImig) turns a section's transmittance and retardation into masks, a myelin map and the inclination, on a graphics card. [fastPLI](https://github.com/3d-pli/fastpli) has tools for orientations and tilted measurements. Both ran here as published, on measured brain sections. Bismuth uses the processor only.

## Whole sections against PLImig

Seconds from the two images in memory to all results. Lower is better.

| Section | Pixels | PLImig, RTX 5080 and 32 threads | Bismuth, 32 threads | Bismuth, 1 thread |
|---|---:|---:|---:|---:|
| human | 4716 × 3498 | 8.81 | 0.117 (75 times faster) | 1.10 (8 times) |
| vervet | 4717 × 3702 | 9.05 | 0.159 (57 times) | 1.40 (6 times) |
| vervet, coarser copy of a larger section | 8532 × 11095 | 59.4 | 0.76 (78 times) | |

The last one takes PLImig 14.2 GB of memory and Bismuth 2.6 GB. At 17063 × 22190 pixels Bismuth takes 3.2 seconds and 10.2 GB. PLImig was stopped there when it reached the 30 GB it was allowed.

The complete programs, from the input files to the written results:

| Section | PLImigPipeline | without its sleeps | `bismuth_pli.py` | 1 thread |
|---|---:|---:|---:|---:|
| human | 12.31 | 9.22 | 0.37 (25 times faster than without sleeps) | 1.86 (5 times) |
| vervet | 12.59 | 9.63 | 0.43 (22 times) | 2.15 (4 times) |

PLImigPipeline sleeps for a second whenever it opens a file to write. The second column leaves these sleeps out.

## Are the results the same?

Not quite, and the reason is known. PLImig's median filter stops sorting before the last pass, so what it returns is often a neighbour of the median. Bismuth's median is exact. The thresholds are then found in slightly different images.

- Given PLImig's own medians and background level, which needs a copy of the library changed for this test, Bismuth finds the same masks on 13 sections, to within 0.0002% of the pixels, and the same transmittance and retardation thresholds to 0.002%.
- Each program with its own median: the masks differ in 0.15% of the pixels for the vervet section, 0.39% for the human one and 5.4% for the larger one. On eight of ten further images it is below 5%, on two it is 5.5% and 7.1%. In most sections these pixels lie at the border between glass and tissue. In the larger one most lie between gray and white matter, because the rule for the transmittance threshold reacts strongly to small changes: it gives 0.250 with exact medians and 0.303 with PLImig's.
- The myelin map differs by 0.001 to 0.037 on average, depending on the section. The inclination follows the masks. Half of the tissue pixels differ by less than 0.4 degrees, but a pixel that changes sides can jump by tens of degrees, and gray matter alone differs more: by 1.5 degrees in the human section.
- To come closer to an earlier PLImig analysis, pass its thresholds: `--tthres`, `--rthres`, `--tref` and `--tback`. That lowers the difference from 5.4% to 1.9% for the larger section and from 7.1% to 6.0% for the worst image. The rest comes from the medians of single pixels.
- PLImig draws its random samples anew in every run, so its myelin map changes from run to run. Bismuth returns the same bits every time, for every number of threads.
- In the map of saturated pixels PLImig leaves all other pixels unset, so its file holds whatever was in memory there, 255 in 38% of the human section. Bismuth writes 0.
- If the retardation histogram has no distinct peak, PLImig searches all of it or nothing, depending on a rounding error. Bismuth always searches all of it. One of the 13 sections is such a case.

## Tools against fastPLI

Nanoseconds per pixel. Lower is better. fastPLI's functions use one core. For all cores, its work was split over 32 processes that write to shared memory.

| Tool | Bismuth, 1 core | fastPLI, 1 core | | Bismuth, 32 threads | fastPLI, 32 processes | |
|---|---:|---:|---:|---:|---:|---:|
| Transmittance, direction, retardation | 7.6 | 69.6 | 9× | 1.1 | 5.7 | 5× |
| Orientation colours, hue and black | 7.7 | 585 | 76× | 0.82 | 68.1 | 83× |
| Orientation colours, axes | 3.7 | 1,339 | 366× | 0.65 | 130 | 201× |
| Unit vectors | 0.97 | 4.3 | 4× | 0.60 | 1.0 | 2× |
| Orientation histogram | 8.5 | 316 | 37× | 0.93 | 21.6 | 23× |
| Fibre distributions | 10.4 | 208 | 20× | 1.3 | 15.0 | 12× |
| Fibre from tilted measurements | 633 | 240,350 | 380× | 58.2 | 23,073 | 396× |
| Affine, nearest pixel | 4.5 | 116 | 26× | 0.50 | 116, one core | 231× |
| Affine, linear | 9.2 | 7,895 | 858× | 4.2 | 8,232, one core | 1,980× |
| Affine, cubic | 16.8 | 8,182 | 487× | 4.9 | 8,615, one core | 1,776× |

fastPLI's affine transformation needs the whole image and cannot be split. The linear and cubic ones ran on 300 × 300 pixels, where starting the threads takes a good part of Bismuth's time.

The results agree to rounding: vectors to 2e-7, distributions to 6e-8, colours to 1 of 255, histograms and nearest pixels exactly. Moved images are slightly closer to the exact ones than fastPLI's. [The log](results-20261222.txt) has all numbers.

These ten are the analysis functions that compute results from images. Bismuth does not have fastPLI's simulator, its fibre models and their orientations, its functions that move angles into another range, its plots, or its export of distributions for MRtrix. Of PLImig's programs it has PLImigPipeline. It cannot take a mask or the levels for the inclination from outside, as CalcIncl can.

## Conditions

- 22 December 2026, Intel i9-14900KF (8 performance and 16 efficiency cores), 62 GB of memory, GeForce RTX 5080.
- The programs took turns, five rounds for the first two sections; the tables show medians. A run in which other programs used more than two cores was repeated; this happened four times. For the larger section (two PLImig runs, fifteen of Bismuth) and for fastPLI, others used two to three cores.
- In memory, PLImig's first pass, which also starts the graphics card, does not count, except for the larger section.
- PLImig `db4075d` with its own release flags, compiled for this processor and card. Newer CUDA versions needed five more `#include` lines. fastPLI `39cb21a` with numba.
- The tilted measurements are simulated from the measured orientations. No public measurements with tilts were found. Everything else is measured data; the colours, vectors, histogram and distributions use the inclination that Bismuth found.
- The transmittance was divided by the light level of the glass slide, for both programs. The larger section is the third resolution level of `section-0559`, with the transmittance divided by 227 and the retardation by 255. In the log, `human-I` to `vervet-III` are sections from the scattering polarimeter, and `roi0000` to `roi0030` are regions of the vervet data.
- Images: [reference sections of the scattering polarimeter study](https://doi.org/10.26165/JUELICH-DATA/CUXQYF) (CC0) and [sections of a vervet brain](https://doi.org/10.26165/JUELICH-DATA/ZOBFV7) (CC BY-NC-SA, used for tests only).

## Run it again

`race_plimig.py` and `race_fastpli.py` say in their first lines what they need. The first one also shows how far the results are apart. `compare.py` checks the accuracy of the tilted fit and the distributions against the group's code, and `plimig.py` the thresholds.
