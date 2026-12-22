# 3D-PLI analysis against PLImig and fastPLI

The Fibre Architecture group at Forschungszentrum Jülich publishes two programs for 3D polarized light imaging. [PLImig](https://github.com/3d-pli/PLImig) turns a section's transmittance and retardation into masks, a myelin map and the inclination, on a graphics card. [fastPLI](https://github.com/3d-pli/fastpli) has tools for orientations and tilted measurements. Both ran here as published, on measured brain sections. Bismuth uses the processor only.

## Whole sections against PLImig

Seconds from the two images in memory to all results. Lower is better.

| Section | Pixels | PLImig, RTX 5080 and 32 threads | Bismuth, 32 threads | Bismuth, 1 thread |
|---|---:|---:|---:|---:|
| human | 4716 × 3498 | 8.81 | 0.117 (75 times faster) | 1.10 (8 times) |
| vervet | 4717 × 3702 | 9.05 | 0.159 (57 times) | 1.40 (6 times) |
| vervet, coarser copy of a larger section | 8532 × 11095 | 59.4 | 0.76 (78 times) | |

The last one takes PLImig 14.2 GB of memory and Bismuth 2.6 GB. At 17063 × 22190 pixels Bismuth takes 3.2 seconds and 10.2 GB, or less memory in strips (see the [package](../README.md)). PLImig was stopped there when it reached the 30 GB it was allowed.

The complete programs, from the input files to the written results:

| Section | PLImigPipeline | without its sleeps | `bismuth_pli.py` | 1 thread |
|---|---:|---:|---:|---:|
| human | 12.31 | 9.22 | 0.53 (17 times faster than without sleeps) | 2.09 (4 times) |
| vervet | 12.59 | 9.63 | 0.57 (17 times) | 2.46 (4 times) |

PLImigPipeline sleeps for a second whenever it opens a file to write. The second column leaves these sleeps out. `bismuth_pli.py` compresses its results and adds smaller levels for viewers, which PLImigPipeline does not. Its two columns were measured again with that, a few hours later and with 1.0 cores in use by other programs (medians of 5 runs). With plain files it took 0.37 and 0.43 seconds in the race itself.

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

The tilted fit was timed with tilts of 5 degrees. The group's microscope LMP-3D has 3.9, which the script now uses; the race was not repeated. fastPLI's fit is the group's public code, not the program it runs on its own sections ([see below](#the-groups-own-program-for-tilted-measurements)).

The results agree to rounding: vectors to 2e-7, distributions to 6e-8, colours to 1 of 255, histograms and nearest pixels exactly. Moved images are slightly closer to the exact ones than fastPLI's. [The log](results-20261222.txt) has all numbers.

These ten are the analysis functions that compute results from images. Bismuth does not have fastPLI's simulator, its fibre models and their orientations, its functions that move angles into another range, its plots, or its export of distributions for MRtrix. Of PLImig's programs it has PLImigPipeline. It cannot take a mask or the levels for the inclination from outside, as CalcIncl can.

## The group's own program for tilted measurements

The group fits its sections with goROFL, a version of the same method for graphics cards ([D. Schmitz, thesis, 2020](https://elekpub.bib.uni-wuppertal.de/ubwhsmig/3552871); [K. Benning, thesis, 2024](https://elekpub.bib.uni-wuppertal.de/ubwhs/content/titleinfo/7729515)). We found no public copy, so there is no race against it. The second thesis gives these times:

| Section | goROFL | Bismuth, estimated |
|---|---|---|
| LAP, 4164 × 3120 pixels, 5 views | 22.6 s on one A100, 6.8 s on four | 11 s on one core |
| LMP-3D, 38 × 52 tiles of 2048 × 2048 pixels, a third of them empty | 43 min on a supercomputer | 5 to 8 min on 32 threads |

The estimates are the times per pixel measured here (0.84 µs with 18 filter angles on one core, 58 ns with 9 on 32 threads) times the number of pixels. They leave out reading and writing, which the thesis may count: the large section alone is several hundred gigabytes. So they show that a processor can keep up, not by how much it wins.

A faster fit would also change little. Of the 114 minutes for the large section, 60 go into aligning the tilted views and 43 into the fit.

## Neighbours fitted together

Both theses describe a fit of each pixel on its own. Benning names that as a limit to overcome, and Schmitz warns that using neighbours would smooth the edges of fibre bundles. `fit(..., radius=r)` adds only those neighbours whose measurements agree with the pixel's fibre. `neighbours.py` tests whether that keeps the edges.

The five views are simulated for the LMP-3D: 9 filter angles, 3.9 degrees, and its camera noise. Direction and retardation of every pixel are the measured ones of two sections. Mean angle to the true fibre in degrees:

| | human: strong | weak | borders | vervet: strong | weak | borders |
|---|---:|---:|---:|---:|---:|---:|
| Each pixel alone | 2.6 | 12.2 | 3.3 | 3.2 | 24.7 | 5.2 |
| With neighbours, radius 3 | 1.6 | 5.4 | 2.7 | 2.6 | 14.1 | 4.5 |
| Images averaged over 3 × 3 pixels | 2.2 | 9.4 | 7.9 | 2.8 | 16.5 | 9.9 |

Strong tissue has a retardation above 0.3, weak tissue 0.02 to 0.1. At borders the fibres are more than 20 degrees apart.

- **Edges stay sharp.** At these borders the result leans towards the fibre on the other side by 0.1% of the angle between them. Averaging the images leans by about 20%, which is the smoothing Schmitz warns of.
- **The limit is weak tissue with nearly equal fibres.** For two drawn bundles with a retardation of 0.11, 3 degrees apart, the lean is 27% (0.8 degrees), and 6 degrees apart 5%. From 10 degrees on there is none. Even there the result is closer to the true fibre than each pixel alone: 3.6 instead of 17 degrees.
- **Thin sheets of fibres can vanish.** The table shows upright sheets in even tissue that differ from it only in slope, 20 degrees down instead of up, with slanted light going through them. The numbers are the mean error in degrees within the sheet, and the share of its pixels that get the slope of the surroundings. Views are perfectly aligned. Below about five pixels, neighbours lose to a plain average over 3 × 3 pixels unless the tissue is strong, and the error bars do not warn. `upright` makes this a little worse; with `radius=0` it does the least harm.

| Retardation, width | Alone | 3 × 3 average | Radius 3 | Radius 5 | `upright`, radius 3 | `upright`, radius 5 | `upright(radius=0)`, radius 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.15, 3 pixels | 19.6, 30% | 12.1, 17% | 15.7, 28% | 20.6, 60% | 16.7, 35% | 21.8, 66% | 14.5, 27% |
| 0.15, 5 pixels | 18.7, 27% | 9.7, 11% | 9.3, 8% | 8.8, 8% | 9.8, 8% | 9.7, 9% | 9.5, 10% |
| 0.24, 2 pixels | 15.1, 28% | 17.1, 29% | 22.5, 71% | 30.0, 96% | 23.4, 75% | 30.6, 98% | 19.0, 49% |
| 0.24, 3 pixels | 13.5, 22% | 11.8, 9% | 13.3, 15% | 17.2, 43% | 14.5, 20% | 19.3, 53% | 11.2, 13% |
| 0.24, 5 pixels | 12.6, 17% | 8.1, 5% | 6.8, 3% | 6.1, 3% | 7.3, 4% | 6.9, 4% | 6.7, 5% |
| 0.50, 2 pixels | 10.8, 10% | 17.0, 13% | 19.1, 46% | 25.9, 78% | 18.8, 45% | 25.2, 71% | 14.5, 21% |
| 0.50, 3 pixels | 8.7, 6% | 11.5, 1% | 9.7, 2% | 9.6, 6% | 9.4, 3% | 9.1, 6% | 7.8, 3% |
| 0.50, 7 pixels | 6.9, 3% | 5.7, 0% | 3.4, 1% | 2.7, 1% | 3.4, 1% | 2.7, 1% | 3.2, 1% |

- **Views must be aligned to about a quarter of a pixel.** If every tilted view lies a quarter of a pixel too far out, the error at borders rises from 3.3 to 6.2 degrees (human) and from 5.2 to 11.8 (vervet). With a whole pixel, strong tissue goes from 2.6 to 7.6 and from 3.2 to 15.6. Neighbours do not repair that, `align` does.
- **Perfect alignment does not remove everything.** At 3.9 degrees light crosses 2.2 pixels sideways on its way through 60 µm of tissue. In a simple model of that the borders are off by 5.5 degrees (human) and 7.9 (vervet). The next section deals with it.

The measured maps contain noise of their own, which counts as real differences between neighbours here. The inclination is an estimate from flat images. Only real tilted measurements can settle the question.

## Slanted light

Because light moves sideways on its way through the section, fibres at its bottom and top shift against each other from view to view. Schmitz (thesis 2020, chapter 5) finds that the tilted fit is therefore plausible for whole bundles but not sufficient for single pixels, and calls the interpretation of such measurements the most pressing question. The published fit treats all views as images of the same column of tissue.

`upright` separates the shift from the tilt. To first order, one combination of the four tilted views contains the shift alone, whatever its size, and the rest follows from that. `align` uses the same idea to bring the views together without taking the shift for a movement. We found no earlier use of this in 3D-PLI. The mathematics behind it is known from gravitational lensing, where one derivative of a field is found from another.

`slant.py` goes from raw views to fibres. It draws bundles in a section of 24 layers and follows the light through them; nothing of that uses the model of the fit. Every tilted view is then moved by about a pixel, turned and stretched a little. The table shows the mean angle to the true fibre in degrees, averaged over six tissues of 640 × 640 pixels: three of the plain kind, one each with fine, steep and large bundles. "Uneven" is where the shift changes strongly from pixel to pixel.

The first row is our reconstruction from the theses, not the group's program. Key points and nearest pixels are documented for its older microscope, for the LMP-3D only that the maps are affine. With OpenCV's defaults the key points failed on two images, so we smoothed the images, dropped matches further apart than 30 pixels and let the search run 25 times longer.

| | all | strong, uneven | weak, even | weak, uneven | off by more than 20 degrees |
|---|---:|---:|---:|---:|---:|
| Published: key points (ORB), nearest pixel, each pixel alone | 17.5 | 8.9 | 21.7 | 31.9 | 34% |
| The same fit, views aligned perfectly | 15.9 | 7.4 | 20.0 | 29.6 | 29% |
| Aligned perfectly, averaged over 3 × 3 pixels | 6.8 | 4.1 | 7.9 | 24.5 | 4.6% |
| Aligned perfectly, averaged over 9 × 9 pixels | 4.1 | 3.5 | **4.1** | 22.7 | 3.0% |
| Aligned perfectly, neighbours, radius 5 | 4.4 | 3.5 | 4.5 | 20.3 | 1.8% |
| `align`, neighbours, radius 5 | 4.2 | 3.4 | 4.3 | 19.7 | 1.6% |
| `align`, `upright`, each pixel alone | 12.0 | 5.3 | 15.4 | 20.2 | 18% |
| `align`, `upright`, neighbours, radius 3 | 4.6 | 2.7 | 5.4 | 12.7 | 1.3% |
| `align`, `upright`, neighbours, radius 5 | **3.8** | **2.3** | 4.3 | **11.4** | **0.8%** |

- **Most of the mean gain comes from using neighbours.** In even tissue, averaging 9 × 9 pixels is as good, since these tissues change slowly. `upright` has its effect where they do not: it lowers the error by a third in strong and by two fifths in weak uneven tissue, and halves the number of pixels that are far off.
- **Alignment matters.** Views that lie 0.1 pixels apart at random cost a seventh of the accuracy in strong, uneven tissue. With a quarter of a pixel `upright` no longer helps. `align` leaves 0.004 to 0.013 pixels here, and 0.02 to 0.03 with measured maps, after taking out a common way outwards of below 0.1 pixels, which does no harm. The error that it states itself was between 0.007 and 0.029 on these images. The key points leave 0.3 to 0.9 pixels on images of this size. On whole sections they may do better, and we do not know how well the views of the LMP-3D are aligned today.
- **Wrong settings cost something.** In strong, uneven tissue with a radius of 3 the error was 2.9 degrees with `upright` and 3.8 without. Analysed with 3.4 degrees instead of 3.9 it was 3.8 and 4.2, with 4.4 degrees 3.3 and 4.3, with a quarter of the light 4.0 and 4.6, and with one view at 4% of the light 3.7 and 4.4. Light that differs by 5% between the views or by 20% across them, and more blur, changed it by 0.1 degrees or less.
- **Where there is nothing to correct, it costs a little.** In even tissue without any shift the error rises by about a tenth of a degree in strong and by 0.3 in weak tissue (retardation 0.08, 3.9 to 4.2 degrees). The noise of neighbouring pixels is then related, so error bars with neighbours are too small: the real scatter was 1.14 to 1.28 times as large, in strong tissue 1.5 times.
- **With measured maps, neighbours bring most of the gain.** `slant.py` also takes a measured section and lets every fibre go on straight into the depth; fibres flatter than about 25 degrees go less far to the side than they should. In the window with the most borders the error is 7.0 degrees for the published way, 2.9 for `align` with neighbours and 2.8 with `upright` as well (human), and 12.2, 6.6 and 5.9 (vervet). Averages of 3 × 3 pixels reach 3.5 and 7.6. The error bars of our results hold for only 51 to 64% of the pixels there.
- **The correction is one of first order.** It holds for shifts that are small against the structures, and for fibres that turn little from layer to layer.
- **Columns with crossing fibres are not counted.** The tables show columns of tissue whose fibres mostly agree (main axis above 0.9), without a rim of 16 pixels: 76 to 80% of the drawn ones and 38 to 88% of the measured ones. The model of the fit has one fibre per pixel, and nothing here changes that.
- **All of this is simulated.** Only real tilted measurements can settle the question.

## Conditions

- 22 December 2026, Intel i9-14900KF (8 performance and 16 efficiency cores), 62 GB of memory, GeForce RTX 5080.
- The programs took turns, five rounds for the first two sections; the tables show medians. A run in which other programs used more than two cores was repeated; this happened four times. For the larger section (two PLImig runs, fifteen of Bismuth) and for fastPLI, others used two to three cores.
- In memory, PLImig's first pass, which also starts the graphics card, does not count, except for the larger section.
- PLImig `db4075d` with its own release flags, compiled for this processor and card. Newer CUDA versions needed five more `#include` lines. fastPLI `39cb21a` with numba.
- The tilted measurements are simulated from the measured orientations. No public measurements with tilts were found. Everything else is measured data; the colours, vectors, histogram and distributions use the inclination that Bismuth found.
- The transmittance was divided by the light level of the glass slide, for both programs. The larger section is the third resolution level of `section-0559`, with the transmittance divided by 227 and the retardation by 255. In the log, `human-I` to `vervet-III` are sections from the scattering polarimeter, and `roi0000` to `roi0030` are regions of the vervet data.
- Images: [reference sections of the scattering polarimeter study](https://doi.org/10.26165/JUELICH-DATA/CUXQYF) (CC0) and [sections of a vervet brain](https://doi.org/10.26165/JUELICH-DATA/ZOBFV7) (CC BY-NC-SA, used for tests only).

## Run it again

`race_plimig.py` and `race_fastpli.py` say in their first lines what they need. The first one also shows how far the results are apart. `compare.py` checks the accuracy of the tilted fit and the distributions against the group's code, and `plimig.py` the thresholds. `neighbours.py` takes the same images as `race_fastpli.py`; without images it tests drawn bundles. `slant.py` needs OpenCV for the published alignment; with `sheets` after the seed it draws thin sheets, and with `doubts` after the seed and the kind it repeats the analysis with wrong settings and damaged views.
