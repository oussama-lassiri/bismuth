# 3D-PLI analysis against PLImig and fastPLI

The Fibre Architecture group at Forschungszentrum Jülich publishes two programs for 3D polarized light imaging. [PLImig](https://github.com/3d-pli/PLImig) turns a section's transmittance and retardation into masks, a myelin map and the inclination, on a graphics card. [fastPLI](https://github.com/3d-pli/fastpli) has tools for orientations and tilted measurements. Both ran here as published, on measured brain sections. Bismuth uses the processor only.

## Whole sections against PLImig

Seconds from the two images in memory to all results. Lower is better.

| Section | Pixels | PLImig, RTX 5080 and 32 threads | Bismuth, 32 threads | Bismuth, 1 thread |
|---|---:|---:|---:|---:|
| human | 4716 × 3498 | 8.81 | 0.117 (75 times faster) | 1.10 (8 times) |
| vervet | 4717 × 3702 | 9.05 | 0.159 (57 times) | 1.40 (6 times) |
| vervet, coarser copy of a larger section | 8532 × 11095 | 59.4 | 0.76 (78 times) | |

The last one takes PLImig 14.2 GB of memory and Bismuth 2.6 GB. At 17063 × 22190 pixels Bismuth takes 3.2 seconds and 10.2 GB, or less memory in strips (see the [details](../DETAILS.md#sections-larger-than-the-memory)). PLImig was stopped there when it reached the 30 GB it was allowed.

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

These ten are the analysis functions that compute results from images. Bismuth does not have fastPLI's simulator, its fibre models and their orientations, its functions that move angles into another range, its plots, or its export of distributions for MRtrix. Of PLImig's programs it has PLImigPipeline. It takes a mask from outside (`--mask`), but not the four levels for the inclination, as CalcIncl can.

## The group's own program for tilted measurements

The group fits its sections with goROFL, a version of the same method for graphics cards ([D. Schmitz, thesis, 2020](https://elekpub.bib.uni-wuppertal.de/ubwhsmig/3552871); [K. Benning, thesis, 2024](https://elekpub.bib.uni-wuppertal.de/ubwhs/content/titleinfo/7729515)). We found no public copy, so there is no race against it. The second thesis gives these times:

| Section | goROFL | Bismuth, estimated |
|---|---|---|
| LAP, 4164 × 3120 pixels, 5 views | 22.6 s on one A100, 6.8 s on four | 11 s on one core |
| LMP-3D, 38 × 52 tiles of 2048 × 2048 pixels, a third of them empty | 43 min on a supercomputer | 5 to 8 min on 32 threads |

The estimates are the times per pixel measured here (0.84 µs with 18 filter angles on one core, 58 ns with 9 on 32 threads) times the number of pixels. They leave out reading and writing, which the thesis may count: the large section alone is several hundred gigabytes. So they show that a processor can keep up, not by how much it wins.

They are for `fit`, which fits each pixel alone as goROFL does. The whole analysis that we recommend, `align`, `upright` and `fit_shared`, does much more and is slower: 5.4 seconds for one tile of 2048 × 2048 pixels on 4 cores. By that rate the large section would take about 2 hours on 4 cores, without reading and writing. More cores were not timed.

A faster fit would also change little. Of the 114 minutes for the large section, 60 go into aligning the tilted views and 43 into the fit.

## Neighbours fitted together

Both theses describe a fit of each pixel on its own. Benning names that as a limit to overcome, and Schmitz warns that using neighbours would smooth the edges of fibre bundles. `fit(..., radius=r)` adds only those neighbours whose measurements agree with the pixel's fibre. `neighbours.py` tests whether that keeps the edges.

The five views are simulated for the LMP-3D: 9 filter angles, 3.9 degrees, and its camera noise. Direction and retardation of every pixel are the measured ones of two sections. Mean angle to the true fibre in degrees:

| | human: strong | weak | borders | vervet: strong | weak | borders |
|---|---:|---:|---:|---:|---:|---:|
| Each pixel alone | 2.6 | 12.2 | 3.3 | 3.2 | 24.7 | 5.2 |
| With neighbours, radius 3 | 1.4 | 5.1 | 2.5 | 2.1 | 13.0 | 4.2 |
| Images averaged over 3 × 3 pixels | 2.2 | 9.4 | 7.9 | 2.8 | 16.5 | 9.9 |

Strong tissue has a retardation above 0.3, weak tissue 0.02 to 0.1. At borders the fibres are more than 20 degrees apart.

- **Edges stay sharp.** At these borders the result leans towards the fibre on the other side by 0.4 to 0.6% of the angle between them (median). Averaging the images leans by about 20%, which is the smoothing Schmitz warns of.
- **Nearly equal fibres blend.** For two drawn bundles with a retardation of 0.11 whose directions are 3 or 6 degrees apart, the lean is 31 and 27%, about one and one and a half degrees. At 10 degrees it is 2%, and beyond that none. With a retardation of 0.27 it is 21% at 3 degrees and none at 6. Even there the result is closer to the true fibre than each pixel alone: 3.4 instead of 17 degrees, and 1.5 instead of 7.
- **How different a neighbour may be.** A neighbour takes part if the pixel's fibre raises its error by less than `limit`. A limit of 7.8 would keep 95% of equal fibres, but in tissue it left out about half of the neighbours, and most of those would have helped. The default of 20 lowered the error by 18% in the tissues of the next section, by 23 to 24% on three others that did not serve to choose it, and by 4 to 18% in this table. Fibres that are more than 20 degrees apart still have to pass the stricter test.
- **Thin sheets of fibres can vanish** if they differ from their surroundings only in slope. The [next section](#thin-sheets) shows when. In strong tissue a limit of 7.8 protects them better than the default.
- **Views must be aligned to about a quarter of a pixel.** If every tilted view lies a quarter of a pixel too far out, the error at borders rises from 3.3 to 6.2 degrees (human) and from 5.2 to 11.8 (vervet). With a whole pixel, strong tissue goes from 2.6 to 7.6 and from 3.2 to 15.6. Neighbours do not repair that. `align` is for it (next section).
- **Perfect alignment does not remove everything.** At 3.9 degrees light crosses 2.2 pixels sideways on its way through 60 µm of tissue. In a simple model of that the borders are off by 5.5 degrees (human) and 7.9 (vervet). The next section deals with it.

The measured maps contain noise of their own, which counts as real differences between neighbours here. The inclination is an estimate from flat images. Only real tilted measurements can settle the question.

## Slanted light

Because light moves sideways on its way through the section, fibres at its bottom and top shift against each other from view to view. Schmitz (thesis 2020, chapter 8) finds that the tilted fit gives plausible orientations for many bundles but is not validated for single pixels, and names these shifts as the most likely reason for the larger errors. The published fit treats all views as images of the same column of tissue.

`upright` separates the shift from the tilt. For small shifts and weak tissue, one combination of the four tilted views is free of the inclination and holds the shift alone. The rest needs an assumption, that the shift changes smoothly within a few pixels, and an estimate of each pixel's slope, which it learns from the neighbours. `align` uses a related idea to bring the views together without taking the shift for a movement.

`fit_shared` then finds the fibres. A pixel shows the direction of its fibres well and their slope badly, and in real sections the direction changes from pixel to pixel. So `fit`, which looks for neighbours that show the same fibre, finds few. `fit_shared` learns the direction from similar neighbours first and then the slope alone, also from neighbours with other directions. It is built from known parts: neighbourhoods that grow while they test for differences are the idea of propagation-separation (Polzehl and Spokoiny, 2006), and the pixel moves towards what its neighbours predict as in the filter of [Lee (1980)](https://doi.org/10.1109/TPAMI.1980.4766994).

Others came close before. [Wiese (thesis 2016)](https://elekpub.bib.uni-wuppertal.de/ubwhsmig/3555161) describes the shift between tilted views and leaves it open. [Beltran et al. (2016)](https://doi.org/10.1088/2040-8978/18/7/07LT02) find the first moment over the depth from tilted light, without polarization. [Bacon et al. (2006)](https://doi.org/10.1111/j.1365-2966.2005.09624.x) have the mathematics of the derivatives, for gravitational lenses. [Kleiner et al. (2012)](https://doi.org/10.1007/978-3-642-33415-3_26) and [Alimi et al. (2017)](https://doi.org/10.1109/ISBI.2017.7950624) take the sign of the inclination from the neighbours. We found no earlier use in 3D-PLI of the combination of views that is free of the inclination, nor of learning the slope on its own from neighbours. That is what a search showed, not a proof.

`slant.py` goes from raw views to fibres. It draws bundles in a section of 24 layers and follows the light through them, layer by layer, which the fit does not know. Every tilted view is then moved by about a pixel, turned and stretched a little. The table shows the mean angle to the true fibre in degrees, averaged over six tissues of 640 × 640 pixels: three of the plain kind, one each with fine, steep and large bundles. "Uneven" is where the shift changes strongly from pixel to pixel. Moved images are interpolated in the same way in all rows but the first.

There are two kinds of camera noise. Schmitz measured a variance of 1.6 times the mean on a prototype of the LMP-3D; the first column has that. On the glass beside a measured vervet section we found 0.42 times, partly in common with the next pixels as after resampling; all other columns have that. We do not know which of the two today's images are closer to.

The first row is our reconstruction from the theses, not the group's program. Key points and nearest pixels are documented for its older microscope, for the LMP-3D only that the maps are affine. With OpenCV's defaults the key points failed on two images, so we smoothed the images, dropped matches further apart than 30 pixels and let the search run up to 25 times longer.

| | all, stronger noise | all | strong, uneven | weak, even | weak, uneven | off by more than 20 degrees, % |
|---|---:|---:|---:|---:|---:|---:|
| Published way, rebuilt and helped: key points, nearest pixel, each pixel alone | 17.5 | 11.8 | 8.0 | 13.6 | 30.4 | 17.2 |
| Aligned perfectly, each pixel alone | 14.5 | 9.3 | 4.9 | 11.2 | 26.2 | 10.3 |
| Aligned perfectly, averaged over 3 × 3 pixels | 6.7 | 6.5 | 4.0 | 7.4 | 24.6 | 4.0 |
| Aligned perfectly, averaged over 9 × 9 pixels | 4.1 | 4.3 | 3.5 | 4.4 | 22.9 | 3.1 |
| Aligned perfectly, `fit`, radius 5 | 3.5 | 4.5 | 3.3 | 4.8 | 21.2 | 2.1 |
| `align`, `fit`, radius 5 | 3.5 | 4.6 | 3.3 | 4.8 | 20.9 | 2.0 |
| `align`, `upright`, each pixel alone | 12.1 | 8.5 | 3.7 | 10.9 | 15.5 | 8.6 |
| `align`, `upright`, averaged over 9 × 9 pixels | 3.6 | 3.8 | 2.5 | 4.2 | 18.9 | 1.7 |
| `align`, `upright`, `fit`, radius 3 | 4.0 | 5.0 | 2.5 | 6.2 | 11.7 | 1.9 |
| `align`, `upright`, `fit`, radius 5 | 3.1 | 4.3 | 2.2 | 5.3 | 10.8 | 1.4 |
| `align`, `upright`, `fit_shared`, radius 3 | 3.8 | 4.3 | 2.2 | 5.3 | 10.6 | 0.8 |
| `align`, `upright`, `fit_shared`, radius 5 | 2.8 | 3.1 | 1.9 | 3.7 | 9.1 | 0.3 |
| `align`, `upright`, `fit_shared`, radius 7 | **2.5** | **2.7** | **1.7** | **3.1** | **8.4** | **0.2** |

- **Most of the mean gain comes from using neighbours.** `upright` has its effect where tissue changes from pixel to pixel: with `fit` and a radius of 5 the error there is a third lower in strong and half as large in weak tissue. In even tissue it costs a little.
- **Learning the slope alone helps most with the noise of a section.** `fit` does worse there although the noise is weaker. Two reasons are likely, but we did not test them one by one: noise that neighbours have in common averages out less, and with less noise fewer neighbours pass the test of `fit`. `fit_shared` measures how much they have in common.
- **Alignment matters.** Views that lie 0.1 pixels apart at random raise the error by about a quarter in strong, uneven tissue. With a quarter of a pixel `upright` no longer helps. `align` leaves 0.004 to 0.013 pixels here, and 0.02 to 0.03 with measured maps, after taking out a common way outwards of below 0.1 pixels. The error that it states itself was between 0.007 and 0.057 on these images. On smooth patterns the real error was 0.7 to 1.6 times as large as stated, and a few hundredths of a pixel from the interpolation come on top. If a quarter of the image moved on its own by a pixel, it stated 0.32 instead of 0.41. It cannot see a repeating pattern that fits one period off. The key points leave 0.2 to 1.3 pixels on images of this size. On whole sections they may do better, and we do not know how well the views of the LMP-3D are aligned today.
- **Wrong settings cost something.** In strong, uneven tissue with the stronger noise the error of `fit_shared` was 1.8 degrees with `upright` and 2.9 without. Analysed with 3.4 degrees instead of 3.9 it was 2.7 and 3.3, with 4.4 degrees 2.5 and 3.6, with a quarter of the light 2.3 and 3.1, and with one view at 4% of the light 2.9 and 3.4. Light that differs by 5% between the views or by 20% across them, and more blur, changed it by about 0.1 degrees or less.
- **Where there is nothing to correct, `upright` costs a little.** In even tissue without any shift the error of `fit_shared` rises from 2.1 to 2.2 degrees in weak tissue (retardation 0.10, slope 25 degrees, stronger noise) and by less than 0.1 in strong tissue, and with a section's noise from 2.4 to 2.7.
- **Columns with crossing fibres are not counted.** The tables show columns of tissue whose fibres mostly agree (main axis above 0.9), without a rim of 16 pixels: 76 to 80% of the drawn ones. Of the measured ones it is 88% (human) and 38% (vervet), and with real slopes 14 and 33%. The model of the fit has one fibre per pixel, and nothing here changes that.
- **The correction is one of first order.** It holds for shifts that are small against the structures, and for fibres that turn little from layer to layer. A map of one depth per place, which would also undo larger shifts, did not help: it was better where all fibres of a place lie at one depth, and worse where bundles cross.

### With measured sections

`slant.py` also takes a measured section and lets every fibre go on along its axis into the depth, in the window with the most borders. Fibres flatter than about 25 degrees go less far to the side than they should. Direction and retardation are measured. In the first and third column the slope comes from PLImig's rules, and the noise is the stronger one. In the other two the slopes keep their pattern but are spread about like those found with real tilts in [three sections of another study](https://doi.org/10.26165/JUELICH-DATA/2C1HTE) (CC0), up to 80 degrees, and the noise is that of a section. Mean angle to the true fibre in degrees:

| | human | human, real slopes | vervet | vervet, real slopes |
|---|---:|---:|---:|---:|
| Published way, rebuilt and helped: key points, nearest pixel, each pixel alone | 7.0 | 11.7 | 12.2 | 10.6 |
| Aligned perfectly, each pixel alone | 5.3 | 10.6 | 9.2 | 9.1 |
| Aligned perfectly, averaged over 9 × 9 pixels | 3.2 | 8.3 | 9.2 | 5.6 |
| Aligned perfectly, `fit`, radius 5 | 2.9 | 8.1 | 6.5 | 6.6 |
| `align`, `fit`, radius 5 | 2.9 | 8.1 | 6.5 | 6.6 |
| `align`, `upright`, each pixel alone | 4.5 | 10.0 | 7.2 | 5.9 |
| `align`, `upright`, averaged over 9 × 9 pixels | 3.2 | 8.3 | 9.3 | 4.8 |
| `align`, `upright`, `fit`, radius 5 | 2.9 | 8.0 | **6.0** | 4.2 |
| `align`, `upright`, `fit_shared`, radius 5 | 2.8 | 7.7 | 6.2 | 3.6 |
| `align`, `upright`, `fit_shared`, radius 7 | **2.7** | **7.6** | 6.2 | **3.5** |

- **With real slopes and noise, `fit_shared` lowers the error of `fit` from 4.2 to 3.5 degrees** in the vervet section, and from 8.0 to 7.6 in the human one.
- **In one of the four cases `fit_shared` is slightly worse than `fit`,** by 0.2 degrees: vervet with slopes from PLImig's rules, in strong tissue.
- **The error bars are still too small here.** Two of those of the inclination hold for 67 to 92% of the pixels with `fit_shared` and for 26 to 54% with `fit` and a radius of 5. They should hold for 95%. In the simulated bundles `fit_shared` reaches 95 to 100%.

### Thin sheets

Upright sheets in even tissue that differ from it only in slope, 20 degrees down instead of up, with slanted light going through them, the stronger noise and perfectly aligned views. The numbers are the mean error in degrees within the sheet, and the share of its pixels that slope the wrong way, from one simulation. All but the first two columns are after `upright`.

| Retardation, width | Alone | 3 × 3 average | `fit`, radius 3 | `fit`, radius 5 | `fit_shared`, radius 3 | `fit_shared`, radius 7 | `upright(radius=0)`, `fit_shared`, radius 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.08, 2 pixels | 30.9, 41% | 19.3, 44% | 25.9, 77% | 31.1, 97% | 25.5, 74% | 33.4, 99% | 28.5, 76% |
| 0.08, 3 pixels | 31.1, 40% | 16.3, 32% | 20.2, 50% | 26.2, 84% | 19.6, 48% | 29.4, 96% | 24.8, 64% |
| 0.08, 5 pixels | 30.2, 37% | 14.0, 23% | 13.5, 22% | 16.7, 34% | 13.2, 22% | 20.9, 59% | 18.1, 40% |
| 0.15, 2 pixels | 20.4, 35% | 17.2, 37% | 24.7, 81% | 30.8, 98% | 23.6, 75% | 30.6, 93% | 23.7, 64% |
| 0.15, 3 pixels | 19.6, 30% | 12.1, 17% | 17.3, 36% | 22.9, 72% | 16.1, 31% | 19.8, 53% | 15.2, 32% |
| 0.15, 5 pixels | 18.7, 27% | 9.7, 11% | 10.0, 8% | 10.0, 10% | 9.7, 8% | 8.3, 7% | 8.5, 10% |
| 0.24, 2 pixels | 15.1, 28% | 17.1, 29% | 24.1, 81% | 31.2, 100% | 19.2, 50% | 18.6, 42% | 13.5, 23% |
| 0.24, 3 pixels | 13.5, 22% | 11.8, 9% | 14.8, 20% | 20.4, 59% | 11.1, 8% | 9.2, 4% | 7.6, 9% |
| 0.24, 5 pixels | 12.6, 17% | 8.1, 5% | 7.4, 3% | 6.9, 4% | 6.0, 4% | 4.8, 3% | 5.0, 6% |
| 0.50, 2 pixels | 10.8, 10% | 17.0, 13% | 24.4, 91% | 31.4, 100% | 10.3, 2% | 10.6, 2% | 9.0, 4% |
| 0.50, 3 pixels | 8.7, 6% | 11.5, 1% | 13.2, 5% | 17.4, 32% | 6.5, 3% | 6.8, 3% | 6.0, 5% |
| 0.50, 5 pixels | 7.4, 4% | 7.3, 0% | 5.7, 0% | 4.1, 0% | 3.9, 3% | 4.2, 3% | 4.0, 4% |

In strong tissue `fit_shared` keeps sheets of two and three pixels that `fit` loses, at a retardation of 0.24 those of three pixels. In very weak tissue (0.08) it loses them too, and with a radius of 7 more than `fit` does; a plain average over 3 × 3 pixels or a radius of 3 is then better. With `upright(radius=0)` a radius of 7 gives a smaller mean error in sheets of two and three pixels, but in strong tissue some more of their pixels slope the wrong way.

**All of this is simulated.** Only real tilted measurements can settle the question.

## Conditions

- 22 December 2026, Intel i9-14900KF (8 performance and 16 efficiency cores), 62 GB of memory, GeForce RTX 5080.
- The programs took turns, five rounds for the first two sections; the tables show medians. A run in which other programs used more than two cores was repeated; this happened four times. For the larger section (two PLImig runs, fifteen of Bismuth) and for fastPLI, others used two to three cores.
- In memory, PLImig's first pass, which also starts the graphics card, does not count, except for the larger section.
- PLImig `db4075d` with its own release flags, compiled for this processor and card. Newer CUDA versions needed five more `#include` lines. fastPLI `39cb21a` with numba.
- The tilted measurements are simulated from the measured orientations. No public measurements with tilts were found. Everything else is measured data; the colours, vectors, histogram and distributions use the inclination that Bismuth found.
- The transmittance was divided by the light level of the glass slide, for both programs. The larger section is the third resolution level of `section-0559`, with the transmittance divided by 227 and the retardation by 255. In the log, `human-I` to `vervet-III` are sections from the scattering polarimeter, and `roi0000` to `roi0030` are regions of the vervet data.
- Images: [reference sections of the scattering polarimeter study](https://doi.org/10.26165/JUELICH-DATA/CUXQYF) (CC0) and [sections of a vervet brain](https://doi.org/10.26165/JUELICH-DATA/ZOBFV7) (CC BY-NC-SA, used for tests only).

## Run it again

`race_plimig.py` and `race_fastpli.py` say in their first lines what they need. The first one also shows how far the results are apart. `compare.py` checks the accuracy of the tilted fit and the distributions against the group's code, and `plimig.py` the thresholds. `neighbours.py` takes the same images as `race_fastpli.py`; without images it tests drawn bundles. `slant.py` needs OpenCV for the published alignment; with `sheets` after the seed it draws thin sheets, and with `doubts` after the seed and the kind it repeats the analysis with wrong settings and damaged views. With `real` it takes the noise and the slopes of measured sections.
