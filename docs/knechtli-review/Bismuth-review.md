# Bismuth and the Wuppertal calculation

Internal engineering review  ·  13 December 2026  ·  Bismuth `e9cf828`

**Bismuth speeds up one step on our machine. We have yet to show that Professor Francesco Knechtli’s team can finish an analysis sooner, use fewer computing hours or tackle a calculation that was out of reach.**

### The specific job we can help with

In [their 2026 charmonium study](https://arxiv.org/html/2603.20178v1#S4.E9), the Wuppertal researchers compare 21 ways of creating a particle with 21 ways of observing it later. One time pair gives 441 complex numbers. Bismuth computes the connected part of this table from prepared inputs. The group uses tables like these to estimate particle energies.

Prepare field samples → Compute quark propagation → **Form the 441 entries** → Fit particle energies. Bismuth handles the third step for one class of tables. It leaves out the disconnected contributions and the separate glueball calculations.

### Why a faster table might save the team little time

The team’s [2022 computing report](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium) identifies an earlier step as the largest cost. They solved the Dirac equation 38,400 times per configuration in that study. Bismuth does none of those solves. The opportunity is stronger when the team already has the results and wants to try a different analysis. The [2026 paper](https://arxiv.org/html/2603.20178v1#S2) describes exactly that kind of reuse.

We compared against two implementations we built with standard libraries. We have no timing for the group’s own program on its machines. On generated 1,300 × 1,300 inputs, Bismuth took **14.8% longer than Intel** on repeat calls and used **76% more peak process memory**. That is a serious limit for a team running many jobs.

### How much time could that really save?

On the reconstructed 800 × 800 example, Bismuth used 33.0% less time than Intel oneMKL and 37.8% less than OpenBLAS. The median was 62.49 ms per table against Intel’s 93.30 ms. That leaves **30.81 ms per table** to pay for any extra conversion, copying and coordination. If the step took 10% of a job and the same gain carried over, a 100-minute job would save about **3 minutes 18 seconds** before overhead. The 10% share is hypothetical.

> The next useful deliverable is a matched run on one saved configuration. Until then, we can offer a local experiment and a way to check it. We cannot promise a faster research workflow.

## What we built and what it proved

**The biggest gain came from doing less repeated work. Choosing a weak starting point made the first speedup look larger than its practical value.**

### A general mathematics library

Bismuth provides [Rust routines](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/README.md) for multiplying real and complex matrices, processing batches, solving systems and computing inverses. We added parallel scheduling, reusable memory and higher-precision checks that can reject a proposed answer and retry. Those checks apply to selected solvers. They do not certify every meson table.

| Work completed | Evidence on the Core i9-14900KF |
| --- | --- |
| General operations | At revision d168407, Bismuth led OpenBLAS on 100 of 110 standard cases. Removing differences in thread count, pivot strategy and precision left 90 wins in 96 cases. |
| Unseen inputs | It led on 44 of 64 new multiplications in both timing orders and 54 of 78 other calculations in a fixed order. The standard win rate did not carry over. |
| Large and uneven work | Two 2,048-square double-precision products fell from 202.03 to 40.63 ms. One tall product with 65,536 output rows fell from 224.98 to 164.58 ms. Both controls were earlier Bismuth builds. |

Sources include the [standard results](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/DOMINANCE.md), [unseen cases](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/BREADTH.md) and [experiment log](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/BENCHLOG.md) (rows 177–184). These are historical snapshots with different inputs. Counting wins gives a tiny operation the same weight as a costly one.

### A routine for the connected table

Three operators with seven profiles each give 21 choices per side. For one pair, multiply the sink operator, forward matrix, source operator and reverse matrix in that order. Add the diagonal entries of the product and negate the sum.

For each of 21 choices at either end, we multiply by the corresponding propagation matrix once. All 441 entries then reuse those 42 results. We arranged data for CPU reuse and let each worker finish small blocks locally. Applying simple weights only when needed cut the temporary space requested from the caller from 411.2 to 274.5 MiB.

The first shared version took **131.46 ms** on 24 cores. Computing every entry separately took **2,123.70 ms**. That is the source of the 16.15× result. OpenBLAS given the same sharing strategy took **98.23 ms** and beat us at that point. The separate method also had fewer timing samples.

In the final paired comparison, our previous build took **69.97 ms** and the current build took **62.49 ms** on the same input set. Peak process memory fell from **444.6 to 392.7 MiB**. On eight performance cores, a scheduling change cut the time from 124.86 to 92.92 ms in its own comparison.

See rows 185–196 of the experiment log. The CPU routine is in the Rust branch. The GPU and combined examples run separately.

## The CPU lead reverses at 1,300

**On repeated calls, Bismuth won every round at 800 × 800. At 1,300, both Intel oneMKL and OpenBLAS beat it in all three rounds. The first call alone would have led us to the opposite conclusion.**

### One table on 24 physical CPU cores

| Input and matrix side | Bismuth | Intel oneMKL | OpenBLAS |
| --- | ---: | ---: | ---: |
| Reconstructed · 800 | **62.492** | 93.298 | 100.420 |
| Generated · 800 | **62.016** | 91.236 | 98.230 |
| Generated · 1,300 | 373.879 | **325.726** | 354.139 |

Milliseconds per table after the first call. The fastest entry in each row is bold. Each test has three rounds, each with a fresh process. We used the same generator for both sizes and three distinct input pairs per size.

Against Intel on generated inputs, Bismuth used 32.0% less time at 800 and 14.8% more at 1,300. Against OpenBLAS it used 36.9% less and 5.6% more, respectively.

### Why the extra test mattered

The paper uses 200 spatial modes with four spin components, giving 800 rows. The [earlier project report](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium) also describes 325 modes. We kept 21 choices at each end and tested 4 × 325 = 1,300 with generated matrices. This tests a plausible size. We have no evidence the group runs this exact combination.

At 1,300 the first call took **428.43 ms** with Bismuth and **549.66 ms** with Intel. Summing the first call and the next three in each round gave median totals of **1,539.23 ms** and **1,518.47 ms** respectively. Intel recovered the initial gap within four calls in every round.

### The size limit is visible in the code

The [specialized CPU path](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/src/complex.rs#L855-L881) requires half the dimension to be between 256 and 512 and divisible by eight, among other checks. At 1,300 that value is 650. The general path runs instead. Peak process memory reached **2,618 MiB** for Bismuth and **1,488 MiB** for Intel. Both used about 1,086 MiB of temporary storage supplied by the caller. We still need to locate the extra memory and measure where the time goes.

The switch in code is confirmed. These timings do not establish how much of the loss it caused. A second way to multiply complex values, called 3M, was slower for both vendors at both sizes.

## When the GPU should work alone

**A graphics processor helped most when we gave it the right amount of work. Moving a job to the CPU helped with six independent tables and hurt when only three tables needed computing.**

### Two experiments with different inputs

The separate CUDA example keeps NVIDIA’s cuBLAS multiplication routines. We changed how the final 441 sums are computed so nearby answers share data. Both versions ran on the same RTX 5080, including the specified transfers to the GPU and copying the results back.

| Six returned tables | cuBLAS sum | Custom sum | Time saved |
| --- | ---: | ---: | ---: |
| All six computed | 209.79 | 150.88 | 28.1% |
| Three computed, three reused | 90.61 | 60.74 | 33.0% |

Repeated milliseconds for six outputs. Compare within each row. The second test also sends a more compact input, so the gap between rows includes preparation and transfer differences.

### Why scheduling matters

For some inputs, exchanging the two times lets us recover a second table by transposing the first and reversing the imaginary signs. We checked the required relationships before allowing reuse. Without that proof we compute both directions separately.

| Assignment | All six computed | Three computed |
| --- | ---: | ---: |
| GPU alone | 150.93 | **60.73** |
| One job on Bismuth, rest on GPU | **129.48** | 67.98 |
| One job on Intel, rest on GPU | 143.83 | 92.82 |
| One job on OpenBLAS, rest on GPU | 152.29 | 104.41 |

Repeated milliseconds. Each column has its own GPU-only control. A CPU job covers one direction on the left and one pair on the right. These mixed tests used the CPU build before the cancellation fix. Its results on the saved tables matched the corrected build.

For six independent tables, the final CPU build alone took 377.05 ms. Handling one job on the CPU saved **14.2%** versus the GPU alone. With three jobs, the CPU delayed completion. We also dropped a shortcut for the spin calculation after a trial took 75.51 ms versus 60.78 ms and a constructed example showed it could lose a term.

> The GPU example accepts one 800 × 800 layout. It cannot run the 1,300 case as supplied. Neither result predicts the speed of a program that already keeps its data on the GPU.

## What could make the result unusable

**Three questions remain open. Does the calculation match their conventions? Can it run where they work? Does it improve the result or the cost of obtaining it?**

### We have tested a reconstruction

We started with one [public 8⁴ test field](https://github.com/akio-tomiya/Gaugefields.jl/blob/556d63fde9e7cdd75d015dcb3a5f92117a6a5d6a/samples/measurements/conf_08080808.ildg), a simpler Wilson calculation and adjusted profile widths. The [Wuppertal study](https://arxiv.org/html/2603.20178v1#S2) used a 48 × 24³ ensemble called Em1 and measured the relevant propagation data on 4,080 configurations. Our three time pairs cannot establish agreement across that population. Loading the data, converting the team’s file formats and analyzing uncertainties could cost more time than we save.

In the reconstructed tests, every saved entry met the comparison tolerance. The largest absolute difference was about 4 × 10⁻¹⁵. In the generated size tests all 120 calls passed all 441 checks. The generated inputs use small, exactly representable fractions. They help us catch wrong indexing but rarely expose roundoff.

### A small part of an answer once disappeared

We constructed a sum in which two large real terms cancel and a small imaginary term should survive. The old CPU routine returned zero in 49 entries that should have been −i, the negative imaginary unit. The [correction](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/src/complex.rs#L906-L928) recovered all 49. It checks a narrow case involving real diagonal operators and a lost component. Other cancellations can still escape it.

We have yet to test whether errors change which states appear in a fit, their estimated energies or the uncertainty of those estimates. A table that passes a numerical check can still encode the wrong source convention or normalization.

### A library call is only part of the job

Our checker accepts a specific set of matrix forms. A change of basis can make an otherwise equivalent operator fail that check. Rejecting it prevents a silent change to the physics. An adapter still has to support the group’s actual representation, or explicitly leave the case to their code.

### The deployment gap is concrete

The group’s [2022 description](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium) names QCDlib, written in C with MPI for distributing work, and openQCD. Our interface is Rust. No integration into their software has been demonstrated. [Redstar](https://misportal.jlab.org/sti/publications/19818/attachments/4563/3592979.3593409.pdf) and [ConCorD](https://arxiv.org/abs/2611.36391) also address these calculations. We have no matched comparison with either or with the group’s present implementation.

The [2026 project allocation](https://www.gauss-centre.eu/results/large-scale-projects/gcs-large-scale-projects-call-35-2026-1) lists SuperMUC-NG Phase 1 and JUPITER Booster. [JUPITER uses Arm CPUs and NVIDIA Hopper GPUs](https://apps.fz-juelich.de/jsc/hps/jupiter/configuration.html). Our [x86 CPU code](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/src/ukr.rs#L1-L14) cannot run directly on those Arm processors. The separate GPU example needs a native build and validation there. We have tested neither system.

## The trial that would change our decision

**Start with a single saved input the group can keep on its own system. A useful negative result would be finding out, cheaply, that this step contributes too little to justify integration.**

### What we can do before asking for their time

- **Account for the 1,300 case.** Measure time and peak memory during preparation, matrix products and the final sums separately. Check whether worker buffers explain the extra memory. Retest on sizes either side of the current cutoff. Keep 800 as a control.

- **Choose a supported machine.** Prove the existing checker works in the intended environment. For an Arm target, budget for a native implementation or a standalone GPU build. Include time to convert the group’s data into our input format.

### The smallest fair comparison with the group

- **Locate the expensive step.** With the team, time one normal analysis and one rerun using saved matrices. Record how much time goes to generating data, reading it, building the table and extracting energies. Prioritize the stage that actually limits their work.

- **Check the same answer.** Use their current program as the reference. Start with one unaveraged table, both propagation directions and the operators in their actual order. Confirm units, signs, source conjugation and normalization. Compare every complex entry before any averaging. Disable reverse reuse until verified.

- **Time the same job.** Run both versions with the same resources and precision, alternating order. Report first use, repeated time, peak memory, data movement and total job time. Keep slower cases. Then repeat across representative inputs and compare fitted energies and uncertainties against criteria the team chooses.

### What to put on the record

For each run, keep a local input identifier, code revisions, machine and worker counts, reference values, maximum error, total seconds and peak memory. Include failed cases. Report both elapsed time and total computing hours so a shorter run using more hardware is visible.

### What would count as meaningful assistance?

> Recommend a pilot only if the answer agrees and the team saves enough total time or memory to justify maintaining the integration, or can run a useful calculation that was previously impractical. If the measured benefit disappears, give them the result and stop pursuing this route.

This trial is a proposal. We have no agreed production target or timing from Professor Knechtli’s team.

## How to check the evidence

**The final CPU measurements refer to Bismuth on the astra-interim branch. The latest library change is dcd4b7e. The tested source snapshot and demonstration kits are identified by e9cf828.**

### Run the small checker locally

Use the separate `bismuth-check.zip` on Linux x86-64 with Python 3 and NumPy. From the extracted directory, check the package and run the generated examples.

```bash
sha256sum --quiet -c SHA256SUMS
python3 client/selftest.py
python3 client/cancellation.py
```

For an authorized local test, save a NumPy archive with arrays named `forward`, `reverse`, `sink`, `source` and `reference`. The two propagation matrices must be square with the same even order. Supply the actual source operators after applying the group’s convention. The reference is the complex table before averaging.

```bash
python3 client/compare.py pair.npz --output checked.npy
```

Choose a new output filename. The checker accepts real diagonal operators, two equal blocks on the diagonal, or opposite blocks off the diagonal. It rejects unsupported structures. Its default allowed difference per entry is 10⁻¹⁴ + 10⁻¹² × |reference|. This is a software check. The group should set the scientific acceptance criteria.

### Read the measurements correctly

One host ran these tests, an Intel Core i9-14900KF with an RTX 5080. Each repeated time is the median of three process medians, each from three calls after a separately recorded first call, except the early historical controls. We rotated the order. Heat-related counters rose in some rounds. Small differences deserve another run.

The comparison programs scheduled independent work around single-threaded Intel oneMKL 2025.3 and OpenBLAS 0.3.34 calls. Both vendor libraries could be tuned differently. GPU tests requested double-precision emulation from cuBLAS 13.4.3. The library decides when to use it. Loading the data and verifying answers were outside the timers.

### Evidence to retain

The [experiment log](https://github.com/oussama-lassiri/bismuth/blob/e9cf828c495725b863945a401690766962cf9f49/BENCHLOG.md) records the implementation history. The final CPU gate passed 90 tests and checked 17 optimized routines for register spills. The separate `bismuth-flow.zip` contains the reconstructed inputs, source, full results and replay tools. The companion `Measurements.csv` includes the later generated size checks and all three round medians.
