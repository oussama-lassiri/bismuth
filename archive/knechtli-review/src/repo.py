from data import *
import sys
repo=Path(sys.argv[1]).resolve()
baseline='## 2026-12-13 · Local projections, diagonal cancellation and a faster GPU example'
st='## 2026-12-13 · Bismuth and the Wuppertal calculation'
bench_head='## Two sizes for one connected table'
hand="""## 2026-12-13 · Bismuth and the Wuppertal calculation

**We have made a specific calculation faster on our machine. We have no measured saving for Professor Francesco Knechtli’s team.** Our next decision should depend on whether this calculation costs the group enough time to justify integrating Bismuth.

This assessment covers `astra-interim` at `e9cf828` (library change `dcd4b7e`). The [size comparison](BENCHLOG.md#two-sizes-for-one-connected-table) adds measurements on the same source. The CPU routine is part of the Rust library. The GPU and combined CPU/GPU programs are separate examples.

### Where Bismuth fits

In [Equation 9 of the Wuppertal study](https://arxiv.org/html/2603.20178v1#S4.E9), 21 choices at the source and 21 at the sink give 441 complex answers per time pair. Bismuth takes two prepared propagation matrices and both sets of operators. It returns the connected part of the table before averaging. It leaves out data generation, disconnected contributions, the separate glueball calculations and the fits used to extract particle energies.

The team’s [2022 computing report](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium) describes QCDlib, written in C with MPI, and openQCD. They identified solving the Dirac equation as the most expensive step in that earlier calculation, with 38,400 solves per configuration. Our dense solvers do not perform that step. Our best opportunity is reanalysis of existing data, as in the [2026 study](https://arxiv.org/html/2603.20178v1#S2). We do not know the cost breakdown of their current workflow.

### What we built

| Work | What we learned |
|---|---|
| [Dense linear algebra](README.md) | Real and complex multiplication, batches, factorizations, solves, inverses and selected higher-precision checks. [At d168407](DOMINANCE.md) Bismuth led OpenBLAS on 100 of 110 standard cases. Restricting the comparisons to matching thread budgets, pivot strategy and precision left 90 of 96. |
| [Broader tests](BREADTH.md) | On unseen sizes we led in both timing orders for 44 of 64 multiplications, and in 54 of 78 other calculations with fixed order. These counts give every case equal weight regardless of time spent on it. |
| Large and irregular work | Sharing workers across a few large products, reusing a common matrix, bounding the active rows and handling incomplete tiles helped specific workloads. Two double-precision products of side 2,048 fell from 202.03 to 40.63 ms against an earlier Bismuth build. See BENCHLOG rows 177–184. |
| [Connected tables](src/complex.rs#L855-L881) | Compute 42 intermediate products once and reuse them across all 441 entries. Share prepared inputs, apply simple weights during the final sum and finish small blocks on the same worker. Rows 185–196 record the progression. |
| Numerical checks | The final gate passed 90 tests and checked 17 optimized routines for register spills. A [targeted correction](src/complex.rs#L906-L928) restored 49 imaginary components lost to cancellation in a constructed case. It covers a narrow class of diagonal pairs. General cancellation and effects on fitted energies remain open. |

The early **16.15×** result compared 131.46 ms with 2,123.70 ms when computing entries separately. OpenBLAS with the same reuse strategy took 98.23 ms and beat that first implementation. In the latest paired comparison, our previous build took 69.97 ms and the new build took 62.49 ms. Peak process memory fell from 444.6 to 392.7 MiB.

### Where the advantage ends

| One table on 24 CPU cores, repeated time | Bismuth | Intel oneMKL | OpenBLAS |
|---|---:|---:|---:|
| Reconstructed 800 × 800 | **62.492 ms** | 93.298 ms | 100.420 ms |
| Generated 800 × 800 | **62.016 ms** | 91.236 ms | 98.230 ms |
| Generated 1,300 × 1,300 | 373.879 ms | **325.726 ms** | 354.139 ms |

- **Inputs.** The reconstruction uses a [public 8⁴ sample](https://github.com/akio-tomiya/Gaugefields.jl/blob/556d63fde9e7cdd75d015dcb3a5f92117a6a5d6a/samples/measurements/conf_08080808.ildg), a simpler Wilson calculation and adjusted profile widths. The group measured propagation data on 4,080 configurations of the 48 × 24³ Em1 ensemble. The generated examples test sizes and indexing. Neither gives us the group’s scientific reference.
- **Size and memory.** At 1,300 our first call was faster, but Intel led by the end of four calls in every round. Bismuth used 14.8% more time per repeated call and 76% more peak process memory. Half the dimension is 650, above the 512 limit of our specialized schedule. We need to distinguish the cost of the general path from allocation, copying and other effects.
- **Accelerators.** Six independent tables took 129.48 ms with one on the CPU and five on the GPU, versus 150.93 ms on the GPU alone. Where a checked symmetry allowed three results to be reused, the GPU alone won, 60.73 versus 67.98 ms. These are separate workloads. The examples require the 800-sized layout. See [the full comparison](BENCHLOG.md#connected-meson-replay-after-row-196).
- **Deployment.** The [2026 allocation](https://www.gauss-centre.eu/results/large-scale-projects/gcs-large-scale-projects-call-35-2026-1) lists SuperMUC-NG Phase 1 and JUPITER Booster. Our [x86 implementation](src/ukr.rs#L1-L14) cannot run directly on [JUPITER’s Arm CPUs](https://apps.fz-juelich.de/jsc/hps/jupiter/configuration.html). We have no native run there or on SuperMUC-NG. We have no matched comparison with their current program, [Redstar](https://misportal.jlab.org/sti/publications/19818/attachments/4563/3592979.3593409.pdf) or [ConCorD](https://arxiv.org/abs/2611.36391).

### How to decide whether to proceed

The reconstructed CPU test leaves just **30.81 ms per table** before extra integration work erases the advantage over Intel. If the step occupied 10% of the original job, a 33% saving there would shorten a 100-minute run by about 3 minutes 18 seconds before overhead. The 10% is illustrative. The group’s actual share is unknown.

1. Measure time and peak memory by stage at 1,300 and near the size cutoff. Keep 800 as a control. Establish a build that works on the intended machine.
2. With the team, identify the costly stage on a full run and on a rerun with prepared data. Compare one saved, unaveraged table locally against their existing code. Check both propagation directions, signs, source conjugation, operator order and normalization. Keep reverse reuse off until the relationship has been verified.
3. Alternate both implementations on the same hardware and precision. Count conversion, transfers, first use, repeated calls, peak memory, total elapsed time and computing hours. Check representative data and fitted energies and uncertainties against criteria set with the team.
4. Proceed only if agreement holds and the team gains enough time, memory or scientific reach to justify maintaining the integration. If the advantage disappears in the full job, report that finding and redirect the effort.

### Reproduction materials

In the coordinator’s `persistent/` directory, `knechtli-review/` contains the printable report, editable versions and `Measurements.csv`. The two-size records are in `options325/`. The standalone `flow/bismuth-check.zip` checks user-supplied matrices locally. The separate `flow/bismuth-flow.zip` contains the reconstruction and replay tools. Neither archive includes the group’s private data.

After checking the standalone archive against its SHA-256 sidecar, extract it on Linux x86-64 with Python 3 and NumPy. Run `python3 client/selftest.py` and `python3 client/cancellation.py`. For an authorized input with `forward`, `reverse`, `sink`, `source` and `reference` arrays, run `python3 client/compare.py pair.npz --output checked.npy` with a new output filename. The default per-entry tolerance is `1e-14 + 1e-12 × abs(reference)`. Scientific acceptance needs a separate assessment.
"""
methods=[('Current','Bismuth'),('mkl','Intel oneMKL'),('ob','OpenBLAS'),('mkl3','Intel oneMKL 3M'),('ob3','OpenBLAS 3M')]
records=[]
for n in ('800','1300'):
    for k,label in methods:
        v=gen[n][k]
        records.append(f"| {int(n):,} | {label} | {v['cold']:.3f} | {display(n,k)} | {v['ms']:.3f} | {v['batch4']:,.2f} | {v['rss']:,.1f} |")
bench=bench_head+"""

On 13 December 2026 we tested `e9cf828` on a Core i9-14900KF with 24 physical CPU cores. This supplemental experiment changes no library code. It asks whether the lead in the [reconstructed example](#connected-meson-replay-after-row-196) persists on the same kind of generated inputs at two sizes.

[The 2026 paper](https://arxiv.org/html/2603.20178v1#S2) uses 200 spatial modes. The [earlier project report](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium) also describes a 325-mode setup. With four spin components the matrix sides are 800 and 1,300. We kept seven real diagonal, seven Cross and seven Paired operators on each side in both tests. The 325-mode, 21-operator combination is a scaling test we chose. Its use by the group is unconfirmed.

Each round uses a fresh process for each method and one common input pair. Each process times a first call, including workspace growth, and three repeated calls with reusable workspace. Input loading and verification occur outside the timer. We rotated the five methods across rounds. The three round figures are medians of repeated calls. First, repeated and peak memory columns report medians across the three processes. Four calls is the median of each process’s actual sum of four calls. All times are milliseconds. Memory is the process peak in MiB, including input and scratch storage.

| Side | Method | First | Three round medians | Repeated | Four calls | Peak MiB |
|---:|---|---:|---|---:|---:|---:|
"""+'\n'.join(records)+"""

At 800 Bismuth used 32.0% less repeated time than Intel and 36.9% less than OpenBLAS. At 1,300 Bismuth used 14.8% more than Intel and 5.6% more than OpenBLAS. Both rankings held in each round. At 1,300 the four-call gap to Intel was smaller, with totals of """+ ', '.join(f'{v:,.2f}' for v in gen['1300']['Current']['four'])+' ms for Bismuth against '+', '.join(f'{v:,.2f}' for v in gen['1300']['mkl']['four'])+""" ms for Intel. Heat-related counters advanced during testing. The close four-call margins warrant more runs before extrapolation.

At 1,300 both Bismuth and the Intel control reserved 1,085.8 MiB of caller workspace. Bismuth’s peak process memory was 75.9% higher. The [specialized schedule](src/complex.rs#L869-L880) requires half the side to be in 256–512 and divisible by eight. Half of 1,300 is 650, so this test used the general route. The measurements do not separate the costs of memory allocation, worker scratch, packing and arithmetic.

The vendor controls use the MC1 outer schedule with one thread inside Intel oneMKL 2025.3 or OpenBLAS 0.3.34. The ordinary and 3M variants call `cblas_zgemm` and `cblas_zgemm3m` respectively. The Rust API uses its released scheduling choices. These are comparisons with specific programs on one machine.

The reference uses full matrices in NumPy backed by OpenBLAS, independent of Bismuth’s block calculation but sharing a library with the OpenBLAS control. The seeded generator uses small binary fractions. All 120 calls passed all 441 checks. The archived results from the first repeated call in each process match the 13,230 reference entries including repetitions byte for byte. This test has little sensitivity to realistic rounding errors.

The coordinator retained `persistent/options325/` with the generator, hashes, dense references and raw measurements. From there run `sha256sum --quiet -c CHECKSUMS`, `python3 verify.py 800` and `python3 verify.py 1300`. The 800 measurements are under `calibration/case/scale/`, the 1,300 measurements under `scale/`. See `summary.json` for the individual calls.
"""
for name,start,after,s in [('HANDOFF.md',st,baseline,hand),('BENCHLOG.md',bench_head,'## Killed hypotheses',bench)]:
    path=repo/name
    old=path.read_text()
    assert old.count(after+'\n')==1
    if start in old:old=old[:old.index(start)]+old[old.index(after+'\n'):]
    path.write_text(old.replace(after+'\n',s.strip()+'\n\n'+after+'\n',1))
