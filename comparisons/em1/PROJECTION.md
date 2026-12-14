# CPU projection and GPU transfer experiments

[Draft #3](https://github.com/oussama-lassiri/bismuth/pull/3) 54fbd4528fcec3031f43ef49d1504ea54a563485.
One Bismuth file, 111 added lines including the [new test](paneltest.log).
Reuses the PR 1 three-column kernel, packs B in groups of four, scans each A tile
once for range safety, uses the same reduction order and delays output until all
panels pass. Limited to x86-64 AVX2/FMA, column-major complex double, A conjugate
transpose, B normal, alpha one, beta zero, m from 32 to 2048, n from 1 to 8, k above
2048. Other calls keep their original path. No new vendor dependencies.

## Use actual solution components

The same openQCD solution file was produced twice (hash in [solver inventory](solver.sha256)).
Use all four complex spins, gather all spatial sites in lexicographic order, and project
onto the 200 seeded vectors generated at t=16 and t=24. The 41472 × 200 complex basis
has the report generator and the inputs have the report gauge checksum. This one RHS
was solved locally. The basis is random orthonormal. There is no physical ensemble here.

[Final run](repeat.csv) on two EPYC CPUs 5–6, four fresh processes per engine per cell,
alternating order with rotation. Median of three warm calls per process and then median
across processes, ms. [Raw preliminary run](projection.csv) includes a rejected extension.
Both include the separate first call, peak RSS and unsigned checksums. Projection time
excludes extracting and loading the fields. All output entries pass the 1e-12 relative
test against NumPy extended precision. Original and draft checksums are identical.

| Sink | Columns | Original | Draft | oneMKL | OpenBLAS | BLIS |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 4 spins | 48.45 | 14.32 | 20.18 | 12.35 | 22.95 |
| 24 | 4 spins | 41.80 | 8.64 | 17.16 | 11.35 | 20.98 |
| 16 | 4 spins + 1 random | 45.51 | 20.69 | 19.43 | 13.15 | 21.58 |
| 24 | 4 spins + 1 random | 45.92 | 18.39 | 19.33 | 14.07 | 18.46 |

The four-spin process peak fell from 144696 to at most 133944 KiB. Concurrent
work on other cores and shared memory bandwidth affect this comparison. One
deflation attempt elsewhere on the host was stopped for low memory. Exclude these
numbers from acceptance. Rerun quietly before deciding. OpenBLAS still has a
clear advantage on width five and the four-column ordering varies between runs.

Reject the [64-column extension](panel.py) for now. Four actual spins plus 60
synthetic columns were slightly slower than the original and well behind OpenBLAS
on both slices. Test wider SIMD blocking, a separate algorithm for one column,
complete 16-solution inputs and width 6–8 throughput before approval. The draft
does not satisfy the original i9 hardware gate or complexity tax yet.

## GPU trial, no CUDA timings

The report code streams a source slice and all 48 sink slices per group when
the whole basis exceeds 512 MiB. This is 2450 uploads or 325,140,480,000 bytes
at 50 groups of 16. The earlier traffic model counted only sink uploads.
[Comparison generator](gpu_trial.py) applies to a checksum-pinned disposable GPU
source. It keeps the source and a fixed prefix, streams remaining slices through
one slot and reverses the order on alternate groups. A failed allocation retries
one slot. There are no changes to solver math, projected output indices or precision.

[CPU index simulation](schedulecheck.log) covers every source and capacity from
1 through 64 time slices, five groups each, 89440 combinations. It checks slot
contents at every use and visits each sink once per group. With 512 MiB total
basis capacity four slots fit here. The resulting 2204 uploads move 292,493,721,600
bytes. One-slot fallback moves 318,504,960,000 bytes. The 24-slot scenario needs
3,185,049,600 bytes for basis storage alone. Larger budgets can cause allocation
pressure. Bytes provide no evidence of time saved or successful GPU execution.

The first schedule check used no CUDA compiler or device. A later [cross-build and grouped download trial](GPU.md) compiled for SM 90 and SM 120. Device testing is still open.
Measure actual transfer bytes, stream synchronization, free memory and every RHS
residual before and after the change. Check the original convergence and worst
perambulator errors for both masses and boundaries. Match QUDA Wilson-clover,
mixed precision and multigrid at the same tolerance and with identical setup
accounting. The RTX 5080, Hopper and multi-device paths are still open.

## Widths 1–8 follow-up on draft #3

[Per-cell summary](width-summary.csv), [all 320 fresh processes](widths.csv),
[executable hashes](widths.sha256). The first one through four columns are the
corresponding spin components. Wider calls add seeded random columns. Same
41,472 rows by 200 columns, two CPUs, three warm calls after one cold call,
four forward and reversed orders per engine, same gauge input and two sinks.
The original comparison harness only accepted widths 1–5 and 64. Keep the
[interrupted first partial run](early-widths.csv) separate. The complete run
rebuilds every engine with the same widened input check.

All per-entry errors were below 3e-13 against extended precision. Every draft
output matched original bits. The draft reduced the median for all 16 cells
relative to the old Bismuth binary. It trailed the fastest passing vendor in
14 cells. BLIS had the best vendor median for the first spin at t=16.
OpenBLAS had the best vendor median in the other 15 cells. At t=16 the draft
was within 2% of OpenBLAS for widths two and three. Relative order at width
four changed between studies. These are shared-host observations. Repeat on
a quiet host, especially where positions change or timing differences are small.

[AVX2 precheck trial](scan.py) kept the same value limits. [128 runs](scans.csv)
and [summary](scan-summary.csv) show mixed results including 21.49 vs 13.55 ms
at t=16 width seven. Reject the substitution. A single-column kernel still
needs to avoid calculating three unused lanes. Width five pays for a second
four-lane tile. Preserve exact reduction order while testing alternatives.
