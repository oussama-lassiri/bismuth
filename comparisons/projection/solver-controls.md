# What would establish a solver or projection improvement?

The [Wuppertal workflow](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium)
spends most fresh computation on inversions. The [group's published method](https://arxiv.org/pdf/2205.11564#page=4)
uses deflation and two-grid improvements. Reanalysis of stored operators and perambulators
is a separate workload. The December report used synthetic fields. The connected checkout
lacks the report's revision, solver, harness, gauge fields and saved propagators.
The [CPU projection tests](narrow/README.md) cannot establish a change to that pipeline.

## CPU comparisons to reproduce

- Pin the software revisions, compiler and flags. Compare the same physical cores, rank layout,
  affinity, NUMA policy and concurrent load. Record clocks, temperature and throttle counters before
  and after each run. Keep the report's throttled i9 results separate. Do not adjust thermal limits.
- Repeat openQCD 2.4.3 ms4 at 24 ranks (6 × 2 × 2 × 1), then tune both sides separately with
  validation on new sources. Include [SAP+GCR and deflated SAP+GCR](https://luscher.web.cern.ch/luscher/openQCD/index.html)
  at both masses and boundaries. Charge construction and refresh of the deflation space.
  At the report's periodic light rates, 70 seconds of setup divided by 4.689 − 3.170 seconds
  per RHS equals 46.1 RHS. From 47 RHS the deflated option would be ahead of Bismuth
  if that setup remained reusable and the measured rates held. This is a crossover estimate only.
- Profile stencil evaluation, subdomain solves, orthogonalization, coarse work and reductions.
  Include independent solves, shared stencil reads across RHS and [DD-αAMG multiple RHS](https://arxiv.org/abs/2601.05816).
  Record convergence per source, inactive lanes, restarts, communication and memory. Report solve
  only, projection only and complete time from the same inputs to the same output.

## GPU experiment to run on a native device

[Traffic model](basis_traffic.py), one source time with 800 equations, groups of 16.
Each uncompressed basis slice has 3 × 24³ × 200 complex doubles, 132,710,400 bytes.
Keep a fixed subset on device for all 50 groups. Stream remaining panels using separate
buffers. Evicting everything on each cyclic scan can lose reuse even with a large cache.

| Extra budget after staging and reserve | Fixed slices | Basis bytes sent, decimal GB |
|---:|---:|---:|
| 0 | 0 | 318.505 |
| 512 MiB | 4 | 292.494 |
| 2 GiB | 16 | 214.460 |
| 3 GiB | 24 | 162.438 |
| 6 GiB | 48 | 6.370 |

The report's device peak leaves about 3.63 GiB before safety margins and other workloads.
Full residency would exceed that headroom. Even partial residency needs actual allocation
and lifetime checks. Profile copy bytes, overlap, FP64 kernels, synchronization, solver buffers,
and final transfers independently. Retry streaming if allocation fails. Test exact FP64 data
first. Include matched [QUDA Wilson-clover and adaptive multigrid](https://lattice.github.io/quda/)
with initialization and reuse, and cuBLAS for projection. No hardware run is implied.

## Acceptance evidence still missing

Recompute the original operator residual in f64 for every RHS, including the worst case.
Match gauge links, clover convention, boundaries, source normalization and stopping norm.
The reported 1e-10 residual criterion cannot certify 1e-12 forward accuracy. Repeat at tighter
tolerances, especially periodic light where the reported perambulator discrepancy reached
2e-12 relative to the largest entry. Check componentwise errors, exact zeros, independently
solved reverse propagators and γ₅ symmetry. Keep the full 441 and 2646 entry checks without
an absolute floor. Include genuine fields, the full operator basis, disconnected contractions,
glueball mixing, full configurations, distributed reductions and native Grace/Hopper.
