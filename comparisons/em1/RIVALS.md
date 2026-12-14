# Comparison inventory · 14 December 2026

This refresh supplements the [existing per-family results](../RESULTS.md). A version
in a source link is a reproducibility target. It does not imply the package was
measured here or that it is the newest build on every platform.

| Path | Local coverage | Missing matched test |
|---|---|---|
| [Intel oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html) 2026.2.2 | LP64 GNU, two CPU table schedules and projections | Retest vendor threading, reusable preparation and full configurations on i9 and BUW |
| [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/releases) | 0.3.29 pthread, dynamic Cooperlake dispatch, two schedules and projections | Match report 0.3.34 and check native AMD/Intel targets |
| [BLIS](https://github.com/flame/blis/releases) | Debian 2.1-1 pthread, projections and [both table schedules](DIGITS.md) | Native core choices and AOCL-BLIS on AMD |
| [ExBLAS ExDOT](https://github.com/riakymch/exblas/tree/856130ebcfe906f519a623d57d1359e744e29042) 856130e | Source comparison for exact reduction only | Match product range, rounding and exceptional behavior before testing the primitive and whole-table substitution |
| [faer](https://docs.rs/crate/faer/0.24.4) 0.24.4, [OxiBLAS](https://docs.rs/crate/oxiblas/0.2.4) 0.2.4 | Historical results only | Native complex projection and full tables including packing, output ordering, thread budgets and memory |
| [openQCD](https://luscher.web.cern.ch/luscher/openQCD/index.html) 2.4.3 | Same-source SAP-GCR and a smaller deflation trial | Ns=28 and full RHS counts with setup and reuse on ample RAM |
| [DD-αAMG multiple RHS](https://arxiv.org/abs/2601.05816) | Literature only | Pin code and compare Wilson operator and solver separately, batched work and coarse space on x86 and Arm |
| [QUDA](https://github.com/lattice/quda/releases) | No GPU | Check v1.1.0 and record the actual current development SHA used. Match Wilson-clover, boundary, source order, stopping rule, multigrid tuning and setup |
| [NVIDIA cuBLAS](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) | Source inspection only | Pin library and driver versions, cuBLAS and cuBLASLt FP64 projection, RTX 5080, Hopper and multi-GPU |
| [Arm PL 26.01](https://developer.arm.com/community/arm-community-blogs/b/servers-and-cloud-computing-blog/posts/what-s-new-in-arm-performance-libraries-26-01) | No native Arm node | Check release at run time, SVE vector length, native OpenBLAS/BLIS, full GEMM and solver coverage. Report emulation separately |

## Match the scientific workflow

The [2026 charmonium paper, section II](https://arxiv.org/pdf/2603.20178)
reuses precomputed perambulators and elementals. It describes 200 distillation
vectors and 4080 configurations with perambulators. A fast solver would matter
to new production. For the existing analysis, measure reading the saved data,
operator construction, contractions, assembly and analysis separately. Never
extrapolate solver speed to the whole analysis. Include end-to-end cold and
repeated analyses, alternative operator sets, I/O, allocation, precision and
memory. Check the [later operator study](https://arxiv.org/abs/2609.37723)
for additional workloads before freezing an operator list.

For cancellation, compare a rigorous error filter or a short floating-point
expansion followed by exact accumulation of all remaining terms. See
[Ogita, Rump and Oishi](https://doi.org/10.1137/030601818). A smaller estimated
error alone cannot replace a required exact result. Include true zero, signed
zero, widely separated powers, overflow and subnormal components, early and
late cancellation and asymmetric source banks.

All unmatched f32/f64 and complex layouts, transposes, strides and scalars,
shape boundaries, batching, symmetric/triangular operations, factorizations,
pivoting, solves, inverses, refinements, memory, latency, throughput, concurrency,
scaling and full application workloads remain open. There is no overall score.
