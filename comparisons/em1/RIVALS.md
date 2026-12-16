# Comparison inventory · refreshed 16 December 2026

This refresh supplements the [existing per-family results](../RESULTS.md). A version
in a source link is a reproducibility target. It does not imply the package was
measured here or that it is the newest build on every platform.

| Path | Local coverage | Missing matched test |
|---|---|---|
| [Intel oneMKL](https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl/2026.html) 2026.2 (report runtime identifies itself as 2026.2.2) | LP64 GNU, two CPU table schedules and projections | Retest vendor threading, reusable preparation and full configurations on i9 and BUW |
| [OpenBLAS 0.3.34](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.34) (`e016600`) | 0.3.29 pthread, dynamic Cooperlake dispatch, two schedules and projections | Match 0.3.34, including its Level-3 concurrency fixes and LAPACK threading thresholds, on native AMD/Intel targets |
| [BLIS 2.1](https://github.com/flame/blis/releases/tag/2.1) (`caf0db6`) | Debian 2.1-1 pthread, projections and [both table schedules](DIGITS.md) | Native core choices and architecture-specific builds |
| [AMD AOCL](https://www.amd.com/en/developer/aocl.html) 6.0.0 | Not installed | AOCL-BLAS/LAPACK on Zen 4/5/6; especially its new C/ZGEMM skinny/small kernels and large DGEMM tuning |
| [ExBLAS ExDOT](https://github.com/riakymch/exblas/tree/856130ebcfe906f519a623d57d1359e744e29042) 856130e | Source comparison for exact reduction only | Match product range, rounding and exceptional behavior before testing the primitive and whole-table substitution |
| [faer](https://docs.rs/crate/faer/0.24.4) 0.24.4, [OxiBLAS](https://docs.rs/crate/oxiblas/0.2.4) 0.2.4 (18 November) | Historical results only | Native complex projection and full tables including packing, output ordering, thread budgets and memory |
| [openQCD](https://luscher.web.cern.ch/luscher/openQCD/index.html) 2.4.3 | Same-source SAP-GCR and a smaller deflation trial | Ns=28 and full RHS counts with setup and reuse on ample RAM |
| [DD-αAMG multiple RHS](https://arxiv.org/abs/2601.05816) | Literature only | Pin code and compare Wilson operator and solver separately, batched work and coarse space on x86 and Arm |
| [QUDA tagged 1.1.0](https://github.com/lattice/quda/releases/tag/v1.1.0) (`d2320dd`) | No GPU | Check v1.1.0 and record the actual current development SHA used. Match Wilson-clover, boundary, source order, stopping rule, multigrid tuning and setup |
| [NVIDIA cuBLAS 13.10.1](https://developer.nvidia.com/cublas-archive) (November 2026 archive entry) | Source inspection only | Pin exact library, toolkit, driver and algorithm; cuBLAS/cuBLASLt FP64 projection, concurrent-load correctness, RTX 5080, Hopper and multi-GPU |
| [AMD rocBLAS](https://rocm.docs.amd.com/en/latest/about/release-notes.html) 5.8.0 in ROCm 10.2 | Not installed | Native MI300/MI350-class FP64 GEMM, batched work, solver integration and multi-GPU; record hipBLASLt/Tensile selection |
| [Arm PL 26.07](https://developer.arm.com/community/arm-community-blogs/b/servers-and-cloud-computing-blog/posts/arm-performance-libraries-26-07-brings-open-source-components-new-bfloat16-blas-fresh-sparse-and-matrix-apis-and-better-performance) | No native Arm node | SVE/SME vector length, new open-source dense component, native OpenBLAS/BLIS, full GEMM and solver coverage. Report emulation separately |
| [Apple Accelerate](https://developer.apple.com/documentation/accelerate/blas-library) on macOS 26 | Not installed | Native Apple silicon BLAS/LAPACK 3.12 and ILP64; latency, power and unified-memory controls |


## Version snapshot · checked 16 December 2026

Primary release sources currently identify oneMKL 2026.2 (23 October),
OpenBLAS 0.3.34, BLIS 2.1, faer 0.24.4, OxiBLAS 0.2.4,
openQCD 2.4.3 and tagged QUDA 1.1.0. NVIDIA's cuBLAS archive lists 13.10.1
for November 2026. Platform-specific additions are AOCL 6.0.0 (10 November),
rocBLAS 5.8.0 in ROCm 10.2, ArmPL 26.07 and Apple Accelerate on macOS 26. A version check is inventory, not performance
evidence; every uninstalled entry remains an open matched cell.

The refreshed release notes change the next controls, not any ranking.
OpenBLAS 0.3.34 fixes Level-3 and GETRF concurrency races and changes several
LAPACK threading thresholds, so the existing 0.3.29/0.3.30 measurements cannot
stand in for a 0.3.34 concurrency, LU or solve result. BLIS 2.1 fixes a
threaded `gemmsup` use-after-free and updates Haswell and Firestorm kernels;
record the exact configuration and target instead of relying on the package
version alone. OxiBLAS 0.2.4 exposes parallel GEMM only through its opt-in
per-call path and labels its SME2 backend as released under emulation, with
preliminary M4 Pro unit checks. Keep QEMU and native Arm results separate.
The newest tagged QUDA release remains 1.1.0; a Hopper comparison must therefore
pin and report the tested development SHA rather than calling an unspecified
checkout current. NVIDIA's [cuBLAS patch notes](https://docs.nvidia.com/cuda/cublas-patch-release-notes/)
record a Hopper correctness failure for concurrent GEMM with nonzero beta that
was fixed in 13.1.2. Therefore a Hopper cell must pin the patch release and
include concurrent-load correctness; an unqualified CUDA 13 result is
insufficient. CUDA 13.0 Update 2 also reports Hopper SYRK/HERK improvements,
which opens matched symmetric/Hermitian cells but proves nothing about Em1.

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

## Controls from the Wuppertal workflow

The [Wuppertal dissertation, sections 2.3 and 3.4](https://elekpub.bib.uni-wuppertal.de/ubwhs/content/titleinfo/7244501/full.pdf)
identifies a deflated openQCD GCR solver with SAP and even–odd
preconditioning. It describes reusing each solution at every sink time,
forming local inner products in batches and overlapping a nonblocking MPI
reduction with work on the next source. Benchmark that complete schedule
against any distributed alternative. For Nt=48 and Nv=200 this means
4 × 48 × 200 = 38,400 source solves per configuration before any algorithmic
reduction. Record setup and communication separately as well as end-to-end.
Do not infer the specific version or runtime parameters from the thesis.
The 2.4.3 comparison remains a distinct requirement.

The same account exploits spin sparsity and discusses gamma-five Hermiticity
for triangular storage. A run reconstructed from one direction can suppress
reverse-solve mismatch and change cancellation. Keep it separate from
independently solved forward and reverse inputs. Cover disconnected traces,
temporal averaging and the larger operator basis separately from the 21×21
connected table. The checked paper and thesis did not supply the missing
report inputs or a verified matching ensemble download.

[BUW hardware documentation](https://pleiadesbuw.github.io/PleiadesUserDocumentation/hardware.html)
lists EPYC 7452 compute nodes and EPYC 7763 with A100 on GPU nodes.
Verify model, allocation, NUMA placement and software versions in each result.
An A100 run leaves Hopper open. A different BUW machine needs its own record.

## Revision 12 · solver, contraction and precision controls, 15 December 2026

This consolidates the additions referenced in the progress log. Source pins
are lookup targets. Measure independently on the same operator and allocation.

| Candidate | Pin or source | Required comparison |
|---|---|---|
| QPhiX | [81cf9a9](https://github.com/JeffersonLab/qphix/tree/81cf9a936bfc2bf9202f1fd0f7654da5d4fc48a3) | CPU Wilson–clover throughput, then solver with identical boundaries, setup, source count and independently measured full residual. Verify boundary support first. |
| Grid and GPT | [Grid 3232b43](https://github.com/paboyle/Grid/tree/3232b438f2cf729e515c185e2dbf29d7cc276bb7) and [GPT e538631](https://github.com/lehner/gpt/tree/e538631ca6e2b701ff1b11b34e8afbd5512e11af) | Record compatible builds and solver, layout conversion, multigrid construction, reuse, halo exchange, FP64 checks and memory per rank. |
| ConCorD | [arXiv 2611.36391](https://arxiv.org/abs/2611.36391) | Compare planning, common contractions and generated execution with all requested connected traces. Require operator/sign conventions and separate disconnected coverage. Paper-only lead. |
| OpenBLAS LP64 | [SciPy 0.3.30 SkylakeX](WIDTH_20261215.md), [CasADi 0.3.24 CORE2](precision/BUW_TESTS.md) | These numbers identify the bundled BLAS. Test both thread schedules. Separate plain vendor from vendor plus exact cancellation repair. Recheck on the original 0.3.34 host. |
| ozIMMU | [08eea92](https://github.com/enp1s0/ozIMMU/tree/08eea9231729d54dbfd92955f2cbfc21ec236856) | Compare splitting, range checks, fallback and recombination with a correctly rounded reference and total GPU time. |
| Adaptive Weight Encoding | [AWE v1](https://arxiv.org/abs/2609.24519v1) | Exact integer subproducts on FP4 hardware. Count scale selection, packing, full precision reconstruction, transfers and workspace. Do not equate exact integer products with correctly rounded complex traces. Blackwell is a separate hardware cell from Hopper. |

The FP4 work suggests testing weighted decompositions on projection residuals.
Require proofs for exponent spread, sign, underflow and cancellation, and a
native implementation before ranking. No GPU or new solver result follows
from the inventory. The CPU development runs cannot establish the original
Intel gate or a ranking on Wuppertal hardware.
