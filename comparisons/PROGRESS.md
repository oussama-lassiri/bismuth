# Performance work and open comparisons

## 14 December 2026 · Matched Dirac replay and rejected CPU paths

[Full report, raw timings and exact trial patches](em1/DIRAC_REPLAY_20261214.md).
On the generated open-boundary four-source control, openQCD 2.4.3 SAP+GCR
remained 1.25–1.35× faster in both fresh-process orders: 18.56–19.60 seconds
against 24.55–25.09 seconds for the combined Bismuth drafts. Every exported
solution passed an independent full Wilson–clover residual check.

Matched openQCD deflation reduced the solve timer to 4.23 seconds per source,
but the fresh process took about 113 seconds including construction and its
sampled aggregate rank high-water memory reached 6,365,608 KiB. At the observed
0.41–0.67 second saving per reused source, setup amortizes only after roughly
140–232 sources on the same operator.

Reject three Bismuth experiments: sequential compact solves halved memory but
lost decisively at two and four sources; the existing scalar SAP FGMRES took
62.95 seconds for one source; and eager full-link caching added about 182 MiB
without a repeatable 3% win. Production is unchanged. Next profile and vectorize
the hot f32 W=8 Schur operator around a full four-source lane layout, then
repeat 2/4/8/16 sources and the original i9 gate. This is generated-field
evidence, not a genuine Em1 result. Real configurations, thermal counters,
native Arm/Hopper, QUDA and distributed runs remain open.

## 14 December 2026 · Main integration and acceptance replay

PR #5 merged into main at `ebfb993`. Standalone Cargo and C ABI builds
passed without a vendor installation. The main audit records which work
can move independently of the original i9 performance gate.

[Combined draft measurements and reproduction details](main_review/README.md).
The numerical stack passed 108 release tests. It was 5.72–6.63× faster
than main on a generated 800 table, with all 441 entries passing the
1e-12 tolerance. The sampled faster vendor schedules missed one or two
entries each. The 1300 control kept identical bytes in both run orders.
The four-source Dirac replay saved about 486 MiB versus main.
OpenQCD 2.4.3 SAP+GCR led both generated-field orders. Deflation, genuine
Em1 data and matched GPU and multi-node tests remain open.

[Draft #6](https://github.com/oussama-lassiri/bismuth/pull/6) isolates the
refinement fix on current main. The patched solver passed all 90 mixed-scale
holdouts that exposed silent loss of small right-hand sides in main.
The original i9 performance and complexity checks are pending.

## 14 December 2026 · Rejected operator-panel regrouping

[Raw samples and decision](em1/PANEL.md). GP=1 lost all four 1300 orders.
GP=4 improved three 1300 orders but lost one, then lost three of four orders
on an unseen size-800 profile input. All captures were byte-identical and both
tested sources passed 61 release tests. Reject both variants and keep GP=2.
No production source, original Em1 timing, vendor ranking or hardware gate
changed.

## 14 December 2026 · Recovering December benchmark inputs

[Hashes, checks and extraction instructions](em1/RECOVERY.md). Both gauge
files match the run manifest. The first CPU source matches the prior solver
record. Two preparations reproduced 27 files locally, including all 14
operator files. All six 1300 files also match the BUW 3.1 generator.
The next step for the 800 table is recovering seven independent GPU matrix
blocks from the original host and comparing the original operator hashes.
Keep the independently solved single reverse. The genuine Em1 ensemble
requires separate access through the authors. No new table timing or gate
result. All prior accuracy failures and comparison gaps remain open.

## 14 December 2026 · Shared exact trace tiles and projection failures

[Results, raw samples and proofs](em1/DIGITS.md) for #2 at
9dcb75b0bbc9c9061cbc7ed542be4ccc2bc49c14. The numerical source at e4fd7cb
passed 104 release tests and 8,192 independent integer comparisons. A further
benchmark preflight passed. No frozen changes or merges. On four EPYC CPUs
the perturbed synthetic 800 took 665–857 ms vs 2,036–2,208 ms at a2abe38.
All 441 passed. BLIS or oneMKL still led each order. Six tables took
3.09–3.64 s and still fail 2/2646. Size 340 has another proven error floor.
The partial trace test misses cancellation inside the operator product.
[108 release tests](em1/digit-stack.log) passed with #2 d95e006
(docs only since 9dcb75b), #3 54fbd45 and #4 8306d74 in a disposable copy.

[Phase measurements and rejected work](em1/DIGITS.md) put operator products
at 460–479 ms, exact checks at 111–115 ms on the perturbed 800. Reject the
unrolled local kernel. It improved all four singles but cost 14% on both
batches and regressed both controls. Six more orders at 416 split 3–3 vs
the prior draft. The 1300 rating remains mixed across all orders. Row norms
caught the first single-path holdouts but missed simultaneous losses on many
paths. Even the two-axis screen missed 56 errors. A separate compensated
reprojection of all pairs recovered all 84 constructed errors while keeping
the original output. No selective screen certifies accuracy.

Next measure packing, kernel and writeback costs independently. Try reusing
packed operands without changing the order of arithmetic or imbalance tests.
Check operand residuals against independent references, include dense multi-path
cases and keep the original cancellation behavior. Repeat on quiet physical
cores. The CPU v3 pilot passed only a local one-core smoke test.
Obtain the native GPU files and repeat with the original build, temperature
records, complexity and hardware gates. The 4525.449 vs 95.638 ms report
remains unreproduced. [Solver, deflation](em1/SOLVERS.md), [GPU, QUDA](em1/GPU.md),
real ensembles, full operators, Arm, Hopper, distributed work and the broader
[competitor matrix](em1/RIVALS.md) remain open. No comparative acceptance.

## 14 December 2026 · Dirac residuals and BUW validation

[Previous combined tests](em1/README.md) covers #2 a2abe38, #3 54fbd45 and
#4 8306d74 together. [105 release tests](em1/integrated-scale.log) passed.
[Tiny right-hand sides](em1/SOLVERS.md) now give finite residuals in all 60
cases and 36 meet tolerance, up from 12. The earlier speed and memory results
predate the scaling correction. Light and charm checks on the two seeded
slices show that full solve tolerance alone cannot certify individual projections.

Next obtain both native periodic charm exports and verify every RHS, the six
tables and the 1300 control with [the matched workflow](em1/GPU.md). Repeat
on the gated CPU with thermal evidence. Preserve the locked cancellation
component and investigate operand error separately. Ns=28 deflation, QUDA,
native Arm and Hopper, distributed solves, genuine ensembles and full coverage
remain open. None of the four drafts is accepted or merged.

## 14 December 2026 · Corrected verifier and exact error floor

[Current report evidence](em1/README.md) supersedes the older #2 figures below.
Head a2abe3897666962c395d8613ec0f252960e29bbf keeps the original Cholesky
reductions after a 39–48% regression on extreme inputs. Combined 104 release
tests passed with #3 and #4 in a disposable copy. No gate pass or merge.
Six synthetic tables took 10.60–10.63 s and retain both strict errors.
On the passing perturbed synthetic 800 case oneMKL still takes 459–470 ms
vs 2111–2184 ms for #2. The 1300 ranking reversed. Keep both orders.

[Exact fractions](em1/dyadic.csv) prove four of five synthetic misses are
unavoidable if protected components stay fixed. A separate compensated
projection followed by exact accumulation passes all 6174 entries tested.
Keep it experimental. Next check adversarial cancellation inside one chunk,
measure correction cost and obtain the actual Stage 3 forward and reverse
files with hashes. Repeat on the original node with thermal counters and
the accepted binary. Verify Ns=28 and all sources with adequate memory.
[Reproduction](em1/REPRODUCE.md) includes the private CPU pilot checksum.

## 14 December 2026 · Report source recovered, three independent drafts

The earlier missing-commit notes are superseded. Report 4c86b70, main e7d156f,
D07b 2934ee7 and bench/knechtli-em1 a62b6a0 are accessible. The numerical source
matches astra-interim ffa60e1. PR 1 is an older numerical line. Keep its evidence
separate. [Versions, build and commands](em1/REPRODUCE.md), [rivals and open
scope](em1/RIVALS.md). No accepted i9 binary, thermal logs here or gate pass.

- [#2](https://github.com/oussama-lassiri/bismuth/pull/2) at 2576601.
  [Table checks](em1/TABLES.md). Exact verification used 96.6% of one synthetic
  800 call. Identical outputs, 11.46–11.85 s down to 2.92–3.03 s there and
  70.93–72.27 s down to 19.42–19.85 s for six. The strict misses remain.
  An experimental partial-sum screen followed by compensated reprojection found
  five misses among 5292 outputs. Seven entries were reprojected. Keep out of
  production until the original exact corrections and all ranges are protected.
  Native 1300 generator passed all entries twice. Preserve the inverse checks.
- [#3](https://github.com/oussama-lassiri/bismuth/pull/3) at 54fbd45.
  [Projections and GPU](em1/PROJECTION.md). Reused the verified four-spin
  openQCD solution. Limit the second packed panel to widths through eight.
  Reject extending this kernel to 64. Width five loses to OpenBLAS.
  GPU basis schedule simulated only. Validate on native hardware.
- [#4](https://github.com/oussama-lassiri/bismuth/pull/4) at c840aaa.
  [Solver checks](em1/SOLVERS.md). Both generated gauge hashes match the report.
  Aligned openQCD 2.4.3 ms4 with the same basis columns and checked saved solutions.
  Four open charm sources saved 486 MiB. openQCD remained faster. Reject switching
  automatically to the single solver. Ns=28 ran short of memory twice. Ns=12
  took 80.68 s setup plus 15.7 s to solve one periodic light source.

**Next.** Run the private BUW CPU kit v2 on quiet allocated nodes. Obtain or regenerate
the Stage 1 perambulators and match their provenance. Check all 441 and 2646
entries with direct trigger counts. Retry Ns=28 and 16 sources on a larger node.
Do not infer a report fix from synthetic fields. Still need physical ensembles,
Laplacian eigenvectors, all operators and configurations, QUDA, Arm, Hopper,
distributed runs and the full independent CPU comparison matrix.

## 14 December 2026 · BUW pilot ready for external validation

[Offline Slurm kit](buw/README.md) with candidate 340a851466654345917eb2fe226116782e788060 vs prior PR 1fd54773. [Local smoke and supplied-file tests](buw/local/README.md), 152 processes. The final archive reproduced a four-column projection tie with MKL on one synthetic input. Candidate and previous outputs were identical. The small batch failed three strict checks and the six-table 800 failures below remain open. Next collect two independent native runs on matched CPUs, including module versions, thermal data, vendor schedules and supplied input provenance. No BUW results yet.

## 14 December 2026 · Direct conjugate projections and complete synthetic table checks

[Builds, input hashes, raw projection timings and controls](projection/narrow/README.md).
Production 08a01c12170148bcbc3406f2dc625fd22306b61d vs c8affa09 (unchanged at PR 1fd54773) and interim 0267ec7. Rust 1.100.1, EPYC 9V74, CPUs 1–4 or CPU 1. Draft only. No original i9 gate or accepted binary.

- **Kept for review.** Stream left columns without materializing the full three-plane copy for long conjugate projections with 1–4 columns. Four-thread four-column medians fell from 39.75–53.14 to 7.75–9.85 ms over the first two series. A third run after other local jobs finished gave 7.71 and 8.82 ms vs oneMKL 8.24 and 8.13 ms. Bitwise identical to previous production. All 112 release tests, 78 core tests and three target checks passed. Reject per-depth range checks. Keep width 64, one-column BLIS and neighboring width five losses open.
- **New evidence.** [All 441 and 2646 entry checks, 1300 control and memory](meson/whole/README.md). The 800 holdout passed. The six-table batch still fails strict relative checks at 376 on the first table and 288 on the fifth. The second miss escaped disagreement-based sampling. Reprojection with interleaved compensated pairs helped all three diagnostic entries and beat the earlier diagnostic in 12/12 pairs. Reject separate component lanes and automatic use. Preserve exact cancellation. Monitor the 1300 control, slower median with 2/4 paired wins.
- **Next.** Check partial-sum cancellation estimates on unseen asymmetric operators and reuse corrected panels. Try packing one right panel for several four-column groups. [Solver controls and basis traffic model](projection/solver-controls.md). The connected history still lacks 4c86b70, e7d156f, D07b 2934ee7 and bismuth-knechtli-em1. Need actual propagators, original and ensemble inputs, openQCD deflation, matched QUDA, thermal logs, native Arm/Hopper and distributed end-to-end results. Earlier workload gaps remain open.

## 14 December 2026 · Projection gap before the table step

[Projection experiment and workload sources](projection/README.md) at PR ed6ef4446fd0a55f97e807bd0570f8307d084004 using unchanged production c8affa0. Both seeds lost at both thread counts and both batch widths. All outputs passed 1e-12. Four-thread single-solution projection took 4.2–4.6 times the fastest tested alternative. Profile conjugate transpose with long reductions and few columns. Keep actual local MPI shapes, matched deflated openQCD solves and reanalysis from disk separate. The 2026 work reused previously computed data.

## 14 December 2026 · Meson cancellation and the Knechtli workload

[Methods, raw times, errors, checksums and commands](meson/README.md). Production c8affa09f0931c59bbf283390f4b3eb8439d6b02 versus d5eb150 and 0267ec7. Rust 1.100.1, EPYC 9V74, at most four logical CPUs. Synthetic 21 by 21 tables. No original Em1 replay or hardware gate.

- **Kept for review.** Parallelize independent diagonal corrections, use overlapping signed bins and prove a real trace by checking both adjoint identities exactly. Two 800 profile seeds improved by 2.97× and 2.86× over the prior PR. Six shared-source tables took 3.156 s vs 8.291 s in two orders. The one-thread 268 profile fell from 171 to 66 ms. The unstructured 800 control stayed around 400 ms. [Random 1300](meson/README.md#random-side-1300-control) lost twice then split four fresh passes. Repeat on a quiet machine. Interim still ran faster on several cells. Keep small-table losses and higher memory than vendor controls open.
- **Accuracy.** All real components match the prior PR bitwise, with both components unchanged on asymmetric fixtures. All 111 root tests, 77 offline core tests, three historical checks and 8,192 randomized rational checks passed. Independent checks still found 1.98e-12 and 3.70e-12 relative errors. Reject 16-column traversal and default compensated reprojection. The latter fixes three selected cases but adds hundreds of ms per entry.
- **Next.** Estimate projection error and test reusable compensated panels on unseen tables. Recheck full revision 4c86b70, missing D07b code 2934ee7 and original binary, gauge, propagators and harness. The real solve and GPU projection are still missing here. Compare identical RHS and true residuals with openQCD and QUDA. Measure basis residency versus streaming and retain native Arm, GPU and MPI as open gaps. Continue earlier solve and multiplication experiments.

## 14 December 2026 · Triangular solves and shared vector products

[Raw measurements, exact builds and per-input scores](tri/README.md) at `3280e7073153eb1f6e7cd74b791f8c064aaf2f94` versus PR head `e712324` and interim `0267ec7`. One Xeon 8573C logical CPU. Draft only. Original i9 binary and gate still unavailable.

- **Kept for review.** Four ordered dots avoid packing for transposed vector products. Borrow disjoint solve slices and normalize compact right vectors. 207/608 solve inputs improved over the prior PR in eight passes. No slower input persisted through both four-pass groups. Keep the f64 d=63 two-RHS and f32 d=481 single-RHS warnings open. All 48 candidate allocation probes showed zero extra Rust heap.
- **Rejected.** Inner-driver dispatch hurt a neighboring vector case. Slicing alone left a reproducible d=263 f32 regression. See [trial data](tri/checks.zip). Do not revive explicit diagonal block inversion from T41.
- **Still losing.** 602/608 inputs lost to an external solver, six unclear. Include TRSV with scaling for single RHS. Matrix-only comparison missed 13 apparent wins that disappeared under the wider test.
- **Next.** Compare direct substitution against recursive updates for single RHS with componentwise error and difficult scaling controls. Rotate to Cholesky factorization plus solve with factor reuse separate. Revisit skinny GEMM, realistic inputs, memory, parallel callers, native Arm and GPU. Keep the earlier product and SYRK gaps open.

## 14 December 2026 · Single-row real matrix products

[Experiment and raw timings](vector/README.md) at `d9452216a3c09e874ab3e70adcce89052954007a` against PR head `5c2705d` and interim `0267ec7`. One logical CPU of a Xeon 8573C, Rust 1.100.1, four alternating passes per seed. The original hardware gate and per-ticket review still apply.

- **Kept for review.** Compute the transpose of a row product with the existing column-vector kernel. 272/272 targeted inputs improved against both Bismuth controls. No consistent slowdown against the prior PR on 136 neighboring inputs. 254/272 targets still lost to at least one external implementation and 18 were unclear. Recheck the 15 column-vector losses against interim that did not persist in a separate repeat.
- **Rejected.** Four-column accumulation slowed one large unrelated f32 control. Aligning the temporary accumulator alone gave no consistent wins. Patches, timings and build hashes are in [trials](vector/trials).
- **Next.** Rotate to triangular solves with direct strided RHS, residual checks and separate factor preparation. For products, isolate packing versus arithmetic for untransposed-right rows and multirow skinny matrices. Examine accumulator traffic with an independent register-blocked implementation. Hold fixed the order of fused operations. Add faer and OxiBLAS to the vector suite and broaden full layout and stride coverage.
- **Open.** The gaps from the earlier work remain, including the original i9 gate and accepted binary, native Arm, GPU, concurrency, memory and end-to-end workloads. No claim of parity. Keep the results below tied to their specific revisions.

## 14 December 2026 · Single-worker symmetric updates

The review branch is based on `astra-interim` at `0267ec7`. [Original 80 comparisons](GAPS.md) at `70c5539` remain historical. [New SYRK experiment](syrk/README.md) at `d4a9c49` covers only the overwrite operation on a single Xeon logical CPU. Keep these datasets separate. Neither establishes an i9 gate pass.

- **Kept for review.** Pack two diagonal triangles and one rectangle with the larger block first. 79 out of 152 eligible comparisons improved consistently across available repetitions against the prior PR, with smaller measured heap peaks on the seven eligible allocation controls. No production dependencies were added.
- **Rejected.** Blanket one-thread limits for SYRK and automatic serial LU thresholds hurt other shapes. One large packing buffer increased memory. The initial two-block version regressed on short f32 reductions in successive rechecks. Preserve the older path below k = 128 in f32.
- **Next.** Profile one-worker f64 general and transposed products with separate packing, arithmetic and writeback costs. Compare both exact and non-integer inputs and a fresh hidden cohort. Keep neighboring shapes, short f32 reductions and nonzero β as controls. For solves, instrument correction count and time in factorization versus residual evaluation on rotation and multiple-RHS systems. Reuse starts from different inputs and must remain separate.
- **Unmeasured.** The original i9-14900KF, native Arm, GPU, sustained parallel callers, full preparation and memory costs, non-synthetic end-to-end tables, and many shapes, layouts and precisions remain open. Triangular solves, Cholesky, pivoting, inversion and refinement need direct external coverage beyond existing correctness tests. The larger draft still requires ticket-level review and the original acceptance process.

## Competitor inventory · revision 11, 15 December 2026

The [triangular comparison](tri/inputs.sha256) adds in-place faer and OxiBLAS, five native matrix builds and four vector builds. Record exact versions with every experiment. Historical binaries are identified in [the original manifest](evidence/separate.sha256) and [the SYRK manifest](syrk/inputs.sha256). [Vector builds](vector/inputs.sha256) include Eigen and two dynamic OpenBLAS targets. A source revision listed below is a research reference, not evidence that the implementation ran.

| Implementation | Version or pinned source | Status and next comparison |
|---|---|---|
| [Intel oneMKL](https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl/2026.html) | 2026.2.2 GNU LP64 | Measured for products, solves, batches, synthetic table, f32/f64 SYRK and row products. Test another CPU family. |
| OpenBLAS (CasADi) | 0.3.24 LP64 CORE2 | [Pilot smoke checks](em1/precision/BUW_TESTS.md) only. Compare current native builds separately. |
| [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/releases) | 0.3.34 Haswell CBLAS, 0.3.29 LAPACK, 0.3.29 Cooperlake and 0.3.34.481.6 SkylakeX and 0.3.30 SciPy LP64 SkylakeX | [0.3.30 six-worker tables](em1/TABLE_STREAM_20261215.md) include both threading modes. 0.3.34 is the latest official release observed 15 Dec. It fixes concurrent level-3 races and adds thresholds for GETRS, LASWP, LAUUM, TRTRS and ZTRTRI; refresh concurrency and LAPACK cells on that exact build. |
| [BLIS](https://github.com/flame/blis/releases) | 1.1 and 2.1 pthread | Product, symmetric, row and 2.1 narrow projection controls. Keep application-level batches separate. |
| [faer](https://docs.rs/crate/faer/0.24.4) | 0.24.4 | Sequential Rust controls. Strided triangular views measured. Add explicit parallel budgets. |
| [OxiBLAS](https://github.com/cool-japan/oxiblas) | 0.2.4 | Sequential Rust controls and strided triangular solves measured in both precisions. Its released x86 AVX2/FMA GEMM candidate requires an opt-in cfg and lacks native x86 timing; parallel calls use the ambient Rayon pool, so future cells must pin a private pool and record the cfg. |
| [BLASFEO](https://github.com/giaf/blasfeo/tree/1fe2654d7a1c645b8c0bca4c20c4cc32267c2212) | `1fe2654` | Also measured bundled 0.1.4.2 generic column-major BLAS. Add a native tuned build. Charge conversion costs for panel-major input and measure reuse separately. |
| [Eigen](https://libeigen.gitlab.io/news/eigen_5.0.1_released/) | 5.0.1 | Native one-thread vector views measured. Add dynamic matrix and triangular solve controls. |
| [LIBXSMM](https://github.com/libxsmm/libxsmm/tree/e8e5655aef993e4f160ed6917411b6969cdfaf07) | `e8e5655` | New candidate for small fixed-shape and batch-reduce products. Report initialization, first dispatch and steady state separately. |
| [faer-fast](https://docs.rs/faer-fast/0.24.401/faer/linalg/triangular_solve/fn.solve_unit_lower_triangular_in_place.html) | 0.24.401 | Separate candidate with in-place triangular APIs. Check provenance and measure independently of faer. |
| [nalgebra](https://docs.rs/nalgebra/0.35.0/nalgebra/base/struct.Matrix.html) | 0.35.0 | Pending strided solve tests. Verify implicit-diagonal and singular behavior before timing. |
| [QPhiX](https://github.com/JeffersonLab/qphix/tree/81cf9a936bfc2bf9202f1fd0f7654da5d4fc48a3) | `81cf9a93` | Xeon Wilson–clover candidate. Adapt the clover operator and solver separately, verify boundaries and count field conversion and packing. No local timing. |
| [Grid](https://github.com/paboyle/Grid/tree/3232b438f2cf729e515c185e2dbf29d7cc276bb7) | `3232b438` | Compare native AVX2 and AVX-512 builds with identical masses, lattice decomposition, true residual and RHS. Include data redistribution. |
| [Grid Python Toolkit](https://github.com/lehner/gpt/tree/e538631ca6e2b701ff1b11b34e8afbd5512e11af) | `e538631c` | Application and measurement layer. Check the compatible Grid revision independently and keep Python setup and MPI placement visible. Do not count as a second independent Grid kernel. |
| [openQCD](https://luscher.web.cern.ch/luscher/openQCD/index.html) | 2.4.3 | Match boundary conditions, field, RHS, residual definition, threads and projection. Keep deflation setup and reuse separate. |
| [DD-αAMG multiple RHS](https://arxiv.org/abs/2601.05816) | arXiv 2601.05816 | CPU and Arm candidate. Compare Wilson-Dirac evaluation and whole solves with matched even-odd preconditioning and budget. |
| [QUDA](https://github.com/lattice/quda/tree/8a9f5ead73763dcb37e95d2d44422c79d84efd8b) | source 8a9f5ea, [release v1.1.0](https://github.com/lattice/quda/releases/tag/v1.1.0) | Test the tagged release and development snapshot separately. Native GPU control still missing. Measure solve and projection separately, including transfers and initialization. |
| [ConCorD](https://arxiv.org/abs/2611.36391) | 1.0, paper 2611.36391 | Unmeasured. Test its common subexpression elimination and buffer scheduling against the full connected contraction with identical external perambulators. Pin source before timing. Include planning, device transfers and repeated configurations separately. No solver credit. |
| [EasyDistillation](https://github.com/IHEP-LQCD/EasyDistillation/tree/f74bf7de5ebb3ae94107c147339f66c5552cf240) | source f74bf7d | Candidate end-to-end control. Verify operator convention, basis, normalization and CPU/GPU backend before timing. |
| [ExBLAS](https://github.com/riakymch/exblas/tree/856130ebcfe906f519a623d57d1359e744e29042) | `856130eb` | Compare ExDOT on fixed rounded products and square ExGEMM where applicable. Check exact rounding and include real-component decomposition costs. No local run. |
| [ozIMMU](https://github.com/enp1s0/ozIMMU/tree/08eea9231729d54dbfd92955f2cbfc21ec236856) | `08eea923` | Integer Tensor Core DGEMM candidate. Measure decomposition, memory, final complex recombination and exponent range. Keep emulation separate from native FP64. No GPU run. |
| Platform libraries | Versions pending native hardware | Check Accelerate on Apple, Arm Performance Libraries on Arm, AOCL on AMD, cuBLAS and cuSOLVER on NVIDIA, rocBLAS and rocSOLVER on AMD GPUs. Include transfers and resident workloads separately. |

No competitor is counted as beaten because an adapter, library version, device or reference dataset was missing.


## 14 December 2026 · Compact W=4 Dirac batches

Exact parent: PR #4 `8306d74`. Draft kernel [#7](https://github.com/oussama-lassiri/bismuth/pull/7) `c0351b2`; stacked solver [#8](https://github.com/oussama-lassiri/bismuth/pull/8) `16dfac8`. [Full report and raw captures](em1/DIRAC_W4_20261214.md).

- **Kept for draft review.** Pack one through four f32 sources in a W=4 Schur tile. On the generated open field, three fresh processes per build gave 22.094 s baseline versus 17.878 s candidate median (19.1% faster), unchanged 52 matvecs/3 restarts, independent residual at most 1.88e-11 and peak memory 6004 versus 5032 MiB.
- **Holdouts passed.** Two open-boundary sources improved 28.0%; four periodic-boundary sources improved 13.3%. All 77 available release checks passed, including the tiny/subnormal-source tests from PR #4.
- **Not an Em1 result.** Inputs reproduce the recorded hashes but are generated controls without a Wuppertal ensemble ID. The original i9 and `bench_openblas` gates were unavailable. No source PR may merge from this evidence alone.
- **Competitor status.** The new solve-only median is numerically 3.7% below the earlier fastest plain-openQCD observation, but those processes were not interleaved in the same series. Rerun both before claiming a win. Deflated openQCD, QUDA, genuine ensemble, 800 equations, native Arm/Hopper and distributed comparisons remain open.
- **Rejected paths remain rejected.** Sequential per-source compact dispatch discarded shared traffic; SAP/FGMRES was slower and larger; eager full-link caching missed 3% and reversed by order. Do not repeat them without a new mechanism.
- **Next.** Interleave #8 and openQCD 2.4.3 plain on the original acceptance host, then repeat DFL setup/reuse cells. Run source counts 1, 2, 4, 8 and 16 and the full 800-equation workload. Preserve full f64 residual checks, process memory, setup allocation, order reversal and raw captures.

## 14 December 2026 · Bounded full-slab meson packing

Exact parent: PR #2 `d95e006` (numerical source `e4fd7cb`). Stacked draft [#9](https://github.com/oussama-lassiri/bismuth/pull/9) `2aa034c`. Rust 1.100.1, x86-64, nine available workers, unchanged recovered `bench_openblas`, fresh processes and alternating order.

- **Kept for draft review.** When both packed propagator halves fit a 16 MiB budget, use one full column slab so every operator panel is packed once. Larger shapes retain the parent schedule. Arithmetic, reduction order and cancellation verification are unchanged.
- **Matched generated controls.** All captured outputs were byte-identical to the parent: 441 entries at n=512/640/800/1024, 2,646 entries in the six-table n=800 batch, and 441 generated n=1300 entries. The final n=800 process medians were 376.241/377.865/380.767 ms parent versus 367.693/372.487/373.638 ms candidate ; all three paired process medians improved (2.27%, 1.42%, 1.87%; about 1.9% arithmetic-mean improvement), and peak stayed about 403.5 MiB. Unseen n=512 exact and n=640 random controls improved about 8–9% and 6–7%.
- **Tests.** 61/61 available release unit tests passed, including dense traces, packed/stored bitwise equivalence and cancellation. The n=1024 and n=1300 controls remain on the old schedule; final n=1024 timings were neutral within host noise.
- **Rejected.** A retained packed-operator cache added about 52 MiB at n=800 and slowed the table. An unbounded full slab created about 25 MiB of panels at n=1024 and was unstable/regressive. Grouping three instead of two 8-row panels per operator job had a sub-1% n=800 signal, but lost the six-table aggregate and regressed both n=1300 paired processes. Do not retry these schedules without a different cache mechanism.
- **Limits.** These are synthetic controls, not genuine Em1 inputs. No approved vendor runtime or thermal counters were present. The original n=800 propagators, ensemble provenance, all-entry independent reference package, accepted binary, 24-core hardware gate and fresh oneMKL/BLIS/OpenBLAS runs remain open.
- **Next.** Run #9 through the original 24-core gate with the authorized n=800 single and six-table data. Interleave each correct vendor mode in fresh processes, retain all 441/2,646 errors and memory, then test the same 16 MiB policy on a second x86 cache topology. Do not make an Em1 or competitor-win claim before those gates.

## 15 December 2026 · Report source verified and cancellation cliff reproduced

[Exact versions, commands, timings, hashes and limits](em1/REPORT_RECOVERY_20261214.md).
The tracked CPU source matches `4c86b70`, campaign documents match `e7d156f`,
D07b is `2934ee7`, and `a62b6a0` contains the exact Knechtli harness and raw
records. The original Stage-3 forward/reverse matrices remain missing.

Instrumenting the report verifier showed the n=800 cliff directly: it recomputed
the imaginary component of 441/441 cells and spent 9.0–9.4 s in verification on
nine workers; the generated n=1300 control triggered 0/441 checks. PR #9 preserved
the exact capture bytes while the same substituted single fell from 9.695 s to
0.391 s and the six-table batch from 63.776 s to 2.286 s. Independent extended-
precision references passed all 441 and 2646 entries below 1e-12. These inputs
reuse recovered operators but substitute propagators, so this is not an Em1 fix.

Three alternating n=1300 pairs were neutral and byte-identical with unchanged
memory. Reject the separate PR #1 numerical path for this task: it added about
775 MiB at n=1300 and changed the accepted n=800 cancellation bytes. Also reject
transplanting its projection kernel into PR #9; 61 tests passed and bytes stayed
identical, but the control regressed from 390.514 to 407.786 ms. Next run PR #9,
the accepted binary and every correct vendor mode on the original 24-core gate
with the authorized propagators, direct repair counts and thermal evidence.
## 15 December 2026 · W=4 CPU Dirac traffic experiments rejected

Exact production parent: PR #8 `16dfac88779ddaff8024406a147e4074d10f5f02`
stacked on PR #7. Rust 1.100.1, four pinned CPUs (`taskset -c 1-4`),
recovered `Em1Opn_n1` gauge field, charm parameters, 200 eigenvectors,
source time 16 and fresh processes. The four-source RHS SHA-256 was
`f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5`.
It is a generated control without ensemble/source provenance, so none of these
measurements establishes an Em1 result.

- **Fused solver reductions rejected.** Combining `dot(t,s)` with
  `norm(t)` preserved 52 matvecs, three restarts and the strict independent
  residual, and improved three four-source pairs by 16.6%, 4.2% and 12.4%.
  It nevertheless regressed the unseen two-source control by 2.0%.
  Fusing the residual update with its norm regressed that control by 2.9%.
  Both variants passed all 77 available release checks; neither is retained.
- **Direct W=4 second-hop output narrowly missed the gate.** It removes an
  intermediate half-lattice copy without changing arithmetic. The exact final
  binary SHA-256 was
  `d41f6de18ee55d34412a37a7a1689aa91b2e5b5a27e658937627a9d2738dc56b`.
  Three alternating four-source pairs were 20189.0/20848.2,
  20264.6/20347.7 and 22009.8/22912.1 ms (candidate/parent): all three process
  pairs were retained, but the arithmetic-mean improvement was only 2.56% and
  the median improvement 2.8%, below the preserved 3% acceptance rule.
  Two periodic four-source pairs disagreed in sign and were neutral in
  aggregate. The original 77 checks passed and a new bitwise W=4-versus-W=8
  regression check passed for open and antiperiodic boundaries. Chunk sizes
  32 and 128 were respectively 4.25% and 1.35% slower than 64.
- **Copy-free clover and specialized second hop rejected.** Passing the
  second-hop field separately into the clover kernel was bitwise-equivalent
  but neutral across three pairs. A dedicated branch-free W=4 second-hop
  kernel also passed the focused bitwise boundary check; its binary SHA-256
  was
  `2acc490ce2f1eec05c9bfe3b234415d8ec9afd93d7393c0a94bf26861988f75c`.
  The first two parent samples were thermally/host contaminated
  (29.029 and 26.978 s versus a stable 21.2–21.3 s candidate). Fresh reversed
  pairs settled at +0.65%, -0.95% and +0.98% candidate deltas, so the apparent
  large win disappeared. Peak memory remained about 5031.6 MiB and every clean
  run retained 52 matvecs, three restarts and an independent residual below
  1.71e-11.
- **Decision.** No source change is promoted from this search. The accepted
  PR #8 W=4 result and original hardware gate remain intact. Do not retry
  split reductions, direct-output chunk 32/128, separate-pointer clover or a
  dedicated second-hop body without a materially different memory mechanism.
  Thermal counters were unavailable, which is why contaminated pairs were
  excluded rather than used as a claim.
- **Next.** Profile the accepted W=4 binary on the original gate to separate
  gauge-link traffic, clover traffic and Krylov-vector bandwidth. Test a
  reusable packed-link/clover representation only if setup, amortization and
  peak memory are reported separately. Interleave the unchanged PR #8 binary
  with openQCD 2.4.3 plain and DFL on identical sourced RHS, preserving
  full-operator residuals. The recorded DFL solve timer remains faster, while
  its setup/reuse and end-to-end process lifetime are unresolved. Genuine
  ensemble RHS, all 800 equations, native Arm/Hopper, QUDA and distributed
  comparisons remain open.
## 15 December 2026 · Packed projection AVX-512 draft

Exact table parent: draft #9 `2aa034cc9a73d766e7a141920dec8b03efe8418b`.
Follow-up draft [#10](https://github.com/oussama-lassiri/bismuth/pull/10)
at `7262d52a16bede39d15c8044166f03fbad9258b7`. Rust 1.100.1,
Intel Xeon Platinum 8573C, nine available workers. The candidate harness
SHA-256 was
`b6e9a96c97658e1055c41d672b1334c5ded4e62909d8b523e4eee877c9875b76`.

- **Bottleneck isolated.** On the recovered open-boundary field with four
  pinned CPUs, the accepted W=4 Schur apply took 123.5–125.7 ms. The two
  link/hop-only medians contributed about 98 ms; adding both clover actions
  contributed about 25 ms. This explains why further Krylov reductions and
  clover-copy changes did not clear the gate.
- **Rejected f32 link expansion.** Precomputing the reconstructed SU(3) third
  row passed all 77 release checks and preserved 52 matvecs, three restarts
  and residuals below 1.74e-11. Two clean four-source pairs were 0.4% and
  1.0% slower, while peak memory rose from about 5031.7 to 5092.4 MiB.
  One apparent 8.9% win coincided with a slow parent process and is excluded.
- **Rejected projection granularity.** Reducing the PR #9 packed projection
  job from two 8-row panels to one kept the exact n=800 output but lost 8.1%
  and 5.3% in reversed five-sample process medians. Do not retry GP=1; GP=3
  was already rejected.
- **Drafted AVX-512 projection path.** #10 adds a runtime-dispatched f64 8x6
  AVX-512F microkernel and retains the established AVX2 fallback. Only packed
  projection uses it; cancellation verification and the final trace path are
  unchanged. A direct test proved AVX2/AVX-512 bitwise equality at K=1,
  383, 384 and 385 with beta 0, 1 and -0.5. All 62 source release tests
  passed.
- **Correctness and memory.** Captured n=512, 640, 800, 1024 and 1300 single
  tables and the six-table n=800 batch were byte-identical to #9. The n=800
  hashes remained `20ca9e39…949395` and `53033654…65b3fa`. Peak memory
  changed by at most 0.3 MiB. These parent bytes were already independently
  checked against extended precision below 1e-12.
- **Development timings.** One final n=800 order was 358.319 ms parent versus
  311.947 ms candidate (12.9%). The two six-table orders were
  2073.011/2016.331 and 2126.982/1873.360 ms parent/candidate, a 7.4%
  aggregate improvement. Fresh single neighbor samples improved 15.3% at
  n=512, 13.7% at n=640 and 23.1% at n=1024. Do not use these as an Em1 or
  vendor-ranking claim.
- **Limits and next gate.** The inputs substitute propagators and lack the
  original Em1 provenance. The shared host became thermally unstable and
  exposes no throttle counters; one four-core AVX2 diagnostic drifted from
  832 to 1452 ms. Run #10, #9, the accepted report binary and correct
  oneMKL/OpenBLAS/BLIS modes in both orders on the original 24-core gate with
  authorized inputs, all-entry independent errors and thermal evidence.
  Native Arm takes the unchanged fallback. GPU/QUDA, genuine ensemble,
  full-configuration and distributed evidence remain open.


## 15 December 2026 · General packed f64 AVX-512 routing

Draft [#10](https://github.com/oussama-lassiri/bismuth/pull/10) now ends at
`147b780c83745359bae73c89bfcd9e1efeb54363`, still stacked on exact-table
draft #9. The new focused commit routes the already bitwise-verified 8x6
AVX-512F kernel through general packed f64 GEMM, SYRK, Gram and triangular
cross-products and the custom parallel tiled f64 Cholesky trailing update. AVX2 remains the runtime fallback; f32, Arm and the meson final
trace path are unchanged.

- **Correctness.** All 62 available release tests passed. Deterministic outputs
  matched the projection-only parent bit for bit on 1024x1024x1024,
  1536x384x768 and irregular 257x1001x513 products. The direct kernel test
  continues to cover K=1, 383, 384 and 385 with beta 0, 1 and -0.5.
- **Development timings.** Two reversed process orders totalled 29.619 ms for
  the AVX2 parent versus 23.574 ms for AVX-512 at 1024 cubed (20.4% lower),
  and 15.065 versus 12.517 ms at 1536x384x768 (16.9% lower). After an early
  noisy apparent loss, twelve fresh reversed-order processes on
  257x1001x513 averaged 2.965 versus 2.205 ms (25.6% lower).
- **Cholesky holdouts.** Four reversed process pairs at n=1024 totalled\n  12.402 ms for the parent and 9.555 ms for the candidate (23.0% lower).\n  At n=1536 they totalled 31.595 versus 24.213 ms (23.4% lower). Factor\n  hashes were bitwise identical at both sizes, and the full Cholesky cancellation\n  and rounding tests passed.\n- **Rejected adjacent work.** An exact 8-column projection panel lost 2.7% in
  the paired n=800 aggregate and was not committed. Routing only the meson
  final trace contraction through AVX-512 changed the paired aggregate by
  0.1%, below noise, and was not committed.
- **Build record.** Rust 1.100.1, one codegen unit, function alignment 64,
  nine pinned available CPUs on Xeon 8573C. The local candidate rlib SHA-256
  was `306b393b226ee0e0d80ee34ef615ee573c5309a3264722d93f43c612e3956571`.
  Raw local captures are under `results/pr10-global`.
- **Limits.** No oneMKL, OpenBLAS or BLIS runtime was usable on this host, and
  thermal counters are unavailable. These are Bismuth AVX2-versus-AVX-512
  development comparisons, not competitor wins. The original Em1 inputs,
  accepted 24-core hardware gate, fresh vendor cells, genuine ensemble,
  native Arm/Hopper, QUDA and distributed evidence all remain open.


## 15 December 2026 · Pivoted LU and inverse AVX-512 holdouts

Current candidate: draft [#10](https://github.com/oussama-lassiri/bismuth/pull/10)
`147b780c83745359bae73c89bfcd9e1efeb54363`; exact parent: #9
`2aa034cc9a73d766e7a141920dec8b03efe8418b`. Rust 1.100.1, one
codegen unit, function alignment 64, Xeon Platinum 8573C. The exact branch was
rebuilt from its four GitHub source blobs and all 62 release tests passed.

- **New pivoted holdout passed.** A deterministic dense n=1152 matrix forced
  1,146 row exchanges. Candidate factors and pivots matched the parent bit for
  bit. Sixty-four independently reconstructed P*A versus L*U entries had
  relative residual at most 9.0e-15. All four fresh pairs improved on one pinned
  core: parent/candidate process means 36.221/31.983 ms (11.7%). All four also
  improved on nine workers: 18.711/16.747 ms (10.5%).
- **n=1024 is thermally unresolved in parallel.** Four one-core LU process
  medians were 27.729 ms for the parent and 24.600 ms for #10 (11.3% lower).
  One-core inverse medians were 48.156 and 42.039 ms (12.7% lower), with exact
  parent hashes. Nine-worker LU and inverse results changed sign with order and
  showed large within-process outliers; no parallel claim is accepted.
- **Inverse accuracy scope.** Sampled A*A^-1 entries matched the parent bitwise.
  The n=1024 maximum sampled absolute residual was 1.39e-12. This is diagnostic,
  not a substitute for the full independent inverse residual suite.
- **Rejected dispatches.** A K<=384 AVX2 gate discarded the clean one-core gain
  and did not stabilize nine-worker timing. A LU-only AVX2 wrapper also remained
  sensitive to code layout and lost its three-way median. Neither is committed.
  Keep #10 unchanged and rerun LU/inverse with temperature and throttle counters
  on the acceptance host.
- **Rival refresh.** OpenBLAS 0.3.34 is the current official release and includes
  concurrency fixes plus new LAPACK threading thresholds relevant to this
  family. OxiBLAS 0.2.4's x86 AVX2/FMA GEMM candidate is opt-in and its parallel
  API uses an ambient Rayon pool. Record both controls explicitly in future
  matched builds; neither runtime is installed on this host.

No original Em1, oneMKL, openQCD, QUDA, Arm, Hopper or distributed conclusion
changes from these synthetic dense controls.


## 15 December 2026 · Complex-f64 branch coverage and exact Em1-control repeats

Exact source heads: #9 `2aa034cc9a73d766e7a141920dec8b03efe8418b`;
#10 `147b780c83745359bae73c89bfcd9e1efeb54363`. Both were reconstructed
from GitHub blobs before building. Rust 1.100.1, one codegen unit, function
alignment 64. Rlib SHA-256: parent
`b7b1018a3e5d2d4b782353c9bd8a2037eafc410155a0e33190b76a25098c6fdc`;
candidate
`f2fc36d51bafce79cdf9688b050b8a06be2998e18c4b1dc243dd234a88cd71fb`.

- **Complex contract coverage.** A separate diagnostic exercised all 18
  row/column-major and N/T/conjugate-transpose combinations with padded leading
  dimensions and nontrivial complex alpha/beta. Candidate hashes matched #9 bit
  for bit. Independent scalar samples stayed within 1.07e-14 absolute error on
  the large cases.
- **Clean one-core gains.** Four fresh reversed-order processes per revision
  gave parent/candidate medians of 164.770/116.945 ms at 1024 cubed (29.0%
  lower), 8.352/6.600 ms at uneven 257x509x385 C/T (21.0%), 7.333/6.420 ms
  for row-major 1024x32x768 N/C (12.5%), and 13.133/9.995 ms at
  128x1024x513 T/C (23.9%). Nine-worker diagnostic samples changed sign with
  order, so no parallel general-zgemm claim is accepted.
- **Confirmed moderate-NN gap.** Combining two independent eight-process sets
  at 512 cubed gave 20.255 ms for #9 and 20.880 ms for #10 (3.1% slower).
  Several neighboring moderate NN cells also lost, while every tested
  transpose-heavy cell and NN cells from 592-640 cubed won. A narrow
  size/shape gate was rejected because it would discard verified gains in
  general real and complex products. The gap stays open.
- **Official `bench_openblas` repeats.** Exact harness binaries were
  `4f98e96340f09e019d041b238c688c1ae1592ebd5ecf6acf46d513de413297d6`
  (parent) and
  `3e294b73793b6fba74412a4102441acae3fd4c27b4f2a155684c4c4f6b29213b`
  (candidate). With nine available workers and four reversed fresh processes
  per revision, n=800 single fell 377.865 -> 332.250 ms (12.1%), the six-table
  batch 2509.764 -> 2075.248 ms (17.3%), and generated n=1300
  1235.840 -> 1078.024 ms (12.8%). All full captures were byte-identical:
  `20ca9e39...949395`, `53033654...65b3fa`, and
  `f5c51457...856c37`. Peak RSS changed by at most 0.3 MiB.
- **Raw evidence.** Local captures and all retained diagnostic timings are
  under `results/pr10-zgemm`, including exact build identifiers and process
  orders. No source change followed from this run; #10 remains at `147b780`.

The official repeats used recovered substituted/generated controls. They do
not answer the original Em1 case and do not compare oneMKL. Temperature and
throttle counters, original propagators, the accepted 24-core host, genuine
ensemble, openQCD/deflation, QUDA, native Arm/Hopper and distributed evidence
remain open.


## 2026-12-15 exact cancellation repair follow-up

### Accepted experiment: AVX-512 exact trace digits

The exact draft #10 source was reconstructed from GitHub and all four changed blobs matched the remote hashes. Phase timing with the official `bench_openblas` harness on the recovered n=800 substitute found 441 cancellation suspects (the imaginary component of every table entry). Steady calls spent about 198–201 ms projecting operators, 21–22 ms tracing, 1–2 ms folding, and 88–90 ms in exact cancellation repair. Thus the exact repair required about 29% of the full call; it was not a harness-only cost.

Draft [#11](https://github.com/oussama-lassiri/bismuth/pull/11), commit `e5ada7d0a0687d55241c94ff905da2b91ed4bcf9`, adds a runtime-dispatched AVX-512F exact trace kernel while retaining the existing AVX2 fallback. It changes only `src/complex.rs` (57 additions, one deletion) and is stacked on exact #10 head `147b780c83745359bae73c89bfcd9e1efeb54363`.

Fresh reversed-process `bench_openblas` gates on the nine-worker Intel Xeon Platinum 8573C:

- recovered n=800 single: parent median of four run-medians 312.50 ms; candidate 298.69 ms, 4.4% lower;
- recovered n=800 six-table batch: 1887.63 ms versus 1772.02 ms, 6.1% lower;
- generated n=1300: no cancellation suspect, so the new kernel was not entered. Across eight run-medians per build, medians were 940.49 and 944.65 ms (0.4% apart and order/noise dominated); no speed claim.

All single, batch and n=1300 captures remained byte-identical to #10: `20ca9e39...949395`, `53033654...65b3fa`, and `f5c51457...856c37`. Peak RSS was unchanged within 0.3 MiB. All 62 source tests passed, including mixed exact tiles, cancellation restoration and the compact/full bitwise comparison.

Exact build record: Rust 1.100.1 (`20ddd017`), `-O -C codegen-units=1 -C llvm-args=-align-all-functions=6`; parent harness `3e294b73...9213b`; #11 harness `544f3481...906f`; #11 rlib `31e3c0fa...efbb`.

### Still open

This is not an Em1 result: the authorized original propagators and full configurations are still absent. The 4525 ms versus 95.6 ms oneMKL cell is not closed; even the improved recovered control remains about 299 ms on this different host without a usable local oneMKL runtime. Thermal counters, the original i9 gate, CPU Dirac/openQCD deflation, GPU/QUDA, genuine ensemble data, native Arm/Hopper and distributed comparisons remain outstanding. Next priority is further reducing the ~199 ms projection stage without weakening exact cancellation or the established holdout gates, then rerunning #11 on the authorized BUW inputs and matched vendor stack.


### Accepted follow-up: fused AVX-512 projection panels

Draft [#12](https://github.com/oussama-lassiri/bismuth/pull/12), commit `38567d3621e9324a45296a5328d98fcf885c626d`, is stacked on #11. It fuses two adjacent 8x6 AVX-512 projection products so both A panels reuse each packed B broadcast. Each output lane retains the established K order; partial groups and non-AVX-512 machines retain the existing 8x6 fallback. The focused diff is one file, 52 additions and 8 deletions.

All 62 source tests passed. Fresh reversed-process `bench_openblas` gates against exact #11 produced byte-identical single, batch and n=1300 captures:

- recovered n=800 single: median of four run-medians 320.91 ms versus 282.61 ms, 11.9% lower;
- recovered n=800 six-table batch: 2438.00 ms versus 2006.01 ms, 17.7% lower;
- generated n=1300: 963.40 ms versus 862.21 ms, 10.5% lower.

The batch host drift was large, so retain the original hardware gate; the direction nevertheless held across the candidate runs and the n=1300 control repeated cleanly. No measurable memory increase was observed. Candidate harness: `b067af12...1c97`; rlib: `8c897dc2...4e36`.

The same evidence limits remain: recovered substitute inputs are not original Em1 data; there is no matched local vendor runtime or thermal telemetry, and no original i9, native Arm/Hopper, GPU/QUDA, distributed or genuine-ensemble result. Do not convert this into an Em1 or oneMKL superiority claim.

## 15 December 2026 · Exact Knechtli report and harness provenance corrected

This section supersedes earlier statements that commits `4c86b70`,
`e7d156f`, `2934ee7` or the original benchmark harness were unavailable.
The exact revisions now resolve as
`4c86b70c92ce08159545c24aeec1f1d946e952dd` (final numerical report base),
`e7d156fb1db2216328df3bae1c398fda2a09baa4` (report documentation) and
`2934ee75e57a826ca81c13738778ff6cd2f94c19` (D07b cancellation verifier).
Current draft #12 is a descendant of `4c86b70`, not a reconstructed sibling.

The archived report harness is `src/bin/bench_knechtli_em1.rs` at
`a62b6a01031b18a9c609d12f0bdd1cf24fcd830a`. Its source SHA-256 is
`d8a5cb44986cf893973852d230b9f57ad92840454653e33fe0827ff4aad30dca`.
It compiles unchanged against draft #12 with Rust 1.100.1 and the established
release flags; the resulting harness SHA-256 is
`5aa16005023769de3f1d11d34715267b167e90b343a455c3e405465291b2ccd4`
and the linked #12 rlib is
`8c897dc291a598c9e579d66f0b37903cc20189f91bc42831e08c372b6b1f4e36`.

The exact 14 December report records the original n=800 table cell as
4525.449 ms for Bismuth in one retained round, with 441/441 entries checked,
while the aggregate report gives 95.6 ms for oneMKL. It also records about
4514 ms per table for the six-table Bismuth batch and about 251.1 ms for the
generated n=1300 Bismuth control. The original CPU reached 100 °C and
throttled, so those timings require a thermal-controlled replay rather than
direct comparison with the current Xeon development host.

The working `bench_openblas` adaptation differs from the archived harness
only by adding BLIS loading, post-timing result capture and a generated n=1300
input command. Its table arithmetic, cancellation and dense checks, timing
loop and oneMKL/OpenBLAS paths are unchanged.

Recovered December archives contain checksum-matched generated gauge fields,
regenerated operator banks and the n=1300 control, but not the seven independent
report-stage propagator/perambulator matrix blocks. They explicitly lack a
physical-ensemble identifier. Therefore #11/#12 results remain substituted
controls, not an Em1 replay or a oneMKL win. Exact original table inputs,
accepted i9/24-thread vendor binaries and thermal telemetry are still required.
CPU Dirac versus openQCD 2.4.3 with deflation, matched QUDA, genuine ensemble
data, full configurations, native Arm/Hopper and distributed comparisons also
remain open.

## 15 December 2026 · Three post-#12 micro-paths rejected

Exact parent: draft #12 `38567d3621e9324a45296a5328d98fcf885c626d`.
The four remote source blobs were reconstructed and the 62 release tests passed
before each experiment. Rust 1.100.1, one codegen unit, function alignment 64,
nine available Xeon 8573C workers. All timings used fresh `bench_openblas`
processes with reversed orders. No source was retained and no new performance
PR was opened.

Profiling the recovered n=800 substitute counted 441 imaginary cancellation
repairs. Its 834 exact tiles issued 377,780 vector trace calls per table:
318,289 narrow-range and 49,491 wide-range. This confirms exact repair remains
material, but the following mechanisms did not pass the holdouts.

- **Shared-right two-result exact kernel rejected.** It reused one source load
  across two narrow AVX-512 trace results. All outputs retained
  `20ca9e39...949395`, but four process medians were 302.931 ms versus
  299.812 ms for #12 (1.0% slower). Peak RSS was also slightly higher.
- **1024-entry exact tiles rejected.** The signed-digit proof allows at most
  2048 contributions below 2^52, reducing tile and bounds-scan count by 25%.
  Across eight process medians per build, #12 was 300.855 ms and the candidate
  298.919 ms (0.6% lower). The six-table medians were 1827.451 and
  1824.291 ms (0.2% lower), while sampled RSS rose about 0.4–0.6 MiB.
  This is below a meaningful acceptance threshold.
- **Two-step projection-loop unroll rejected.** It preserved K order and the
  exact n=800 hash, and initially reduced four n=800 process medians from
  292.435 to 288.900 ms (1.2%). The generated n=1300 control reversed:
  897.720 ms for #12 versus 904.857 ms (0.8% slower), with identical
  `f5c51457...856c37` output. Do not trade the control for the profile case.

The six-table hash remained `53033654...65b3fa`. These are substituted and
generated controls, not original Em1 inputs. Do not retry paired narrow trace,
larger exact tiles or explicit two-step projection unrolling without a
materially different dataflow. The next table optimization must target a
shared cause beyond call scheduling, such as reducing packed projection traffic
without changing GP or K order. Original i9/vendor/thermal replay and the
missing report-stage matrix blocks remain the acceptance blockers.



## 15 December 2026 · Projection cost split and two shared-load designs rejected

Exact parent: draft #12 `38567d3621e9324a45296a5328d98fcf885c626d`.
The four source blobs were reconstructed again; the release build used Rust
1.100.1, one codegen unit and 64-byte function alignment. The 62 single-process
release tests passed. The retained n=800 substitute output remained byte exact
at `20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395`.
No source change was retained and no performance PR was opened.

Diagnostic-only timers split the second warmed n=800 projection pass into
1.677 ms wall time for packed propagators, 92.076 ms summed worker time for
operator packing, 1344.460 ms summed worker time in the real-product kernel and
116.418 ms summed worker time for reconstruction/store. The counters perturb
absolute time, but the split identifies the packed 16x6 arithmetic kernel—not
B packing—as the dominant target. The warm pass used nine available Xeon 8573C
workers. This is a substituted control, not an original Em1 measurement.

Two materially different shared-load implementations preserved the exact bytes
but failed alternating fresh-process comparisons:

- **Adjacent 16x6 output-panel fusion rejected.** A new 16x12 AVX-512 kernel
  reused both packed A vectors across two column panels while preserving every
  output's K order. Across three interleaved rounds, #12's median was 418.490 ms
  and the candidate's was 430.026 ms (2.8% slower). The 24 live accumulators
  increased register pressure enough to erase the traffic reduction.
- **Paired real/imaginary exact trace rejected.** One AVX-512 pass reused both
  complex input loads for a cancelled entry's real and imaginary signed-digit
  traces, while retaining each component's lane operations and reduction order.
  Its three-round median was 421.383 ms versus 418.490 ms for #12 (0.7% slower).
  The extra live exact accumulators did not reduce end-to-end time.
- **Inner feature-check hoist rejected.** Moving AVX-512 detection outside the
  panel loops changed no arithmetic. Four reversed-order rounds were very noisy,
  but the candidate median was 330.456 ms versus 302.693 ms for #12 (9.2%
  slower). Code-layout sensitivity dominates the removed checks; do not retain
  or retry this isolated edit.

The host showed substantial round-to-round variation (roughly 281–437 ms), so
none of these numbers support a performance claim. Their direction and failure
to meet the existing >=3% acceptance rule are sufficient to reject them. Do
not retry 16x12 panel fusion, paired real/imag exact traces or isolated feature
check hoisting without a different register/dataflow design. The next attainable
CPU table work should reduce the 16x6 kernel's live-state or arithmetic count
while preserving 3M grouping and exact K order, or move to an under-tested
family. Original report matrices, accepted i9 vendor binaries and telemetry,
CPU openQCD deflation, matched QUDA, genuine ensemble data, native Arm/Hopper
and distributed runs remain open.

## 15 December 2026 · W=4 Krylov search-direction SIMD rejected

Exact production parent: draft #8
`16dfac88779ddaff8024406a147e4074d10f5f02` (the accepted four-source
CPU Dirac path). Remote `solver.rs` and `mrhs.rs` blobs were matched before
the experiment. The candidate changed only `src/dirac/solver.rs` (35 added
lines): a W=4-only AVX2 search-direction update used when all four lanes are
active. The Schur operator, f64 coefficient evaluation, scalar operation order,
two-source path, partial-lane path and public interfaces were unchanged. It was
built with Rust 1.100.1, `-O -C codegen-units=1` and
`-C llvm-args=-align-all-functions=6`; 60 standalone release tests passed for
both builds.

The exact production-parent rlib SHA-256 was
`58390ef223a81c37db46750d6105fdef4c0463003dd6271065cb9b4a5c859dda`;
its matched `bench_openblas` harness was
`1ca43eac865732dd0506250eb554c1890bf5b73d7f1f04963d8209de6b47bb63`.
Candidate hashes were
`c2de0af2af3d04bb039a0a59253ade904d74ba5e202e80d72be128ab634a99b3`
and
`2a5c7d931ab8a1b8d277c37193428ab05b079a7bff55fb130021ebf25a8054fe`.
The generated open-boundary field and saved first-source RHS used SHA-256
`7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515`
and
`56c3b618438947753668374461efc82ec69ba3414a75d73b25dffd6ee5543dca`.
The matched harness generated four deterministic source columns and verified the
saved first source against that prefix. This remains a deterministic generated
control without ensemble provenance, not an Em1 replay.

Three alternating fresh-process four-core `bench_openblas matched` pairs
used the complete Schur solve and independent full-operator residual check.
Production-parent times were 17199.8, 17804.2 and 16905.4 ms; candidate times
were 17076.7, 17241.7 and 17087.2 ms. Means were 17303.1 versus 17135.2 ms
(0.97% candidate improvement), and medians were 17199.8 versus 17087.2 ms
(0.65%). Pairwise candidate changes were +0.72%, +3.16% and -1.08%; the last
pair reversed. Every run used 52 matvecs and three reliable restarts. Checked
relative residuals were 1.59e-11--1.74e-11 and peak RSS was
5030.2--5030.4 MiB.

**Decision:** reject. The whole-solve result is below the existing >=3% gate
and is not directionally stable. No source was retained and no performance PR
was opened. Do not retry the isolated W=4 search-direction SIMD pass; it is too
small a fraction of the solve. The next CPU Dirac experiment must remove a
shared operator/Krylov memory pass without regressing the protected two-source
path. The two-source path was deliberately unreachable from this candidate but
was not separately timed in this run.

The original Em1 report-stage matrices and genuine ensemble identifier remain
missing. Matched openQCD 2.4.3 DFL timing, QUDA on matched GPU hardware,
thermal telemetry, full operator configurations, native Arm/Hopper and
distributed runs also remain open. No system setting was changed.

## 15 December 2026 · Related Cross/Paired projection sharing drafted

Draft [#13](https://github.com/oussama-lassiri/bismuth/pull/13) at
`e65410f7961260b261f4708f6e236c45857116c5` is stacked on exact #12
`38567d3621e9324a45296a5328d98fcf885c626d`. The reconstructed #12
source blobs were matched before editing. The one-file change detects an exact
`Cross(Hc) = +/-i * Paired(Hp)` relation, computes the Paired projection once
through #12's established path and derives Cross with component sign/swap
operations. Unrelated matrices use the ordinary #12 route. The final trace,
fold and exact cancellation verifier are unchanged; no dependency, public
signature, frozen file or vendor production linkage changed.

The relation is not invented from timing data: the regenerated t16/t24 operator
provenance independently checks `Cross + i*Paired == 0`. The source-form
conjugate transpose produces the opposite quarter turn. The implementation
checks the supplied matrix entries at runtime and does not assume this layout
for arbitrary banks.

A first inlined version forced four-product arithmetic for a linked pair. It
kept the same structured output as the final design and improved the target,
but perturbed the old unrelated n=800 control by about 2.6% in the initial
aggregate. That implementation was discarded. The retained second attempt
isolates relation handling from `meson_fast`; its 78 additions and two
deletions remain within the 120-line ticket cap. 63/63 single-process release
tests passed, including a complete related-pair projection test.

Rust 1.100.1, x86-64, nine available Xeon 8573C workers, one codegen unit,
64-byte function alignment, fresh `bench_openblas` processes and alternating
order were used. Exact SHA-256 values:

- #12 rlib:
  `3ab9d222f76beabfc261a54719ea2a550f50728746e2f7823df82b98199c2da5`
- #12 harness:
  `2bab55238966260fc3d762a024ad9061939270292773f090851521a1466b1685`
- #13 rlib:
  `2c9e8f0415913eb6204aa336b3461df00e35a9b87ad82b138d25ef132da3dd2d`
- #13 harness:
  `ae4c284f6bb30e4a03481c73f66f2476e87e053aa3b4125a51bfe79d594d6f27`
- source file:
  #12 `64108b5d...ca3837`, #13 `57fe22c0...44c394`

The closest new n=800 structured control combines saved synthetic profile
propagators with regenerated t16/t24 operator banks. It is intentionally not
called an Em1 input. Its propagator SHA-256 values are
`bd40ba18...21c72` and `3671b936...d6a`; operator hashes are
`78b65e27...c72`, `e0fdd452...b7e7`, `78b65e27...c72` and
`1951e44b...efb7`.

Four reversed-order process medians were:

- #12: 442.155, 370.927, 383.982 and 373.062 ms
- #13: 298.222, 269.699, 257.999 and 268.592 ms

Every pair improved by 27.3--32.8%. Median-of-process-medians fell from
378.522 to 269.146 ms (28.9%); arithmetic means fell from 392.532 to
273.628 ms (30.3%). Peak RSS stayed 403.4--403.8 MiB. Parent output SHA-256
was `2469cf72...a83d`; candidate was `5d0b883d...a564f`.
The route changes the rounding of 245/441 entries; maximum difference from #12
was 1.422e-14. Six independent extended-precision entries had relative errors
at most 6.54e-15. An all-entry independent complex128 check found the same
three near-cancellation limitations in both builds; it is supporting evidence,
not a replacement for the missing strict original-data reference.

The unrelated profile n=800, unseen n=512/n=640 and generated n=1300 controls
kept #12 output bytes exactly, including `20ca9e39...949395` and
`f5c51457...856c37`. Their timings changed sign with order and remain
unresolved under the existing 5% all-ratios rule. For n=1300, seven
process-median medians were 864.903 ms (#12) and 875.032 ms (#13), a 1.2%
difference; no win or confirmed regression is claimed. Memory was unchanged.

This is a material structured-operator development win, not an Em1 or
competitor win. Original report-stage propagator/perambulator blocks, their
authenticated ensemble identifier, the six-table replay, independent all-entry
strict reference, oneMKL/OpenBLAS/BLIS isolation, accepted i9/24-thread
binaries, thermal telemetry, CPU openQCD DFL, matched QUDA, native Arm/Hopper
and distributed runs remain open. PR #13 is draft and must not be merged
independently of #12.



## 15 December 2026 · Related-operator six-table control passes

Draft [#13](https://github.com/oussama-lassiri/bismuth/pull/13) remains at
`e65410f7961260b261f4708f6e236c45857116c5`, stacked on #12
`38567d3621e9324a45296a5328d98fcf885c626d`. No overlapping source commit
appeared before this run. Exact `src/complex.rs` SHA-256 values were again
matched: #12 `64108b5d...ca3837`, #13 `57fe22c0...44c394`. The branch
sources were reconstructed from GitHub, built with Rust 1.100.1, one codegen
unit and 64-byte function alignment, and the 63-test candidate suite passed.

The missing six-table development control was exercised with six recovered
substituted F/R pairs and the regenerated t19--t24 sink/t16 source operator
banks. This is a structured synthetic mix, not the original Em1 dataset. Each
fresh process computed and captured all 2,646 complex entries. Four alternating
pairs with two timed calls per process produced:

- #12: 2151.671, 2441.199, 2132.002, 2125.202 ms
- #13: 1756.136, 1524.030, 1534.754, 1485.799 ms
- pairwise reductions: 18.4%, 37.6%, 28.0%, 30.1%
- median-of-process-medians: 2141.837 -> 1529.392 ms (28.6% lower)
- arithmetic mean: 2212.519 -> 1575.180 ms (28.8% lower)
- peak RSS: 845.3--845.5 MiB for both revisions

Every process reproduced stable output hashes: #12
`e0c6a92d...09711`, #13 `fc218849...6898`. Relation derivation changed
1,470/2,646 rounded entries; the maximum #12/#13 absolute difference was
2.846e-14 and the maximum difference scaled by `max(|#12|,1)` was
1.437e-14. An independent dense complex128 reference checked all 2,646 entries:
neither build had an entry above the existing 1e-12 scaled-error gate, and the
worst table error was 3.015e-14. Thirteen selected entries per table, including
the largest changed entries, were also checked using NumPy extended complex
arithmetic. Both builds had zero failures; #13's worst scaled error was
1.310e-14. The ordinary unrelated six-table control remained byte-identical
between revisions at `53033654...65b3fa`; its one-process timing was noisy
and is not ranked.

This run's harness source SHA-256 was `fab17b3c...58488`; exact linked #12
and #13 executable hashes were `46acf26d...65b1` and
`d4dc6ebd...fa2fad`. The Xeon 8573C host exposed no thermal/throttle
counters, so hardware acceptance remains blocked. No system setting changed.

**Decision:** keep #13 as a draft. The general six-table structured win now has
repeatable timing, all-output capture and independent accuracy support. It is
still not an Em1 or competitor result. The original seven report-stage
propagator/perambulator blocks and authenticated ensemble identity remain
missing. The 4525 ms versus 95.6 ms oneMKL cell, original-i9 thermal gate,
matched openQCD 2.4.3 DFL, QUDA, full configurations, native Arm/Hopper and
distributed evidence remain open. Do not merge #13 independently of #12.


## 15 December 2026 · Rejected Dirac Krylov reduction fusion

Exact production parent remained draft [#8](https://github.com/oussama-lassiri/bismuth/pull/8)
`16dfac88779ddaff8024406a147e4074d10f5f02`; its `src/dirac/solver.rs`
SHA-256 was `18bba5b8...af50b`. No overlapping Dirac branch or source commit
appeared before this experiment. Rust 1.100.1 (`20ddd017`, LLVM 23.1.5)
built the exact PR #8 library at `58390ef2...59dda` and recovered
`bench_openblas` at `7e00c434...1594`. The harness source was
`4e81eadc...199ce8a`.

Two strikes tested the same general hypothesis: remove full Krylov-vector
memory passes without changing the Schur operator, public API, convergence
threshold or two-source dispatch.

1. The first 24-addition/4-deletion trial fused the s- and r-norm reductions
   into existing vector updates. Patch/source SHA-256 values were
   `4583dbc2...97dfb3` and `8336efa4...0c8bd`; its library/executable hashes
   were `6a1338d6...a662d` and `59c00b5c...7821f`. All 60 tests passed.
   Four alternating fresh-process pairs gave PR #8 solve times
   21.5823/19.2205/19.1622/18.6901 s and trial times
   19.8920/19.5529/18.7199/19.3295 s. The trial won only two pairs; its
   median was 19.4412 versus 19.1914 s (1.30% slower), despite a 1.48%
   arithmetic-mean improvement. This is unstable, not a win.
2. The cumulative 59-addition/6-deletion trial also combined `dot(t,s)` and
   `norm2(t)` into one traversal. Patch/source SHA-256 values were
   `bab4e3c7...79376b` and `f46db4fd...782564`; library, executable and
   test hashes were `97f437a7...73f00`, `197c09a3...a25f` and
   `cc2456c1...675a`. All 60 tests passed. A baseline-first pair measured
   17.7189 versus 18.2913 s (trial 3.23% slower and 53 versus 52 iterations).
   The reverse-order pair measured 17.9243 versus 17.5943 s (trial 1.84%
   faster). Across the two pairs the trial median was 17.9428 versus
   17.8216 s, 0.68% slower.

Every run used four pinned CPU workers, four deterministic sourced RHS, fresh
processes and the recovered `bench_openblas` path. Input SHA-256 values were
`7711efeb...9515` for the generated open-boundary field and
`f6431ffa...edd5` for all four RHS. Independent residuals stayed at or below
1.925e-11 and peak RSS stayed 5031.6--5031.8 MiB. The host exposed no usable
thermal/throttle counters and no system setting changed.

**Decision:** reject both trials and keep #8 unchanged. The second strike did
not produce a repeatable advantage and changed reduction order enough to add an
iteration once. Do not retry reduction fusion without a materially different
mechanism. This is generated-field evidence without an authenticated Wuppertal
ensemble ID and is not an Em1 result. The recorded openQCD 2.4.3 DFL timer
remains faster at 4.23 s/source. The 113 s is the whole process, including
18.2 s of solves and exports. The remaining roughly 94 s includes both setup
and process overhead. Separate that from steady state and aggregate-rank memory. Genuine ensemble inputs, all 800 equations, matched plain/DFL
interleaving, QUDA, original-i9 thermal gate, native Arm/Hopper and distributed
evidence remain open. Next CPU work should profile the accepted #8 binary on
the original gate and test a reusable packed gauge/clover representation only
with setup, amortization, accuracy and peak memory reported separately.


## 15 December 2026 · Original report revision recovered and scoped

GitHub now resolves all three requested historical revisions exactly:

- `2934ee75e57a826ca81c13738778ff6cd2f94c19` is D07b, the
  `src/complex.rs` cancellation change.
- `4c86b70c92ce08159545c24aeec1f1d946e952dd` is 45 commits after D07b.
- `e7d156fb1db2216328df3bae1c398fda2a09baa4` is exactly one documentation
  commit after `4c86b70`; the comparison reports no library-code change.
- main is two commits after `e7d156f`, and commit
  `ebfb9938b95e6f03e7b5f2b44a2fc8a52c86226e` added
  `KNECHTLI_BENCH.md`.

The report's exact source is therefore identifiable. Eight key 4c86b70 Git
blobs were checked against the recovered unversioned `dirac-trial` snapshot.
`src/dirac/gauge.rs`, `src/dirac/op.rs`, `gpu/dirac_gpu.cu`,
`gpu/meson_gpu.cu`, `src/capi.rs` and `Cargo.toml` match exactly.
`src/complex.rs` and `src/dirac/solver.rs` do not: recovered blob IDs
`8de72735...` and `6366b4b0...` differ from exact 4c86b70 IDs
`94172ae8...` and `7aa508c8...`. The unversioned snapshot must not be used
as an exact 4c86b70 build for those files.

**Archive correction, 15 December.** The original working directory is
absent here, but the [benchmark archive](https://github.com/oussama-lassiri/bismuth/tree/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1)
does include the runner, raw logs, checksums and council review. Its
[original harness](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/src/bin/bench_knechtli_em1.rs)
hashes to `d8a5cb44986cf893973852d230b9f57ad92840454653e33fe0827ff4aad30dca`,
matching `results/artifacts.sha256`. That manifest names executables, scripts
and libraries. `results/inputs.sha256` has the two gauge hashes and openQCD
archive only. Neither authenticates the missing matrix files. The original
run used its own executable. Keep those results historical and use only
`bench_openblas` for fresh timing.

The two 382,205,976-byte fields available here do match the report hashes:
periodic `1a0286f2...8cb84` and open `7711efeb...9515`. They are generated
48x24^3 fields, not authenticated Wuppertal Em1 configurations. The report also
states that its 200 vectors/time were random orthonormal vectors rather than
the paper's Laplacian eigenvectors, its operators were only pattern-matched,
and its 1,300 inputs were random. The original seven 800x800 Stage-1 perambulator
blocks remain missing. Regenerating operators from the harness is possible,
but their original file hashes are not in either manifest. The reported
4525 versus 95.6 ms and six-table batch remain unreproduced.

**Decision.** Use 4c86b70 from GitHub for historical A/B work. Keep PR #13
in the structured control category. The archived scripts refer to another
host and are not the current gate. Recover or regenerate all seven blocks
with verified provenance, then run through `bench_openblas`. Independently
check authorized ensemble data against its own provenance.

## 15 December 2026 · Related projection storage and accuracy

[Draft #14](https://github.com/oussama-lassiri/bismuth/pull/14) at
`a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a` stacks only on exact #13
`e65410f7961260b261f4708f6e236c45857116c5`.
[Build, inputs, rejected parallel copy, raw timings and errors](em1/TABLE_STREAM_20261215.md).
All 64 release tests passed. The new implementation streams related dense
blocks into trace and verification tiles. Every tested table still agrees
bitwise with #13. Six-CPU development medians for the substituted n=800
single and six fell from 317.89 to 302.52 ms and 1907.28 to 1735.98 ms.
Peak memory fell by about 136 MiB each. All eight paired medians improved.
The 1300 control, unrelated profile and partial matches had mixed timings.
No original-host acceptance.

In separate direct fresh processes, OpenBLAS 0.3.30 outer threading won all
four batch pairs at 1385.25 versus 1689.26 ms, using 990.5 versus 707.8 MiB.
The [checker](em1/check_tables.py) passed all 2646 entries for both. In the
single case both engines and #13 missed strict 1e-12 relative error at indices
139, 427 and 428 despite passing the combined test. An exact dot on #13's
stored projections still missed all three. Rounding extended projections with
eight extra bits then tracing in extended precision passed those three in a
diagnostic only. Try general residual projection and independent holdouts.
Do not change the verifier or tune to those indices. OneMKL on the original
seven blocks, genuine ensemble, current upstream rivals, thermal evidence,
native GPU, Arm and distributed runs are still open.

## 15 December 2026 · GPU basis lookahead, host validation only

[Reproduction, source hashes and device gaps](em1/GPU.md). The optional
comparison generator overlaps the next upload with the current sink's work
when at least three slots fit but the whole basis does not. Its four-slot
model retains 2204 uploads for 50 batches, equal to the existing grouped
schedule. The generated CPU ordering checks passed 178880 schedules. A
deliberate slot alias was rejected. The original scatter and capacity tests
passed. There is no CUDA build or native timing for this variant. Recheck
FP64 residuals, convergence, all output bytes, memory, overlap and clocks on
the actual device before comparison to grouped, original and QUDA.

## 15 December 2026 · Four-source Schur checks and CPU trial rejection

[28 processes, hashes, rerun and rejected patches](em1/DIRAC_LANES_20261215.md).
Stay on #8 at `16dfac88779ddaff8024406a147e4074d10f5f02` for the CPU
solver experiments. Packing real and imaginary lanes into one AVX2 register
won all eight exploratory pairs, then lost all four open-boundary pairs in
the integrated build. All solves reached full residual below 2e-11. Each
build passed 120 scalar checks. Only the preflight is proposed in
[draft #15](https://github.com/oussama-lassiri/bismuth/pull/15).
Draft #14 also passed four cancellation, seven Dirac and six solver integration
tests. No hardware acceptance. Next isolate deflation setup and reuse on the
same source bytes and track true residual by source. Keep projection
refinement separate from the exact rounded-product guarantee.

## 15 December 2026 · Independent accuracy mode for the BUW table driver

[Reproduce, source, full errors and process records](em1/precision/README.md)
at `eb44b14a76cbe06d2d9a3f496bb6563d7d49e9da`. No production dispatch
change. Against an independent split-product reference on the substitute
single, all 441 entries passed strict 1e-12 relative error with projection
residuals (worst 1.093e-13). Draft #14 again missed three. All 2646 batch
entries and 441 generated 1300 entries passed for both builds in both
orders. Three fresh generated sizes and dense i128 tests also passed.
The new mode uses less memory but took 1478.5 versus 302.9 ms single,
11093.3 versus 2056.6 ms six and 11806.8 versus 1032.2 ms control. Keep
the default exact verifier. Next measure how often a conservative error
bound can avoid full recomputation. Original seven blocks and hardware
gate still open. Inventory revision 9 adds ExBLAS and ozIMMU as unmeasured
precision controls.

## 15 December 2026 · Projection retries and integer trace experiment

[Retrospective bounds on all nine tables](em1/precision/SCREEN.md) used
#13's stored rounded matrices. Even measured error norms implicated all
28 dense operators on the single, and 1191 of 2646 entries in the batch.
Reject whole-operator retries driven by this test. [AVX-512 IFMA trials](em1/IFMA_20261215.md)
on #14 failed too. The first spilled, the second passed all 65 release
tests but split orders on every cell. Single 317.775 to 316.614 ms, six
1805.337 to 1825.578 ms, peak up 4.7 and 5.1 MiB. All captures bitwise
identical. Retain neither trial. Continue from #14. Next test improved
production packing across multiple jobs, without changing projection or
verification arithmetic. Keep the BUW pilot separate from these screens.

## 15 December 2026 · Offline CPU pilot v4

[Installer and reviewer](em1/precision/BUW.md) at fc76d8b8037ff81711553b09ea643d222a1e820f
extend 3.1 with #13, #14 and an independent compensated path.
[Two LP64 builds](em1/precision/BUW_TESTS.md) passed 160 generated n=160
process checks and the tools rejected 12 invalid cases. On one worker
SciPy 0.3.30 took 10.04 and 9.83 ms versus #14 at 38.40 and 33.41 ms.
Missing thermal counters preclude a verdict. Inventory revision 10
distinguishes the older CORE2 build. Test small-pool dispatch against
stored arithmetic. Keep all seven original inputs and the i9 gate open.

## 15 December 2026 · Corrected source order, holdout scaling and v4 review

[152 trial records](em1/STORED_20261215.md) from #14
a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a. Reject compact dispatch
below four workers. It changes 343/441 outputs and adds a strict miss at
800. Restoring the source imaginary product order fixed the discrepancy
in the stored variant but wider panels lost other cases. Keep the two
compensated variants out as well. [Pilot log checks](em1/precision/review.py)
at 18248a85b7fd6abbfd1faa9a59b123c1490ed65b and [17 mutations](em1/precision/test_review.py)
passed on each ABI. The refreshed v4 pilot hash begins 4b0281bbacf2.
[144 more processes](em1/WIDTH_20261215.md) checked every entry on two
new randomized controls. OpenBLAS led both repeats on one and three workers
at 276 and 388. Six workers split at 276, favor #14 at 388. No thermal
verdict. Inventory v11 adds ConCorD as an unmeasured planning control.
Next check computing ordered cancellation norms with the projection that
owns them. Original seven blocks, real ensemble, physical i9 gate,
deflated openQCD, QUDA, Arm, Hopper and full configurations remain open.

## 15 December 2026 · Ordered scans rejected, exact verification in progress

[320 norm processes and patches](em1/NORMS_20261215.md) at
5f22337875ef7cb0fc8df768b210cfa51dc55970. Early scans lost all four
1-worker 388 pairs. Post-trace scans improved the 3-worker batch by
6.9% but lost five of six 6-worker singles on a bypassed path. Keep
neither change. The [inventory](em1/RIVALS.md) at
dbdabfcbfbdf27979a16b81e5df7e48b27cfb857 adds AWE as an unmeasured
precision alternative and consolidates CPU and solver controls.

Resume from #14 a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a. Investigate
sparse and over-budget exact checks without relaxing the 32 MiB digit
limit. Separate plain OpenBLAS from vendor projection and trace followed
by Bismuth exact verification. Retain all misses on the substituted
800 single. No original seven blocks, accepted i9, native GPU or genuine
ensemble. All previous solver, scaling and full-configuration gaps remain.


## 15 December 2026 · Bounded exact-cancellation passes

[Draft #16](https://github.com/oussama-lassiri/bismuth/pull/16) at
`536c76ab6ad5c47fbfc92e47e8a3ce841bb50205` stacks directly on #14.
[Implementation, 144-process evidence, errors and memory](em1/BOUNDED_PASSES_20261215.md).
Split active exact-product components into balanced passes when one allocation
would exceed the unchanged 32 MiB digit bound. Keep sparse cases below one
AVX2 register per four banks on the scalar path. The source change is 70
additions and 7 deletions in `src/complex.rs`. All 82 available unit and
integration checks passed. Every #16 output was byte-identical to #14 and
every capture passed an independent 1e-12 reference.

Against #14, process medians improved from 305.082 to 222.632 ms at sparse
n=800, 6242.155 to 1271.863 ms at dense n=1216, 6658.089 to 1551.003 ms at
dense n=1300 and 1872.590 to 1271.857 ms for the repeated six-table control.
The last control is synthetic and repeats one table six times. It is not Em1.
Plain OpenBLAS failed 20 sparse entries and 120 batch entries. OpenBLAS plus
the same exact repair passed, but #16 was 1.48x faster at sparse n=800 and
1.73x faster on the repeated batch with about 283 MiB less peak RSS. On dense
controls plain OpenBLAS passed and remained about 22–29% faster. The correct
hybrid also remained about 3.6% faster. Keep the overall goal open.

Next table work should remove redundant bank scans or share projection data
across exact passes without changing rounding, cancellation triggers or the
memory bound. Original seven matrices, oneMKL replay, physical i9 thermal
gate, genuine ensemble, deflated openQCD, QUDA, native Arm/Hopper,
distributed and full-configuration evidence remain open. No merge.


## 15 December 2026 · Compact exact trace digits

[Draft #17](https://github.com/oussama-lassiri/bismuth/pull/17) at
`431f2888619c6c3444a956b4c5e0f30fe3159c35` stacks directly on #16.
[Build, 52 process records, errors and memory](em1/COMPACT_DIGITS_20261215.md).
Store the four unchanged 64-bit trace digits separately from a signed 16-bit
exponent. This removes six alignment bytes per tile record and reduces dense
n=1216 and n=1300 from three full-bank exact passes to two under the unchanged
32 MiB digit budget. One file changes by 22 additions and 15 deletions.

All 82 available checks passed. Every n=800, n=1216, n=1300 and 2646-entry
batch capture was byte-identical to #16 and passed an independent 1e-12
extended reference. Against #16, dense n=1216 improved 8.1% with 4/4 paired
wins and n=1300 improved 5.3% with 3/4 wins. Sparse n=800 and the repeated
batch split orders and are unresolved, not wins.

Eight additional n=1300 pairs against OpenBLAS 0.3.30 plus the same exact
repair split 4-4. Median process times were 1498.621 ms for #17 and 1516.697
ms for the hybrid. This removes the prior confirmed 3.6% hybrid lead on this
replay but establishes no winner. #17 used about 377 MiB less peak RSS. Plain
OpenBLAS still has a confirmed dense advantage. Next target that projection
path while keeping production vendor-independent. Original seven matrices,
oneMKL, physical i9 thermal gate, genuine ensemble, deflated openQCD, QUDA,
native Arm/Hopper, distributed and full-configuration evidence remain open.


## 15 December 2026 · Exact common-phase zero proof

[Draft #18](https://github.com/oussama-lassiri/bismuth/pull/18) at
`608d7138129393303432072ed56f1ec24562cd77` stacks directly on #17.
[Build, raw dense samples, errors and memory](em1/PHASE_ZERO_20261215.md).
While compact trace packing already reads every projected value, retain a
proof that each bank is exactly `im = re` or `im = -re`. Opposite phases
make each imaginary product pair exact additive inverses. Skip repair only
when the computed imaginary result is already zero. Every other component
keeps the existing screen and exact repair. One file changes by 44 additions
and 13 deletions.

All 83 checks passed. Every n=800, n=1216, n=1300 and 2646-entry batch capture
was byte-identical to #17 and passed the independent 1e-12 reference. Against
#17, dense n=1216 improved 17.1% and n=1300 improved 18.9%, each with 4/4
paired wins. Sparse n=800 and the repeated batch are unresolved and not
claimed as wins.

Against correct plain OpenBLAS, n=1300 split 2-2 at 1219.249 versus 1224.304
ms. n=1216 still favored OpenBLAS in 4/4 pairs at 991.294 versus 1028.347 ms,
a 3.7% rival lead. #18 used roughly 201-378 MiB less peak RSS. The earlier
22-29% dense loss is therefore closed to unresolved at n=1300 and reduced,
not eliminated, at n=1216. Next target that remaining cell. Original seven
matrices, oneMKL replay, physical i9 thermal gate, genuine ensemble, deflated
openQCD, QUDA, native Arm/Hopper, distributed and full-configuration evidence
remain open. No merge.


## 15 December 2026 · Runtime AVX-512 trace kernel

[Draft #19](https://github.com/oussama-lassiri/bismuth/pull/19) at
`e416608f8ae7bfa5ddbfbaac39d604818f96b088` changes one dispatch call.
[Build, raw timings and rejected 16x6 route](em1/TRACE_AVX512_20261215.md).
The existing bitwise-equivalent AVX-512 8x6 kernel now handles final trace
tiles where available; AVX2 remains the fallback. All 83 checks passed and
n=800, n=1216, n=1300 and batch6 captures stayed byte-identical.

Against #18, dense n=1300 improved 4.0% in 4/4 pairs and n=1216 improved
2.6% in 6/8. Sparse n=800 split 2-2 with 0.15% median difference. The batch
was noisy and gets no speed claim. OpenBLAS still won 5/6 n=1216 pairs at a
2.4% median lead while using about 332 MiB more peak memory. A wider 16x6
kernel lost 3/4 and is rejected. This is synthetic evidence, not an Em1 result.
The physical i9 gate and every previously listed external evidence gap remain
open. No merge.


### n=1300 competitor correction

A later six-pair #19 versus OpenBLAS replay favored OpenBLAS in all six.
Medians were 1168.577 and 1121.444 ms, respectively, a 4.2% rival lead.
Peak RSS was about 1052 versus 1429 MiB. This supersedes the earlier local
n=1300 tie. Both n=1216 and n=1300 dense competitor cells remain open.


## 16 December 2026 · Inline Dirac neighbor validation

[Draft #20](https://github.com/oussama-lassiri/bismuth/pull/20) at
`6f28501f9457e63107948b4ac8443eb3e5eed726` stacks directly on #19.
The fused f32 W=8, f64 W=4, batched f32 and single-RHS f32 traversals no
longer scan every lattice neighbor in a separate validation pass. Structural
sizes remain checked before execution and each already-loaded live neighbor
is range-checked before any raw pointer is formed. A corruption regression
proves an index equal to `half` still panics before pointer use.

All 84 available checks passed: 67 library, 4 cancellation, 7 Dirac and 6
solver checks. On a synthetic unit-gauge `[16,16,8,8]` lattice with six
pinned Xeon Platinum 8573C CPUs, three warmups and 31 f32 W=8 Schur
applications per fresh process, the candidate won 6/8 alternating pairs.
The median of process medians moved from 2.977248 to 2.775479 ms (6.8%).
Checksums matched in every process. The VM was noisy, including two large
baseline outliers, so this is a draft result pending a quiet physical-host
gate, varied volumes, rough/genuine gauge data and end-to-end solver timing.
It is not an openQCD, QUDA or Em1 comparison.

Exact local build information: Rust 1.100.1, edition 2021,
`-O -C codegen-units=1 -C llvm-args=-align-all-functions=6`;
`src/dirac/mrhs.rs` SHA-256
`9be7b42cae52422e179c0b311526166f94cb8715947ff6d5a896c5f138200d1a`,
rlib SHA-256
`b6271af1f0af24e8fe4c1086ba00fd59de9a3107e2667508d6521175000479f7`,
and local Schur harness SHA-256
`41ac01872f3b848e1bad7d8f7dc187ff2b5cf2e7d591786de0adc8b591ca4bed`.

Two trace-kernel experiments were rejected and production restored to #19.
Unrolling the AVX-512 8x6 K loop by two kept every n=1216 capture at
`e93ea2c14ac37657cb15ceaaddcb8b6a8b1c902d8e4c855813975235fc160a6d`
but won only 1/4 pairs; median process time regressed from 1136.771 to
1164.304 ms. Removing the AVX-512 software prefetch also kept identical
captures but won 1/4; medians regressed from 1141.164 to 1153.560 ms. Do not
repeat either approach on this host without new evidence.

The overall goal remains open. Next attainable work is the physical replay of
#20 and matched end-to-end Dirac solver profiling. Deflated openQCD 2.4.3,
genuine ensembles, original seven Em1 matrices, oneMKL, QUDA, GPU basis
traffic and projection, native Arm/Hopper, distributed scaling, thermal
records and full operator/configuration coverage remain unresolved. No merge.


### End-to-end correction: inline validation rejected

The end-to-end gate rejects draft #20 despite its favorable synthetic Schur
micro-control. On a rough thermalized `[8,4,4,4]` field with eight right-hand
sides, tolerance `1e-12`, 449 matvecs and four restarts, all 16 fresh
alternating pairs preserved independent residual
`1.82723721195199058e-13` and solution checksum `c855c7254af093ca`.
The inline-check candidate won only 7/16; median solve time was 655.616 ms
versus 579.616 ms for #19, a 13.1% regression. Draft #20 is closed. Do not
infer solver progress from its 6.8% unit-gauge microbenchmark result.

A branchless single preflight reduction was also tested on the same control.
It won 9/16 with medians 436.989 versus 448.614 ms, only 2.6%, below the
unchanged 3% acceptance gate and split under noise. It remains rejected/
unresolved and was not proposed for production.

A follow-up solver-scoped immutable validation token passed all 84 checks and
preserved the same iterations, residual and checksum. It also failed the
end-to-end gate: 7/16 paired wins and medians 426.764 versus 410.825 ms, a
3.9% regression. Reject this implementation as code-layout-sensitive. The
next useful work must profile and change the actual Dirac hot path rather
than relocating validation. These are generated-field controls, not genuine
Em1 evidence.


## 16 December 2026 · Single-chunk mRHS scheduler correction

[Draft #21](https://github.com/oussama-lassiri/bismuth/pull/21) at
`c3c0324a6a4eea11d5c499762687cb60b491951d` stacks directly on #19.
The three multi-RHS passes that partition a half lattice into 256-site chunks
now remain on the caller when there is only one chunk. Five other pool
participants previously had no work but still paid publication, wake and join
overhead on every BiCGStab reduction and vector pass. Multi-chunk scheduling,
Dirac arithmetic, convergence rules, dependencies and public APIs are
unchanged.

All 83 checks passed. On the rough thermalized generated `[8,4,4,4]`
control with eight RHS and tolerance `1e-12`, every process retained 449
matvecs, four restarts, independent residual
`1.82723721195199058e-13` and checksum `c855c7254af093ca`.
Across 16 fresh alternating pairs the candidate won all 16; medians were
309.274 versus 360.210 ms, 14.1% lower. A `bench_openblas` n=800 table
control remained byte-identical to #19 at
`acd048c16c2ac3fe3e19dcfeb9a5d9dfc2bdcfbf3914b4acc634b4a77cde913f`,
so this solver-only change does not alter the accepted cancellation path.

Neighboring rough-field controls did not establish regressions: half volume
512 won 12/16 with a 2.6% lower median; 1024 split 8/16 with a 1.3% lower
median; 2048 split 8/16 with a 0.6% lower median. Only the half-volume-256
cell clears the 3% claim gate. Larger solver reductions were already
nondeterministic across repeated executions, including within the same
binary, so every process was accepted only by its independent full residual;
all were below `2.1e-13`.

Reject broader versions. Capping participant count by chunk count regressed
the 512/1024/2048 controls. Keeping reductions serial through half volume 512
lost 12/12 at 512. Caching pointer vectors split 8/16 and was 1.3% slower by
median. Solver-scoped validation caching lost 9/16 and was 3.9% slower.
Do not repeat these on this host without a new mechanism.

This is generated-field evidence, not genuine Em1. It is not a matched
openQCD or QUDA comparison and does not close the deflation gap. Original
seven matrix blocks, physical i9 thermal gate, genuine ensemble, oneMKL,
QUDA, GPU basis traffic/projection, native Arm/Hopper, distributed and full
operator/configuration evidence remain open. No merge.


## 16 December 2026 · Deterministic multi-RHS reductions

[Draft #22](https://github.com/oussama-lassiri/bismuth/pull/22) at
`843b78f94e4492a6d7adee351e5f0a1988d38f8b` stacks directly on #21.
Multi-RHS dot products and norms now store one cache-line-separated partial
per fixed 256-site chunk and combine partials in ascending chunk-index order.
The prior mutex merged worker-local sums in completion order, so repeated
larger rough-field solves could follow different iteration paths. Arithmetic
inside each chunk, convergence rules, the #21 single-chunk path, public APIs
and table cancellation code are unchanged.

All 84 checks passed: 67 library tests, including a new adversarial four-chunk
cancellation-order regression, four cancellation tests, seven Dirac tests and
six solver tests. Repeated half-volume-1024 candidate processes were exact at
330 matvecs, residual `1.21538509900829136e-13` and checksum
`9e6f6f39f3bd0560`. Half-volume-2048 processes were exact at 309 matvecs,
residual `1.97027646242028712e-13` and checksum `244a76f1f8083711`.
Every measured independent full residual was below `2.1e-13`.

On the same six pinned Xeon Platinum 8573C CPUs, fresh alternating generated
rough-field processes with eight RHS and tolerance `1e-12` gave:

| Half volume | Candidate wins | #21 median | #22 median | Change |
|---:|---:|---:|---:|---:|
| 256 | 9/16 | 345.841 ms | 334.744 ms | 3.2% lower |
| 512 | 5/8 | 402.990 ms | 396.890 ms | 1.5% lower |
| 1024 | 11/16 | 522.274 ms | 512.959 ms | 1.8% lower |
| 2048 | 15/16 | 841.267 ms | 781.964 ms | 7.0% lower |

Only half-volume 2048 clears both the paired-win and 3% local gates. The 256
median clears 3% but not the paired-win gate; 512 and 1024 remain below the
claim threshold. The draft is retained because it removes run-to-run solver
nondeterminism, adds the regression and produced no median loss across this
measured range. An initial unpadded fixed-index implementation was about 50%
slower from false sharing and is rejected.

The archived n=800 `bench_openblas` control remained byte-identical across
#19, #21 and #22 for all 441 complex entries at
`acd048c16c2ac3fe3e19dcfeb9a5d9dfc2bdcfbf3914b4acc634b4a77cde913f`.
This is generated-field evidence, not genuine Em1. It does not reproduce the
reported 4525 versus 95.6 ms oneMKL cell or provide matched openQCD/QUDA
evidence. The original seven matrices, physical i9 thermal gate, genuine
ensemble, deflation, GPU basis/projection/convergence, native Arm/Hopper,
distributed and full configuration/operator gaps remain open. No merge.


## 16 December 2026 · Smaller multi-RHS vector chunks

[Draft #23](https://github.com/oussama-lassiri/bismuth/pull/23) at
`626259a07a4384c57ff924f763666791e933936e` stacks on #22.
Elementwise multi-RHS vector passes retain one 256-site serial slice at half
volume 256, but use 128-site chunks above that boundary. This exposes four
rather than two chunks at half volume 512 and eight rather than four at 1024.
Deterministic reductions, arithmetic, convergence, the fused Dirac operator,
public APIs and table cancellation code are unchanged.

All 84 checks passed. The archived n=800 table capture stayed byte-identical
to #22 for all 441 entries at
`acd048c16c2ac3fe3e19dcfeb9a5d9dfc2bdcfbf3914b4acc634b4a77cde913f`.
Every matched rough-field process at a given shape retained its exact iteration
count, independent full residual and solution checksum; the worst observed
residual was `2.03050857530911209e-13`.

On the final guarded binary with six pinned Xeon Platinum 8573C CPUs, fresh
alternating generated rough-field processes, eight RHS and tolerance
`1e-12`, half volume 512 won 15/16 pairs. Its median fell from 413.331 to
355.146 ms, 14.1%. This is the only accepted local cell. Half volume 256
won 7/16 and was 1.5% slower by median; half volume 1024 won 12/16 but was
0.9% slower by median. Both remain unresolved. Unseen half volumes 768, 1536
and 4096 failed the paired gate at 5/8, 5/8 and 4/8 respectively, despite
lower candidate medians. The shared host had severe outliers.

Reject two additional exact-output fusions. Combining `dot(t,s)` and
`norm²(t)` won 2/8 at half volume 2048 and regressed the median by 8.1%.
Folding the residual norm into the vector update split 8/16 and improved the
median only 1.0%, below gate. An unguarded 128-site policy lost 10/16 at half
volume 256; the submitted guard restores its single-slice path. Do not repeat
these variants without a new mechanism.

This remains generated evidence, not Em1. The original seven matrices,
reported oneMKL cell, physical i9 thermal gate, genuine ensemble, matched
deflated openQCD and QUDA, GPU basis/projection/convergence, native Arm/Hopper,
distributed and full configuration/operator evidence remain open. No merge.


### #23 additional table invariance

Single fresh-process output checks, not speed claims: all 2646 six-table n=800
entries matched #19 byte-for-byte at
`7bbc4756961e44a4f152ea68fd3964670550cc1ebce8da3bbcb1815899349b38`.
All 441 n=1300 entries matched #19 at
`c0ea6254707d60e1874e831a8549f93e1f5ae5671c186800fb67db65b50a1b26`.
These are still generated/substitute controls, not the missing original blocks.



## 16 December 2026 · Release refresh and adaptive-chunk checkpoint

[The rival inventory](em1/RIVALS.md) at
`748b1df98ca0de7741c575d5489fcbe6d2163622` now pins OpenBLAS 0.3.34
(`e016600`), BLIS 2.1 (`caf0db6`), tagged QUDA 1.1.0
(`d2320dd`), faer 0.24.4 and OxiBLAS 0.2.4. This changes no ranking.
OpenBLAS 0.3.34 fixes Level-3 and GETRF concurrency races and changes several
LAPACK threading thresholds. Therefore the local 0.3.29/0.3.30 evidence does
not answer the current concurrency, LU or solve cells and must be rerun.
OxiBLAS labels its SME2 path as released under emulation; keep that separate
from a native Arm result. A Hopper QUDA run must pin the actual development
SHA because the newest tagged release is still 1.1.0.

The recovered BUW CPU v4.1 kit passed its complete SHA-256 manifest again.
`test_restore_tables.py` also passed: eight malformed n=8 cases were refused,
both layouts passed, and all six reconstructed blocks passed at n=8 and n=800.
This validates the staging machinery, not the scientific inputs. The original
seven independent matrix blocks, their provider hashes and the genuine ensemble
are still absent, so there is still no Em1 replay or fix claim.

A next Dirac experiment exists only as an unproposed local patch based on #22.
For half volumes above 256 it computes a vector-pass chunk as

`ceil(ceil(h / requested_threads) / 64) * 64`, clamped to 128 through 256,

while retaining one serial 256-site slice at half volume 256. With six requested
workers this keeps the accepted 128-site shape at 512, uses 192 at 1024 and 256
from 1536 upward, avoiding the fixed-128 fragmentation that left #23 unresolved
outside 512. The patched `src/dirac/solver.rs` SHA-256 is
`84d0d6f037165db41de50352bbe92f697ad0dadc37951532ebaff43bc6d8fcf3`.
It has not been compiled or benchmarked: the exact Rust 1.100.1 toolchain used
for #20–#23 disappeared with host scratch cleanup and no compiler is currently
available. No replacement toolchain, PR or performance claim was made.

Resume by restoring the same Rust 1.100.1 build environment, then run all 84
checks and fresh alternating half-volume 256/512/768/1024/1536/2048/4096
processes against #22 and #23. Require exact iterations, independent full
residuals and solution checksums. Recheck the n=800 single, six-table batch and
n=1300 captures byte-for-byte before proposing anything. In parallel, prioritize
a matched OpenBLAS 0.3.34 build and preserve the original seven-block, oneMKL,
physical-i9 thermal, deflated-openQCD, QUDA, native Arm/Hopper, distributed and
full-configuration gaps. The overall goal remains open.


## 16 December 2026 · Original Em1 n=800 gap and thermal audit

[The focused audit](em1/ORIGINAL_GAP_AUDIT_20261216.md) at
`be46233c549d47d6f522619abdd585cb4ec4437c` rechecks the archived real-input
evidence at `a62b6a01031b18a9c609d12f0bdd1cf24fcd830a`. The harness explicitly
targets export `4c86b70`, produces all 441 entries with the shared 42-product
reuse algorithm and compares Bismuth's 24-worker pool with oneMKL
`outer24x1`. The seven original matrix blocks are still absent, so this is an
archive audit rather than a replay on current code.

The raw single-table medians are 4525.449 ms for Bismuth and 95.638 ms for
oneMKL, a 47.32x loss. Batch medians are 27086.680 versus 582.958 ms, a 46.46x
loss. Bismuth saves 250.7 MiB peak memory in the single cell and 269.8 MiB in
the batch. These timing ratios are diagnostic, not accepted results: Bismuth's
package-throttle counter deltas are 0/0/0 for both cells, while oneMKL's are
+9/+20/+6 single and +141/+151/+119 batch. No oneMKL outer-mode n=800 round
passes the unchanged-counter gate.

The archive's floor-based batch field reports zero failures, but strict
no-floor `rel > 1e-12` checking records six Bismuth failures and nine oneMKL
failures over the three rounds (two and three per run respectively). Neither
batch result passes the requested strict rule.

Source inspection identifies the shared cause: after the 42 products, the
`4c86b70` cancellation verifier revisits near-cancelled components with exact
`inverse_dot` scans across all `n*n` elements. The archive reports a
cancelling component in every entry. Bismuth single round 1 used only 39.0 CPU
seconds over 27.4 wall seconds for five calls (about 1.42 effective cores);
oneMKL used 10.7 CPU seconds over 0.8 wall seconds (about 13.38 effective
cores). The loss is therefore dominated by a serial exact-verification tail,
not merely the shared multiplication stage. Any replacement must preserve
Bismuth's exact cancellation output.

The generated n=1300 control remains useful only as localization evidence:
Bismuth records 251.094 ms versus oneMKL 338.376 ms with no strict failures,
showing that the catastrophic loss is cancellation-path-specific. It is not
Em1 evidence.

Resume by recovering and hash-verifying the exact seven blocks, then rerun the
archived binary, last accepted binary and candidates in fresh alternating
processes through `bench_openblas`. Require unchanged throttle counters,
independent high-precision output checks, exact cancellation decisions, strict
batch accuracy and retained raw telemetry. The current review line already replaces that serial fallback with parallel
per-cell repair and exact adjoint-identity handling. On recovered substitute
inputs, draft #12 records 282.61 ms for n=800 and profiles all 441 retained
repairs at roughly 171–177 ms projection plus 74–91 ms exact verification.
That is different-host, substitute-input evidence—not an Em1 result and not
comparable to the original 95.638 ms oneMKL number. Validate every original
cancellation decision against `4c86b70`, then reduce the projection and exact
verification costs without changing output. The
overall goal remains open; no merge.

## 16 December 2026 · CPU telemetry integrity

[Draft #24](https://github.com/oussama-lassiri/bismuth/pull/24) at
`ed9df9fe8ab726311097d6822933e5c595191eb3` stacks on the PR #1 evidence
branch and changes only the offline CPU return reviewer and its mutation test.
The reviewer now validates telemetry shape, timestamps, load averages, sensor
maps and nonnegative throttle counters before using a return. It independently
recomputes `unavailable`, `reset`, `increased` or `unchanged` from the
raw before/after counters and requires the CSV summary to match.

The saved `Bismuth-BUW-CPU-v4-local-evidence.zip` quick return and four-round
return still pass numerical and structural review. Both remain thermally
ineligible because the saved host exposed neither temperature sensors nor
throttle counters; the reviewer reports `thermal=['unavailable']` and exits
with unresolved status 2. Quick runs, reset/increased/unavailable counters,
insufficient independent returns and unstable leaders can no longer exit as a
successful ranking. The reviewer now also fails closed when an `n=800` input
is merely labelled `supplied, provenance requires review`; a thermally clean
run on unverified matrices therefore cannot be accepted as Em1 evidence. The
existing 17 corruptions and five telemetry mutations all fail closed, the
unresolved-exit assertion passes, and direct provenance-gate coverage rejects
the unverified-supplied label while accepting the generated-control label.
This fixes evidence integrity only: no numerical source, output, timing,
threshold or frozen file changed, and there is no Em1 or speed claim.

Use #24 for the next physical CPU return and require nonempty, unchanged
throttle counters before ranking. The Rust 1.100.1 build environment is still
absent, so the adaptive 128/192/256-site Dirac experiment remains uncompiled
at source SHA-256
`84d0d6f037165db41de50352bbe92f697ad0dadc37951532ebaff43bc6d8fcf3`.
Original seven blocks, oneMKL replay, physical-i9 thermal gate, genuine
ensemble, matched deflated openQCD and QUDA, native Arm/Hopper, distributed
and full-configuration evidence remain open.


## 16 December 2026 · Raw CPU capture integrity

[Draft #25](https://github.com/oussama-lassiri/bismuth/pull/25) at
`ae811304ae1d752172e5de809380c40f54cc1b8d` is a focused follow-up to #24.
The offline reviewer now hashes every retained
`<round>.<engine>.bin` output in the parent job directory and requires the
actual digest to match `results.csv`. A copied return directory without its
raw captures is explicitly unresolved instead of being ranked from
self-reported hashes.

The exact pushed files passed all 23 structural, numerical, telemetry,
provenance and capture-integrity mutations. A forged capture is rejected with
`capture digest mismatch`. The saved full return exits unresolved status 2
because its archival bundle lacks both raw captures and thermal counters. The
two saved independent returns also exit 2 because captures and thermal
counters are absent and their fastest eligible leaders are not stable.

The existing runner already retains raw captures next to each `return/`
directory, so a future on-site run can satisfy this check without changing the
timed code. No numerical source, threshold, timing, output, vendor linkage or
frozen file changed. This still does not independently recompute each error
CSV from a retained extended-precision reference array; adding that local-only
replay without exposing scientific data is the next evidence-integrity gap.
The original seven blocks and all performance/hardware gates remain open.


## 16 December 2026 · Independent per-entry replay

[Draft #26](https://github.com/oussama-lassiri/bismuth/pull/26) at
`aca8f0222f8b1b70bb68245785c86770c8704dc2` is stacked on #25. Future BUW
jobs retain the independent extended-precision table reference locally as a
deterministic 36-digit `reference.csv`, record its SHA-256 in metadata and
keep it beside the raw captures rather than inside the shareable return
directory. The offline reviewer parses it as long doubles, validates its shape
and finiteness and recomputes every absolute and relative error for every
441-entry table from each actual raw capture.

The exact pushed files pass all prior 23 mutation cases plus direct forged
error-summary and forged-reference-digest checks (25 checks total). A forged
entry fails with `error evidence mismatch`; a forged reference digest fails
with `reference digest mismatch`. The 36-digit representation round-trips
exactly to `np.clongdouble`. The staging replacement matches exactly once and
the generated `run.py` passes Python syntax compilation. The timed Rust binary
and cancellation arithmetic are unchanged.

Old saved returns remain unresolved because they predate this reference and
their archived bundles omit raw captures. This improves only future on-site
evidence and makes no retroactive result claim. The original seven matrices,
authenticated provenance, physical thermal gate and matched oneMKL replay
remain the immediate blockers.


## 16 December 2026 · Adaptive Dirac artifact rejection and draft #27

The previously archived adaptive source checkpoint above is **not build
evidence**. The preserved
`build/pr24-dirac-adaptive-vector-chunk/libbismuth.rlib` is byte-for-byte
identical to #22 at
`c7ee76a9f90eb4b2458f5d8cf641dd7bbe9b51c9094159d69269dcd2899f6d19`.
Its saved `bench_dirac_solve` and `bench_dirac_scale` are also exact #22
copies at
`7a92d770857b918ffe0b3b3d2686ca52a01addbf61e288db1632b74c2cd77336`
and
`e24e8386a79f85135ded9bf2a3df082129e22107a95402d80df69a2518755e01`.
The 67 library, four cancellation, seven Dirac and six solver checks pass, but
they revalidate #22 only. Do not time or cite those binaries as adaptive.
This closes a false-provenance path without changing any accepted result.

[Draft #27](https://github.com/oussama-lassiri/bismuth/pull/27) is a new,
source-only follow-up stacked on the genuine #23 head
`626259a07a4384c57ff924f763666791e933936e`. Commit
`96a29fc8d4a2fadd4ffdc055119915890658d523` replaces fixed 128-site
elementwise mRHS chunks with the 64-site-aligned value nearest the ideal
per-worker share, clamped to 128 through 256. With six requested workers the
expected chunk/job pairs are 256/1 at half volume 256, 128/4 at 512, 128/6 at
768, 192/6 at 1024, 192/7 at 1216, 256/6 at 1536 and 256/8 at 2048. This
preserves #23's accepted 512 policy while targeting its unresolved larger
cells. Reduction chunks/order, arithmetic, convergence, public APIs and table
code are unchanged.

The exact pushed solver blob is
`e530faf29142ce0aa1f81a4c99119c1d8ebd8a39`, with SHA-256
`777c7ed872a2557ef8b365c29ccb857db9ef3633aa4142305a11964341fb03e5`.
A focused Rust regression test fixes the expected six-way cases. An independent
static sweep passed 28,707 scheduler checks over thread counts
1/2/4/6/8/24/64, every half volume 0 through 4096 and large boundary cases,
with complete nonoverlapping coverage.

#27 is `IMPLEMENTED_UNVERIFIED`, not accepted: this host still lacks the exact
Rust 1.100.1 compiler, so there is no candidate binary, Rust-test result,
correctness replay or timing result. Resume by building that exact commit,
running 84/84 checks, verifying exact iterations/residuals/checksums and
`bench_openblas` n=800/six-table/n=1300 invariance, then alternating fresh
six-CPU #23/#27 processes at
256/512/768/1024/1216/1536/2048/4096. Reject any loss at the accepted 512 cell
and require the original paired-win plus 3% gates elsewhere. The original
scientific inputs, physical thermal gate, matched oneMKL/openQCD/QUDA and
remaining hardware/operator coverage are still open. No Em1 claim.


## 2026-12-16 build-attestation follow-up — PR #28

Status: `IMPLEMENTED_EVIDENCE_ONLY` on draft PR
[#28](https://github.com/oussama-lassiri/bismuth/pull/28), stacked on reference-replay
PR #26. Base is `aca8f0222f8b1b70bb68245785c86770c8704dc2` and head is
`857e52f230ecbdeac7d582adb61b802d40831153`.

The preserved executables in the earlier adaptive work directory were rejected:
their hashes are byte-identical to the accepted PR22 executables, so their passing
checks do not validate the adaptive source and no adaptive timing claim is
permitted. PR #28 closes that evidence-integrity hole by pinning each staged
source-tree SHA-256, injecting a staged-copy-only linked-library source identity,
recording the complete identity manifest, pinning the full Rust compiler identity
and making the reviewer fail closed on any mismatch. Older returns remain
readable but unresolved because they lack attestation.

Exact pushed blobs:

- `buw.py`: `e877cbaeabd429bf5aa04abd46e81bdf1917abb3`
- `review.py`: `409abec915108ea4e0e15263edc284be5efc2fe0`
- `test_review.py`: `19f7dad7204fb86d4d75664f38b21152ceecbe67`
- `BUW.md`: `2d58f07b1b4b1970de5c6093f36bde98ef7dc514`

Validation: all four pushed files were fetched back and matched the locally
validated contents exactly; Python syntax compilation passed; the reviewer
mutation suite passed 28 rejection checks, including compiler identity,
linked-binary/source identity and source-manifest mismatches; archived
`bench_openblas.rs` and runner staging anchors passed. This changes no timed
production kernel and makes no Em1 performance claim.

Next acceptance step: run an independent full BUW return from PR #28, confirm
every result row carries the expected linked source identity and then review the
raw/reference/thermal gates. PR #27 remains source-only and must be compiled from
its exact head before any timing. The original seven scientific matrix blocks,
native Arm/Hopper, distributed runs and matched openQCD/QUDA hardware remain
open evidence gaps.


### PR #27 balanced-span correction

PR #27 advanced to head `38c8dc5755dbb2d631a822f2266c9d513dc4ba70`
after a source audit found that nearest-ideal chunk size is not the correct
objective for the dynamic atomic work queue. The scheduler now evaluates the
allowed 128/192/256-site jobs, minimizes predicted per-worker critical-path
span and breaks ties toward the larger chunk to reduce dispatch and atomic
overhead. At half volume 2048 on six workers this changes 256/8 jobs with a
modelled 512-site span to 192/11 jobs with a 384-site span. Expected chunks at
256/512/768/1024/1216/1536/2048/4096 are now
256/128/128/192/256/256/192/256.

The exact pushed solver blob is
`af099c47ae03e2726fa5c3d82ba7796fdd509f40`, SHA-256
`f7759734ff5ca6d8bd8be2e52d21fb92d6d3f2876b320488a56e7f3132c3996b`.
The pushed bytes match the locally checked source. A Python mirror passed
28,679 checks over thread counts 1/2/4/6/8/24/64 and every half volume 0
through 4096, including exact coverage and discrete-optimum/tie-break checks.
The Rust test contains the same exhaustive policy assertions, but has not run
because Rust 1.100.1 is still unavailable. This is a more precise scheduler
hypothesis, not a timing result; all correctness, table-invariance and fresh
alternating-process acceptance gates remain open.


### PR #28 compile-time source gate

A second attestation audit found that staging-time source hashes alone left a
window for a file to change before compilation while retaining the injected
identity constant. PR #28 now closes that window at head
`684052ad8f22139c52e45f7e65341951b3a0efbf`. Staging writes
`BUILD_SOURCES.sha256` over all 117 Rust files after identity injection;
`build.sh` verifies it immediately before rustc runs; metadata records its
digest; and the reviewer pins the exact expected value
`dcae38222f9fd2f7cb0a9bbd933184790efcf7d0db84e5d45e5db07ffd3315cf`.
Older returns missing either source-map or compile-time-manifest attestation
remain readable but unresolved.

The exact current blobs are `buw.py`
`c617e5191c9774d1fc1b43d56ea14c4bb062fd94`, `review.py`
`b7e9ed0479983e903a273d7d2a0d446eb0ba5e63`, `test_review.py`
`874a10ead72a887a1657d93eae1849f0257a9d6d` and `BUW.md`
`7ad464fc900e18363fad5f0330899dcbcde38c86`. All were fetched back
byte-for-byte. Python syntax checks and 29 fail-closed mutation cases passed,
including changed compile-source manifest. This is still evidence plumbing,
not a performance or Em1 claim.


### Rival refresh: cuBLAS and current release controls

The rival inventory advanced to blob
`a446d012e4cbe7c35f60f0b192b4d6c70decc8f9` after a primary-source
release check. The OpenBLAS 0.3.34, BLIS 2.1, faer 0.24.4, OxiBLAS 0.2.4,
openQCD 2.4.3, tagged QUDA 1.1.0 and oneMKL 2026.2 targets remain current.
NVIDIA's archive now identifies cuBLAS 13.10.1 (November 2026). Its patch
notes also record a Hopper concurrent-GEMM correctness failure with nonzero
beta fixed in 13.1.2, so the Hopper matrix now requires exact patch identity
and concurrent-load correctness rather than accepting an unqualified CUDA 13
run. CUDA 13.0 Update 2 opens refreshed Hopper SYRK/HERK cells. These are
test-scope changes only; no rival timing or ranking changed.


## 16 December 2026 · Fresh fixed-chunk Dirac replay

[Raw fresh-process evidence](em1/DIRAC_CHUNK_FRESH_20261216.md), blob
`4293909f87448b22fda376e46f80829669b6dced`, compares the exact #22 and
#23 Dirac binaries on six pinned CPUs. Two reversed-order process pairs at each
size reproduced identical iterations, independent full residuals and solution
checksums between builds. #23 cleared the 3% paired-win gate in both orders at
half volumes 512 (+10.040%, +9.880%) and 1024 (+6.008%, +18.179%). Results at
768, 1536 and 4096 changed sign with order; 2048 improved only 1.056% in one
pair. Those cells remain unresolved, and median-of-two values are not accepted
scores.

The same exact #22/#23 binaries were also run through `bench_openblas` on one
generated n=1300 dataset. All four fresh-process 441-entry captures were
byte-identical at
`f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37`.
This establishes table-output invariance across the Dirac-only source change,
not a table-speed ranking. After timing, the exact #22 and #23 binary sets each
passed a fresh 84/84 replay: 67 library, four cancellation, seven Dirac and six
solver checks. Those checks revalidate the measured parents only, not #27. Two additional reversed-order pairs were then run at every unresolved size.
Across four pairs, 768 still has one loss despite a +13.791% median; 1536 and
4096 each have two wins and two losses; and two of four 2048 wins fail the 3%
gate, with a +1.973% median. None is accepted. Equal four-pair sampling of the initially clean cells left
512 with four wins above 3% and a +12.201% median, but downgraded 1024: its new
pairs were +1.690% and -2.014%. Only the six-CPU 512 timing cell survived that grid, still without thermal
acceptance. A CPU-budget holdout then rejected generalization at 512: one CPU
changed sign (+10.488%/-3.351%), two CPUs lost both pairs
(-5.004%/-23.225%), and four CPUs produced +22.509%/+0.142%, with one pair
below gate. Iterations, residuals and checksums stayed identical. Absolute
scaling was non-monotonic on this shared host, so this is rejection evidence,
not a thread-scaling score. At 512 the exact #27 source predicts 256-site
chunks for one/two workers and 128-site chunks for four/six, directly targeting
the exposed budget dependence; it remains uncompiled and unmeasured.

The host exposed no usable temperature or throttle counters. None of these
fresh timings is an accepted hardware result. They support preserving #23's
128-site policy at 512 and 1024 but do not validate one fixed chunk across the
range. Draft #27 therefore remains a source-only scheduler hypothesis at exact
head `38c8dc5755dbb2d631a822f2266c9d513dc4ba70`; no PR27 binary or timing
exists.

Resume by compiling that exact head with Rust 1.100.1, running all 84 checks,
replaying n=800, six-table and n=1300 output invariance, and alternating #23
against #27 at 256/512/768/1024/1216/1536/2048/4096. Require matching
iterations, independent residuals and checksums, unchanged table captures,
non-increasing throttle counters and both paired wins above 3%. The original
seven blocks, genuine Em1 ensemble, reported oneMKL cell, physical thermal
gate, matched deflated openQCD/QUDA, native Arm/Hopper, distributed and full
operator/configuration gaps remain open. No merge or Em1 claim.


## 16 December 2026 · PR27 job-capped site passes

[Fresh Dirac evidence](em1/DIRAC_CHUNK_FRESH_20261216.md), blob
`d6f19f66d65fbab4971ee15fa9ca942bae923082`, now includes a worker-budget
holdout and three archived scheduler controls. The six-CPU fixed-128 result at
half volume 512 did not generalize: one CPU changed sign, two CPUs lost both
pairs and one of two four-CPU pairs was below 3%. Iterations, independent
residuals and checksums stayed exact for the #22/#23 comparison.

The older PR21 fixed-256 controls cannot answer the scheduler question. The
serial build reproduced one iteration count and checksum in all three cyclic
runs, but capped/all-worker builds changed iteration counts and solution
checksums between fresh processes because their mutex reductions combined in
nondeterministic order. Their raw timings are retained but rejected as
different workloads. Only the all-worker source retained a complete 83-test
suite; the other archives were incomplete.

Draft #27 advanced to exact head
`b73b85c54fbe62aeb657fc0fab0313039d1b77fb`. It keeps fixed-index reduction
chunks, arithmetic and order unchanged, and caps only independent site-pass
workers to available jobs. At half volume 512, requested worker budgets
1/2/4/6 now map to chunks 256/256/128/128 and actual site workers 1/2/4/4.
At six requested workers the expected chunks/jobs/workers for
256/512/768/1024/1216/1536/2048/4096 are
256/1/1, 128/4/4, 128/6/6, 192/6/6, 256/5/5, 256/6/6, 192/11/6 and
256/16/6.

The pushed solver blob is
`77765021ec91e50d7a2b9a64813507a412e0cd67`, SHA-256
`9e973355c5e709857535a645f04427631d1c207e6f9cc752709b5ad0466872cb`.
An independent mirror passed 97,799 chunk-optimality, exact-coverage and
worker-bound checks. This remains source-only: Rust 1.100.1 is unavailable, so
there is no candidate binary, Rust-test result, table replay or timing claim.

Resume by compiling exact head `b73b85c...`, running 84/84 checks, verifying
identical iterations/residuals/checksums and n=800/batch6/n=1300 table
captures, then alternating against #23 across worker budgets and all requested
half volumes. Preserve thermal, original-matrix, genuine-ensemble, oneMKL,
openQCD/QUDA, Arm/Hopper and distributed gates. No merge or Em1 claim.


### 2026-12-16 — n=800 cancellation-profile localization and fused trace draft

Reconstructed the archived fixed-seed `profile` surrogate at n=800 from its
own generator and replayed the retained `build/pr19/bench_openblas` artifact
in fresh processes at 1/2/4/6 logical-CPU budgets. All eight 441-entry captures
were byte-identical to the historical synthetic hash
`20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395`.
The correctly permuted 63-bit extended-precision reference passed all entries:
maximum relative error `2.523953059949317e-13`, zero above `1e-12`.

The preserved executable is not accepted build evidence: SHA-256
`19208e811b8b041c9a72b5a4ab7b98a12bc70b957e8429a6ed0c6cfc601acca8`
differs from #19's reported
`0641e293b77d411ec417b45680268a2e581802fb34d6633a81a11239f6db788a`.
The host also exposes no physical-core topology or thermal/throttle counters.
Times were volatile (1 CPU 4891.550/4610.156 ms, 2 CPU
5731.647/5310.052 ms, 4 CPU 3707.516/2931.163 ms, 6 CPU
4170.764/2853.010 ms) and are retained only as a parallel-efficiency
localization. The two-worker loss and order sensitivity reject any hardware
claim. Full manifest, raw rows, accuracy and the invalid unpermuted comparison
to avoid are in
`comparisons/em1/TABLE_PROFILE_FRESH_20261216.md`, blob
`e7908a42ce2b366883f7d6960d53f8fa66d5b4a4`.

Draft #29 is a focused stacked implementation on exact #19 head
`e416608f8ae7bfa5ddbfbaac39d604818f96b088`. The trace contraction now
uses the existing 16x6 AVX-512 kernel for adjacent 8-row panels so they share
the packed six-column right panel; odd panels and non-AVX-512 retain the 8x6
route. K order, three-plane arithmetic, exact repair, phase proof, thresholds
and memory bounds are unchanged. Exact candidate head
`8381c412e1b1447ac1219da1b59039451a71fe85`, source blob
`1997539a654fc1b14383202513e5a00d8da8bc16`, SHA-256
`267f2c3a9e2e99058b39c312e4d281f44609a6ad05bbb39d0d1c18b03c59c4ba`.
An independent mapping mirror passed 1,875 coverage checks.

#29 remains source-only: this host has no Rust compiler. Resume by building
exact head with Rust 1.100.1, running all #19 tests, requiring byte-identical
n=800/batch6/n=1216/n=1300 captures and strict reference replay, then
alternating against an exact source-attested #19 build. Original scientific
matrices, matched oneMKL, thermal, genuine ensemble, openQCD/deflation, QUDA,
native Arm/Hopper, distributed and full-configuration gates remain open. No
Em1 or speedup claim.

The archived compensated alternative was rejected after a fresh six-CPU run:
`27780.216 ms`, about an order of magnitude slower than the exact path here,
and a different output hash despite staying below the `1e-12` tolerance. It
does not preserve exact rounded-projection accumulation bytes. Do not retry
this route without a materially different algorithm.


### 2026-12-16 — PR #29 AVX-512 instruction-level gate

The host has GCC 14.2 and AVX-512F/FMA even though Rust 1.100.1 is absent.
Extracted the exact old two-call 8x6 and candidate fused 16x6 intrinsic
schedules into a standalone hot-panel control. The baseline intentionally
omits the Rust 8x6 kernel's runtime alpha-one epilogue arithmetic, making it
slightly easier to beat.

Three fresh processes pinned separately to logical CPUs 0/1/2 checked K
1/383/384/385 and beta 0/1. All 24 fresh-process cases matched all 96 output
doubles bit for bit. At K=384, 20,000 pair calls per cell and alternating
order produced 72/72 fused wins. Per-CPU/beta median paired reductions were
59.247%–62.771%; all individual pairs improved 40.787%–77.513%.

This validates PR #29's instruction-level hypothesis only. It does not measure
the integrated Rust route or establish a table/Em1 speedup; packing, other
panels, exact repair, scheduling and memory traffic remain outside the
control, and physical-core/thermal evidence is unavailable. Keep #29 as a
draft pending its existing full build and `bench_openblas` gate.

Evidence: `comparisons/em1/TRACE_PANEL_MICRO_20261216.md` blob
`72eceab11fc632a2adab33d81b567d662567cd2d`; standalone source blob
`56f7db60729e8196403e7ae376b80f7ccc695331`; raw CPU0/1/2 log blobs
`8aeedf35288a070c43eb2f9f8e3b5ffc31cdfa0e`,
`3ced4344ef41f2a4acba0145a6d0573ab9fee209` and
`12f970080a69fa8af5b0b6e6dd9619c8ba9c762b`.

Resume by building exact #29 head `8381c412...` with Rust 1.100.1, running all
#19 checks, requiring byte-identical n=800/batch6/n=1216/n=1300 captures and
strict reference replay, then alternating full processes against an exact
source-attested #19 build. No merge or Em1 claim.


### 2026-12-16 — PR #29 final-three-panel continuation

Continued past the adjacent-pair micro win to the remaining odd-panel cause.
At the n=800 report shape, 21 operators produce three 8-row panels; the pair
kernel still left one independent 8x6 tail. Draft #29 now uses a 24x6 AVX-512
kernel only when exactly three panels remain, sharing each packed B broadcast
across all three products. Wider banks consume pairs until the final three;
one-panel tails and non-AVX-512 systems retain the established route. The
regression matrix now includes `(21,21,2048)`, explicitly covering the new
route, both beta boundaries, two-part cancellation, dirty scratch and late
range rejection.

Exact PR head is `bfef6ce527567a36dd606536ee23f2476add43e4`; pushed
`src/complex.rs` blob is `7b231f04012286f483286033ca4c0e34a61a1be7`,
SHA-256 `addc1713a23f2af0a42794c21f510a34d50e9799cf771f90928d0a7e4fcac469`.
A dispatch mirror passed all panel counts 1 through 512 with every panel
selected exactly once.

The standalone 24x6 control was bitwise exact against the current 16x6-plus-
8x6 schedule for K 1/383/384/385, beta 0/1 and all 144 outputs across two
fresh-process rounds on logical CPUs 0/1/2: 48/48 exactness cells. At K=384,
20,000 calls per cell and alternating order produced 142/144 paired wins.
Every CPU/beta cell median favored 24x6 by 32.503%–39.682%. The two losses
occurred in different cells, both with 24x6 second, and are retained; they
prevent an all-pairs-win claim. Report blob
`e0d8c4ca7fb1482561873b923dde0de39147bb87`; source blob
`e2669c8efb013c9ea756106e8222346c5d81762a`; all six raw logs are linked
from the report.

This remains source-only and instruction-level. No Rust compiler, exact
candidate binary, integrated output replay, full table timing or Em1 claim
exists. Resume by building exact head with Rust 1.100.1, running the full #19
suite including the 21x21 holdout, requiring byte-identical
n=800/batch6/n=1216/n=1300 captures and strict reference replay, then
alternating fresh-process `bench_openblas` runs against an exact source-
attested #19 build. Reject any output-byte change or accepted-cell regression.
The original seven blocks and matched oneMKL/openQCD/QUDA/Arm/Hopper/
distributed/thermal gates remain open. No merge.

Follow-up 21x21 prepacked trace-bank holdout exercised all four W panels and
three real planes at K=384. Across two fresh-process rounds on logical CPUs
0/1/2 and beta 0/1, all 12 exactness cells matched all 1,728 stored doubles
bit for bit (20,736 comparisons). Alternating timing produced 143/144 wins;
every cell median favored 24x6 by 34.408%–44.911%. The retained -3.758% loss
occurred in the first CPU0/beta1 round; the repeat won 72/72. GCC 14.2 emitted
no stack reference inside the 24x6 hot K loop. This is still a prepacked
control, not a complete table benchmark.

Updated report blob is `d2c1329cb3d501ec337324feb02af83f5f4cf7c4`;
21x21 source blob is `3582febb25e1dbc9f7d60393c6796044f7121f59`; all
six raw logs are linked from the report. The exact Rust/full-output/
`bench_openblas` gate and all scientific/hardware gaps above remain unchanged.

A five-panel generalization holdout then placed the final triple after an
unchanged leading pair, matching the dispatcher used when `sp = 5`. All 12
exactness cells matched all 2,880 outputs bit for bit (34,560 comparisons).
Across two rounds it won 141/144 alternating pairs; all three retained losses
occurred in round one, while the independent repeat won 72/72. Every cell
median favored pair+triple by 19.242%–34.218%. This supports the general
final-three route beyond the 21-operator `sp = 3` case but remains prepacked
micro evidence only.

Updated report blob: `a103f45ab261e478d956f17fecc37f3bf9dfa84d`;
five-panel source blob: `8b8ef410a2756fa6d97fdf7aa37fbba2013c44f1`.
All six raw logs are linked from the report. Exact Rust/full-table acceptance
and all original-data/hardware/competitor gaps remain open.

### 2026-12-16 — PR #29 historical-route correction and retained final-three path

The durable ledger exposed an important conflict: an adjacent 16x6 trace route
had already lost three of four full n=1216 pairs and was rejected on 15
December. The initial #29 pair checkpoint repeated that route. Favorable
instruction-level controls do not overturn the earlier full-table rejection.
The pair dispatch has therefore been removed rather than carried forward.

Exact retained #29 head `ae836690be2ab4bdee3ec11f2db6b26718e6a99e`
uses 24x6 only when exactly three panels remain. Every other panel keeps #19's
8x6 route. Pushed `src/complex.rs` blob:
`42461137f523d60e18d8f52615df23df315dbbd9`; SHA-256:
`df5c928ef1a76e7c217dfa0f47083ef5af4732caa1bce6ff932c3b13653e0b11`.
A dispatch mirror passed all panel counts 1 through 512, selecting every panel
exactly once. The regression matrix includes `(21,21,2048)` for the retained
three-panel route.

Fresh controls were rerun against exact #19, not the rejected pair staging
route. Across two rounds on logical CPUs 0/1/2, the three-panel 21x21 bank and
five-panel offset holdout matched all 55,296 stored outputs bit for bit.
The report-shaped three-panel bank won 144/144 alternating pairs, with every
cell median 57.928%–63.816% lower. The five-panel bank won 143/144; the
retained loss was -6.297% in round one, the repeat won 72/72, and every cell
median was 31.769%–42.595% lower. Report blob:
`0ec5b29b4eb9d6ca87df8e2ec72ae7a62ec0b74d`; retained control source blob:
`9ca21e0d2d8e8302cc8bf088f5b4dc25aa4f231f`; all six raw logs are linked
from the report.

This correction keeps the earlier negative evidence authoritative. The new
route remains source-only and prepacked-micro-only until exact Rust 1.100.1
builds pass all #19 checks, output bytes and alternating `bench_openblas`
full-table gates. Original matrices, matched oneMKL, physical thermal, genuine
ensemble, openQCD/deflation, QUDA, GPU basis/projection, Arm/Hopper,
distributed and full-configuration gaps remain open. No merge or Em1 claim.


### 2026-12-16 — rejected 24x6 ABI and K-loop unroll

[Exact controls and raw timings](em1/TRACE_24X6_REJECTED_20261216.md)
extend PR #29's instruction-level gate without changing production. The trace
scratch layout was verified as contiguous 240-double tiles. A reduced ABI that
derived the later output pointers and a two-step K-loop unroll both matched the
separate-pointer baseline bit for bit for every K from 1 through 512 and beta
zero/one: 147,456 live outputs per alternative, plus untouched scratch gaps.

Neither performance result passed. The derived-pointer ABI was 3.400% slower
by median and won 4/10 alternating fresh-process pairs. The unroll changed sign
across logical CPUs: median deltas -7.110%, +5.150% and -3.985%, with only
4/8, 2/8 and 6/8 paired wins. Reject both and keep exact PR #29 head
`ae836690be2ab4bdee3ec11f2db6b26718e6a99e` unchanged. The diagnostic
source SHA-256 is
`baae329155ad1b9268cf9ebede82e0b09541df49283fddca4bab27d2d7393370`.

Resume with an exact Rust 1.100.1 build and integrated #19/output/table gate.
The original seven blocks, reported oneMKL cell, physical thermal evidence,
genuine ensemble, openQCD/deflation, QUDA, GPU traffic/projection, Arm/Hopper,
distributed and full-configuration gaps remain open. No merge or Em1 claim.


The same control now has an independent non-vectorized scalar-FMA oracle.
It matched all 147,456 random live outputs for K=1…512 and both beta paths,
plus 6,912 adversarial live outputs covering signed zero, subnormals, exact
powers, cancellation and the production 1e145 operand bound. The independent
total is 154,368 bitwise-equal live results. Updated report blob:
`394267ddb599a3d383849b08370bbb0212e55f00`. This strengthens correctness
evidence only; the Rust and full-table gates remain open.


The archived Knechtli input manifest was rechecked at blob
`d36446f5c5c5e38bfb9c3523a2e084f33e5fbb8b`. It authenticates only both
gauge fields and openQCD 2.4.3; it contains no digest for the seven independent
matrix blocks. Exact-name GitHub and web searches found no public payload.
[Recovery record](em1/RECOVERY.md), blob
`f62ec9f5fb3389f42cdcca7b8f07bc3fad334865`. Keep the original-host/backup
recovery gap open and do not substitute regenerated matrices.


The rejected-follow-up control is now reproducible from
`comparisons/em1/micro/trace_24x6_followups.c`, blob
`3746ee3c821f39aa249094b58088d49db5b9bcd7`. It includes the random and
adversarial scalar-FMA oracle plus all three timed modes. No production source
changed.


### 2026-12-16 — rejected projection grouping and prefetch follow-ups

[Standalone controls, exactness and raw decisions](em1/PROJECTION_GROUPING_REJECTED_20261216.md), blob
`2e3b0b552bcc3ab1260346a45ef333053ac4e6bb`, tested three general continuations without changing production.
Explicit 24x6 prefetch distances 2/4/8 changed sign with order and working-set
size and were rejected. Raising projection grouping from two panels to three
was bitwise exact for every K=1…512 and both beta paths but won every pair in
only one of six K=384 CPU/beta cells; three cell medians were flat or negative.

A four-panel 32x6 schedule emitted 24 FMAs per K step with no stack reference
inside the hot loop and matched the independent scalar-FMA oracle bit for bit.
At K=384 it won 30/36 pairs and all six medians were positive, but two cells
retained losses and several wins missed the 3% gate. The report-shaped n=800
projection uses two K=200 passes, not K=384. At K=200 the candidate regressed
on CPU2 (beta-zero median -8.160%, beta-one -0.153%) and was unstable at other
boundaries. That exact-depth result overrides the favorable nearby subset.
Reject GP=3, GP=4, 32x6 projection and explicit prefetch; keep PR #29 exactly
at `ae836690be2ab4bdee3ec11f2db6b26718e6a99e`.

Reproducible sources: projection grouping blob `ae491d1196914e255008b737a39efac6f633019e`, prefetch blob
`a4b197fcbc52ab7380a84b554af3ce5d3235f2a1`. Raw blobs: GP=3 K384 `a43345c41a4ac20cbcafacef643319e75603b924`, GP=4 K384
`da9791d2a797aca2d55dd78cdd64502103c6899a`, GP=4 K200 `11ffb65bbc9845bc8f8026b7571404acf829d8f0`.
No Rust build or integrated table result exists on this host. Resume with the
exact PR #29 Rust 1.100.1/#19/output/`bench_openblas` gate. Original blocks,
reported oneMKL cell, physical thermal evidence, genuine ensemble,
openQCD/deflation, QUDA, GPU traffic/projection, Arm/Hopper, distributed and
full-configuration gaps remain open. No merge or Em1 claim.


A spill-free named-register 32x6 follow-up removed the original GP=4
kernel's 1.4 KiB accumulator epilogue stack traffic but still failed at the
exact K=200 depth: 21/36 wins, only 16/36 above 3%, with cell medians +4.603%,
-9.070%, +2.485%, +2.173%, -2.599% and +1.644%. Raw blob `734ddf0475ccfad398cd81915dc0a924c993461b`.
This closes the compiler-spill objection and strengthens the GP=4 rejection;
production and the PR #29 head remain unchanged.


### 2026-12-16 — exact archived n=800 trace reduction depths

[Exact-depth method, table and decision](em1/TRACE_FINAL3_EXACT_DEPTH_20261216.md) corrects a transient local assumption before it entered the durable record: 240 is tile storage in the standalone control, not the production K depth. The archived n=800 trace has 156 full 4096-entry chunks plus a 1024-entry tail. Its real-driver K groups are 342/338 in each 2048-entry part and 342/342/340 in the final tail.

Against the exact PR #19 three-call 8x6 schedule, PR #29's retained 24x6 schedule matched a non-vectorized scalar-FMA oracle for all K=1…512 and both beta paths (737,280 live outputs across all five schedules). At dominant K=342, two fresh-process, reversed-start rounds on logical CPUs 0/1/2, beta zero/one and one-/12-bank working sets won 144/144 pairs; all cell medians improved 60.431% to 64.231%. The K=340 screen won 48/48. K=338 won 46/48 in the screen; the two noisy CPU2/beta-zero cells then won 16/16 in a targeted reversed-order repeat, with medians 64.271% and 62.804%. A separate K=240 holdout won 144/144 but is not labeled Em1-shaped.

This accepts the instruction-level exact-depth gate only and keeps production PR #29 at `ae836690be2ab4bdee3ec11f2db6b26718e6a99e`. Packing, folding, cancellation repair, scheduling, allocation and full-table memory traffic are excluded. Rust is absent here, so the exact PR #19/#29 `bench_openblas` build, byte-identical n=800/six-table/n=1300 replay, independent errors, memory and thermal gate remains open. The original seven blocks, reported oneMKL cell, genuine ensemble, openQCD/deflation, QUDA, GPU traffic/projection, native Arm/Hopper, distributed and full-configuration gaps remain open. No merge or Em1 claim.


The n=1300 tail adds an exact K=200 final-three trace depth (its final 400-entry part is split 200/200). Two reversed-start, fresh-process rounds across CPUs 0/1/2, beta zero/one and one-/12-bank working sets won 144/144 pairs. Cell medians improved 60.033% to 65.195%, the slowest individual paired improvement was 16.687%, and paired checksums matched. The updated exact-depth report now covers K=200/338/340/342, all trace-reduction depths in the current n=800, n=1216 and n=1300 controls. This remains instruction-level evidence only; the Rust, full-table, vendor and original-input gates above are unchanged.


### 2026-12-16 — adjacent-B 16x12 projection control

[Standalone source, exact production-shaped schedule and decision](em1/PROJECTION_16X12_FOLLOWUP_20261216.md) tests the orthogonal continuation of retained PR #12: keep two A panels live while processing two adjacent six-column B panels. The named-register hot loop has 24 accumulators and no stack reference. An independent scalar-FMA oracle matched both schedules bit for bit for every K=1…512 and beta path (196,608 live values per schedule).

The full control mirrors one n=800 IC job: KS=400 split 200/200, 134 B panels, three planes, two propagator halves, exact packed strides and beta boundaries. All 77,184 stored doubles matched the retained schedule bit for bit. Short processes had positive medians but retained losses and severe host outliers. The longer 1000-schedule gate won 6/6 on each logical CPU 0/1/2, with median improvements 27.864%, 17.191% and 17.774% and worst pairs +18.952%, +2.620% and +13.974%.

Keep this avenue promising but unaccepted. No Rust compiler is available, and packing, range scans, recombination, publication, scheduling and exact repair are excluded. Do not change production from this micro-control. Resume by implementing a focused draft on the current table line and require all tests, byte-identical n=800/batch/n=1216/n=1300 captures and alternating fresh-process `bench_openblas` gates. Reject any output change or accepted-cell regression. Original inputs, oneMKL/i9, thermal, openQCD/deflation, QUDA, GPU, genuine ensemble, Arm/Hopper, distributed and full-configuration gaps remain open.


### 2026-12-16 — adjacent-B n=1216/n=1300 shape replay

[The larger-shape replay](em1/PROJECTION_16X12_SHAPE_REPLAY_20261216.md) derives the exact projection widths from current `meson_fast`: n=1216 uses K=304+304 with 306-column/51-panel and 298-column/50-panel slabs; n=1300 uses K=325+325 with 330-column/55-panel and 310-column/52-panel slabs. The odd cells exercise the single 16x6 tail after adjacent 16x12 pairs. All four full-output comparisons were bitwise identical (119,808 stored doubles total).

A fresh-process replay used CPUs 0/1/2, six alternating pairs per cell and 1,000 full schedules/process. The candidate won 66/72 pairs. Shape medians were +26.167%, +19.818%, +27.574% and +25.119%; six losses are retained, worst -20.306%. This strengthens but does not accept the avenue. Production remains unchanged because Rust, packing, recombination/publication, scheduling, exact repair, full tests and `bench_openblas` are not covered. The original Em1 inputs and all vendor/hardware/application gaps remain open.


### 2026-12-16 — adjacent-B recombination/publication replay

[The n=800 publication replay](em1/PROJECTION_16X12_PUBLICATION_REPLAY_20261216.md) adds the exact three-plane reconstruction and writes 51,456 final complex-output doubles. Baseline 16x6 and candidate 16x12 outputs matched bit for bit. Six alternating 1,000-schedule fresh-process pairs on each of CPUs 0/1/2 won 18/18; medians were +26.849%, +23.706% and +20.296%, with a +2.657% worst pair. This accepts the standalone generated control only and supports draft PR #30. Rust compilation/tests and full `bench_openblas` runs including packing, scans, scheduling, exact repair, memory/errors/thermal and original Em1 inputs remain mandatory.


### 2026-12-16 — conservative packing-inclusive adjacent-B replay

[The no-amortization control](em1/PROJECTION_16X12_PACKING_REPLAY_20261216.md) adds A/B packing, production range/imbalance scans, projection, 3M reconstruction and publication, deliberately charging the complete shared B pack to every IC job. Outputs remained bitwise identical. The 200-pipeline screen had positive +1.427% to +4.608% CPU medians but retained severe outliers. The longer 500-pipeline replay had +0.905% to +4.796% medians, only 7/12 wins and a -4.406% worst pair. This rejects an end-to-end claim from kernel-only timing. It does not reject the kernel because production amortizes B packing and the packed projection-plus-publication gate won 18/18. Keep PR #30 unaccepted until the integrated Rust path passes full tests, byte-identical captures and exact production-cost `bench_openblas` gates.


### 2026-12-16 — production-shaped packing amortization for adjacent-B projection

[The amortized control](em1/PROJECTION_16X12_AMORTIZED_REPLAY_20261216.md) corrects the deliberately pessimistic prior model: n=800 packs B once and reuses it across 25 IC jobs per dense operator. One-operator (25 jobs) and six-operator (150 jobs) generated pipelines include A/B packing, range/imbalance scans, projection, 3M reconstruction and distinct output publication. All 1,286,400 and 7,718,400 published doubles matched bitwise.

The four-pair screen won 22/24 with +13.476% to +29.359% cell medians. The two losing cells were retained. CPU1/six-operator then won 6/6 at +16.069% median. CPU0/one-operator won 5/6 at +17.642% in a 50-pipeline repeat; the remaining loss cleared 8/8 at 100 pipelines with +16.082% median and +7.869% worst pair. Accept the standalone generated amortization control only. PR #30 remains unaccepted until Rust tests, byte-identical public captures and exact full-path `bench_openblas` gates cover scheduling, exact repair, allocations, memory/errors/thermal and the original inputs.


### 2026-12-16 — archived harness and exact scientific-input contract

[The provenance audit](em1/ARCHIVE_INPUT_PROVENANCE_20261216.md) verifies the archived driver at `a62b6a01031b18a9c609d12f0bdd1cf24fcd830a` and fixes the version chain: `2934ee7` is the merge base 45 commits behind production `4c86b70`; `e7d156f` is its one-commit documentation child; the harness archive is two further benchmark/documentation commits ahead with no production-library path changed.

The exact supplied Stage 3 contract is six 800x800 complex-FP64 forward blocks `F_b0.bin` through `F_b5.bin` (t19..t24 from t16), one independently solved reverse `R_single.bin` (t16 from t24), and fourteen operator files for t16 and t19..t24. `F_single` is the final forward block and the six batch reverses are exact gamma-five derivatives; the independent single reverse must not be reconstructed. Each supplied matrix is 10,240,000 bytes.

The archive's `inputs.sha256` authenticates only two gauge configurations and the openQCD 2.4.3 tarball. It contains no digest for the seven matrices or fourteen operators, and the archive excludes the approximately 3.6 GB data directory. Therefore the original data plus an independent 21-file SHA-256 manifest, ensemble/operator/solver provenance and matched reruns remain mandatory. Generated controls cannot establish an Em1 result.


### 2026-12-16 — adjacent-B width holdout and safer dispatch gate

[The width-gate report](em1/PROJECTION_16X12_WIDTH_GATE_20261216.md) closes an under-tested narrow-workload risk in draft PR #30. A production-K sweep first covered 2, 3, 4, 5, 6, 8, 12, 24, 50 and 67 six-column B panels on logical CPUs 0/1/2; every width matched the retained schedule bit for bit. Longer alternating fresh-process repeats showed that 2 and 12 panels retained losses despite positive cell medians. At 24 panels the candidate won all 18 pairs: CPU medians improved 15.045%, 22.820% and 26.829%, with +7.082% the worst individual pair.

PR #30 head `30ca9adba99ec7c896a7926ab8dc06fd60e5c6f2` now requires `spn >= 24` before using the adjacent-B AVX-512 route. Narrower slabs keep the established 16x6 path. Current production-shaped n=800, n=1216 and n=1300 controls use 67, 50/51 and 52/55 panels, so the gate preserves the measured large-slab path while avoiding an unproven narrow dispatch. This is a standalone C gate only; Rust, full-table `bench_openblas`, exact repair, original inputs, vendor and hardware acceptance remain open.
