# Performance work and open comparisons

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

## Competitor inventory · revision 3, 14 December 2026

Record exact versions with every experiment. Historical binaries are identified in [the original manifest](evidence/separate.sha256) and [the SYRK manifest](syrk/inputs.sha256). [Vector builds](vector/inputs.sha256) include Eigen and two dynamic OpenBLAS targets. A source revision listed below is a research reference, not evidence that the implementation ran.

| Implementation | Version or pinned source | Status and next comparison |
|---|---|---|
| Intel oneMKL | 2026.2.2 GNU LP64 | Measured for products, solves, batches, synthetic table, f32/f64 SYRK and row products. Test another CPU family. |
| OpenBLAS | 0.3.34 Haswell CBLAS, 0.3.29 LAPACK, 0.3.29 Cooperlake and 0.3.34.481.6 SkylakeX | Both dynamic targets measured separately on row products. Test matched LAPACK builds. |
| BLIS | 1.1 and 2.1 pthread | Product, symmetric and row controls. Keep application-level batches separate. |
| faer | 0.24.4 | Sequential Rust controls. Add strided triangular views and explicit parallel budgets. |
| OxiBLAS | 0.2.4 | Sequential Rust controls. Test its strided matrix views in both precisions. |
| [BLASFEO](https://github.com/giaf/blasfeo/tree/1fe2654d7a1c645b8c0bca4c20c4cc32267c2212) | `1fe2654` | Also measured bundled 0.1.4.2 generic column-major BLAS. Add a native tuned build. Charge conversion costs for panel-major input and measure reuse separately. |
| [Eigen](https://libeigen.gitlab.io/news/eigen_5.0.1_released/) | 5.0.1 | Native one-thread vector views measured. Add dynamic matrix and triangular solve controls. |
| [LIBXSMM](https://github.com/libxsmm/libxsmm/tree/e8e5655aef993e4f160ed6917411b6969cdfaf07) | `e8e5655` | New candidate for small fixed-shape and batch-reduce products. Report initialization, first dispatch and steady state separately. |
| Platform libraries | Versions pending native hardware | Check Accelerate on Apple, Arm Performance Libraries on Arm, AOCL on AMD, cuBLAS and cuSOLVER on NVIDIA, rocBLAS and rocSOLVER on AMD GPUs. Include transfers and resident workloads separately. |

No competitor is counted as beaten because an adapter, library version, device or reference dataset was missing.
