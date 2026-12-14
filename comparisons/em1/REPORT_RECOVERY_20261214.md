# Knechtli report recovery and cancellation replay

**Status:** diagnostic evidence for the 14 December 2026 report. This does not establish a genuine Em1 result or a competitor win.

## Version and harness identity

- Every tracked CPU/library source, benchmark source, frozen instruction file and test in the recovered CPU tree matches GitHub commit `4c86b70c92ce08159545c24aeec1f1d946e952dd` by Git blob SHA.
- The recovered GPU sources `gpu/{dirac_gpu.cu,dirac_mg.cuh,meson_gpu.cu,meson_sched.h}`, public header and gate script match that commit.
- The five campaign documents match `e7d156fb1db2216328df3bae1c398fda2a09baa4`.
- `2934ee75e57a826ca81c13738778ff6cd2f94c19` is the earlier D07b cancellation commit; its `src/complex.rs` differs from the later report source.
- Commit `a62b6a01031b18a9c609d12f0bdd1cf24fcd830a` contains the exact `bench_knechtli_em1` harness, runner, input checksums, raw logs, openQCD inputs/logs and review records. Its README says the measured directory was a `git archive 4c86b70` with that harness added.
- The archive deliberately excludes 3.6 GB of perambulators/table inputs and two 382 MB gauge files. The two gauge files and all operator banks have since been recovered and checked, but the original Stage-3 forward/reverse matrices are still absent. The n=800 data used below therefore has recovered operators and substituted deterministic propagators.

## Why the reported n=800 CPU table took 4525 ms

The original verifier in `4c86b70` first computes the fast table, then performs an exact Kulisch dot for every component that the cancellation screen flags. The archived genuine-run logs report 4525.449 ms for Bismuth and 95.638 ms for oneMKL on one n=800 table, with all 441 entries inside the harness's floor-augmented tolerance.

A disposable instrumented build of the exact verifier established the mechanism on the recovered n=800 control:

| case | exact real checks | exact imaginary checks | verifier time | whole timed call |
|---|---:|---:|---:|---:|
| one n=800 table, warm | 0 | 441/441 | 9001.970 ms | warm-up |
| one n=800 table, timed | 0 | 441/441 | 9424.306 ms | 9695.253 ms |
| six n=800 tables | 0 | 2646/2646 per pass | 9293–11165 ms/table | 63775.657 ms |
| generated n=1300 control | 0 | 0 | 0.004 ms | 1563.693 ms |

This explains both the n=800 cliff and its absence at n=1300. It does not show how many cells the unavailable original Em1 inputs would trigger under a new build.

## Exact-output replay of PR #9

The exact stack was reconstructed from PR #2 `d95e006820c4d4cc5be609cae363d3814c0a342e` and PR #9 `2aa034cc9a73d766e7a141920dec8b03efe8418b`. The latter changes only bounded panel packing; it leaves arithmetic, reduction order and cancellation verification unchanged.

On the same nine-worker allocation:

| case | exact 4c86b70 verifier | PR #9 | output |
|---|---:|---:|---|
| one substituted n=800 table | 9695.253 ms | 390.514 ms | byte-identical, SHA-256 `20ca9e39…949395` |
| six substituted n=800 tables | 63775.657 ms | 2286.230 ms | byte-identical, SHA-256 `53033654…b3fa` |

These single diagnostic processes are 24.8× and 27.9× faster respectively. They are not an acceptance series and do not use the missing original propagators.

Independent `complex<long double>` dense references checked every output:

- Single: 441/441 finite; maximum relative error `2.524e-13`; zero entries above `1e-12`.
- Batch: 2646/2646 finite; per-table maximum relative errors `2.524e-13`, `2.573e-13`, `2.446e-13`, `7.949e-13`, `3.818e-13`, `1.763e-13`; zero entries above `1e-12`.
- Generated n=1300: maximum relative error `2.799e-14`; zero entries above `1e-12`.

The n=1300 policy intentionally stays on the parent schedule. Three fresh alternating process pairs produced parent medians 1194.078/1176.418/1184.718 ms and PR #9 medians 1178.683/1205.500/1178.989 ms. Their arithmetic means differ by 0.22% against PR #9, while the median of process medians differs by 0.48% for PR #9. Treat this as neutral. All six captures were byte-identical and peak memory stayed 1052.6–1052.9 MiB.

## Rejected work

- The PR #1 numerical line is separate from the report source. On n=1300 it increased peak memory from about 1052.6 to 1827.7 MiB and did not retain a repeatable speed win over three alternating processes.
- Its n=800 path was faster in one process (317.884 ms) but changed the accepted bytes by forcing exact-real imaginary components to zero. It still passed the relative tolerance, but its maximum absolute deviation from the independent reference was `2.944e-10` versus `2.120e-11` for the preserved exact output. Reject it for this task because exact cancellation behavior was required.
- Transplanting that projection kernel into PR #9 preserved every output byte and passed 61/61 release tests, but regressed the n=800 control from 390.514 to 407.786 ms. Do not ship it.
- Profiling PR #9 split a representative n=800 call into roughly 258–287 ms projection, 26–36 ms trace, 1–2 ms fold and 95–97 ms exact verification. Projection remains the largest local CPU cost.

## Exact local build information

- Host: Intel Xeon Platinum 8573C, x86-64, nine available workers.
- Rust: `rustc 1.100.1 (20ddd0171 2026-11-25)`, LLVM 23.1.5.
- PR #2 harness binary SHA-256: `5753aa9b7321a516ce659b369908c602f3b765955889ca6127c077f3aa567a6b`.
- PR #9 harness binary SHA-256: `f01330cfb46a67ead9f060ab428769099b0191a06f9d078c7a989495104e9d40`.
- Single-input manifest SHA-256: `b0f9f1304148649b08ae453ce4d3b28256539cf8e53111d8cb51e903212d796a`.
- Batch-input manifest SHA-256: `bc949597e3ad51e7b0301c067ea11a4a87efa5170837e16e59393229a91aaea0`.
- Thermal/throttle counters were unavailable. No oneMKL, OpenBLAS or BLIS runtime suitable for matched ranking was present. A system reference BLAS was used only to satisfy the test linker and was not ranked.

## Outstanding evidence and next experiment

1. Recover or regenerate the original `F_single/R_single` and six `F_b*/R_b*` files, verify them against the a62b6a0 manifest and rerun PR #9 plus the accepted binary.
2. On the original 24-core gate, alternate correct PR #9, oneMKL, OpenBLAS and BLIS modes in fresh processes. Retain all 441/2646 independent errors, direct repair counts, memory and thermal evidence.
3. Keep the 1300 control and a second x86 cache topology. Reject any policy that changes output bytes or regresses memory.
4. Separately interleave the compact W=4 CPU Dirac draft with plain and deflated openQCD 2.4.3 on identical fields/RHS. The current generated-field result is not an Em1 result.
5. Native GPU/QUDA, basis traffic, convergence, genuine ensemble, full configurations, Arm/Hopper and distributed evidence remain open.
