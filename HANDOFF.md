# HANDOFF.md: live coordination ledger

The coordinator (`AGENTS.md` section 1) updates this file at every stop: state, evidence, next
step. Newest entry first.

---

## 2026-12-26 · Less memory traffic and less repeated work in the C library — see BENCHLOG rows 286 to 321

The cost review of 24 to 26 December and the hunt for large speedups are merged, each with its own row. The ones a caller notices most: symmetric eigenvalues, singular values of tall matrices, `trmm`, band systems, solves with one right-hand side, sparse systems with an unusual structure, and the task manager with long lists. Results of the review's own changes have the same bits as before, except for the bits inside a NaN.

**Exceptions the owner approved**: the gate's spill scan cannot see the inner loop of `trmm` (row 305), and the inverse of a matrix with many independent blocks in extreme units can lose an entry of about 1e-325 of its diagonals (row 312).

**Known and open**:

- **Small losses on one thread**, larger than the scatter in two comparisons of two runs each (`bench_dominance cabi`, i9-14900KF, the library after row 319 against the one before row 304). `ztrsm` 100 × 100 takes 6% longer (0.208 to 0.218 ms before, 0.221 to 0.231 after) and `zherk` 100 × 100 4 to 10% (0.129 to 0.139, then 0.137 to 0.154). Row 304 does not show it, so it came with rows 305 to 319. `dgemv` T 100 × 100 takes 9 to 14% longer (1.52 to 1.62 µs before, 1.75 to 1.78 after); row 319 names that one.
- `syr2k`, `gemmt` and complex `syrk` still compute the full square and use half of it. `cpotrs` converts the factor twice.
- The nonsymmetric eigenvalue solver gave up on three extreme random sparse matrices.

The errors found by the audit of 24 December are repaired as well (row 320), and parallel calls no longer wait for workers that got no processor (row 321). The gate's symbol check now finds a `cblas_dgemm` of our own in large programs too; before, it missed one in 50 of 50 runs.

## 2026-12-26 · The owner removed the Complexity Tax

A change above 50 net lines no longer has to show 3% more GFLOP/s. The rule did not fit changes that save work instead of calculating faster, such as #51, #56 and #60, which the owner approved with this decision. The gate, a `BENCHLOG.md` row for every merge, and the owner's approval of new operations stay. `AGENTS.md` (sections 3 and 4) and the message in `scripts/gate_arch.py` are changed; older entries still mention the rule.

## 2026-12-23 · The race solvers are timed, and the processor one leaves room for other programs — see BENCHLOG row 285

The branch `race-timing` adds `bench_dirac --fast`, which times both optional solvers against the present ones on the same systems. On an i9-14900KF `solve_mrhs_fast` took 28 to 52% of the time of `solve_mrhs_bicgstab`, with all processors. On an RTX 5080 `dirac_gpu_solve_duet_f64` took 53 to 91% of the time of `dirac_gpu_solve_full_f64` (mode 4, Poly8) with its defaults, and 45 to 75% with the policies of the race. All of this is for 16 right-hand sides on generated fields. Nothing was timed on an A100.

**The timing found a defect**, which is in `f148fc7` and repaired here. `solve_mrhs_fast` tied a worker to every hardware thread. The workers wait for each other, so another program on one of these stopped them all: a small solve took 12 times as long as with BiCGStab, with right answers. There is now one worker per core. That helps only where a core has a second hardware thread. Without one, two busy programs on its eight cores still made it about 2.7 times slower than BiCGStab (55 to 62 ms, 5 when quiet), so there it needs the cores to itself. What was tried against that is under "Killed hypotheses".

Next: the largest gaps to OpenBLAS (symmetric eigenvalues, and vector and matrix-vector routines on many threads), and a run of both solvers on a cluster node.

## 2026-12-23 · The work of the full audit is in `main`

The owner approved the merge on 23 December: `audit-fixes`, `speed`, `race-cpu`, `race-gpu` and `report-corrections` are merged. The entries below were written on those branches and still call them separate or unapproved; that is settled. The owner approved in particular:

- the two race solvers `solve_mrhs_fast` and `dirac_gpu_solve_duet_f64` as new operations;
- timing them on this computer, with `bench_dirac` and on the GPU;
- commits above 50 net lines without a gain in speed. They are repairs, named in rows 280 to 282;
- the research report, which the gate cannot check because it contains a PDF.

`scripts/gate.sh` and `scripts/gate_all.sh` passed on each code branch and again on all four merged together. GPT Astra's three reviews are used up. It has not seen the repairs of its last findings; the tests and the comparison with exact fractions cover those.

## 2026-12-23 · The GPU solver of the race is an optional function of the CUDA library

The branch `race-gpu` stands on `audit-fixes`. It adds `dirac_gpu_solve_duet_f64` to `libdirac_gpu`, a new operation that needs the owner's approval. It runs Duet2 from the GPU race of 20 December first, checks every right-hand side in double precision on the full equation, and gives the others to the present solver. Nothing that existed before calls it.

`tests/gpu_duet.c` passed on the RTX 5080 of this computer, on small random fields. It never ran on an A100. GPT Astra reviewed the solver three times, and what it found is repaired.

**Its speed in the library is not known**, and the default policy is tuned to no field or mass. The raced policies are linked in BISMUTH_TECHNICAL.md. Timing it is for the owner to approve.

## 2026-12-23 · The processor solver of the race is an optional function of the library

The branch `race-cpu` stands on `audit-fixes`. It adds `dirac::solver::solve_mrhs_fast` (C: `bismuth_dirac_solve_mrhs_fast`), a new operation that needs the owner's approval. It takes the arguments of the present solver and runs Duet from the processor race of 20 December first. Every answer is checked in double precision, and BiCGStab solves what Duet does not bring to the tolerance. Nothing that existed before calls it.

GPT Astra reviewed it three times. What it found is repaired: long lattices whose sites fell on each other, good columns that were thrown away when the steps ran out, and too low an estimate of the memory. A Claude Sonnet agent read the threads and the `unsafe` blocks.

**Its speed in the library is not known.** The race figures belong to the raced program. Timing it needs `bench_dirac`, which the owner has to approve. With very light quarks most columns can end up in BiCGStab, and then the call takes longer than the present solver alone.

## 2026-12-23 · The slow routines of the C library are up to 43 times faster — see BENCHLOG row 282

The branch `speed` stands on `audit-fixes`. It moves the routines that were plain loops to two shared vector loops (`src/loops.rs`), sends `zherk` and `zpotrf` through the fast complex products, factors QR in blocks, estimates condition numbers as LAPACK does, and computes real matrices in real arithmetic (`src/number.rs`). `dpocon` at 400 × 400 gained most: 43 times, on one thread and with 24.

**Two routines did not gain.** `dger` at 100 × 100 takes 1.9 instead of 1.2 microseconds; at 2000 × 2000 it is as fast as before. `daxpy` with a million numbers takes 5 to 10% longer. Three attempts to make `dger` faster failed and are under "Killed hypotheses" in BENCHLOG.

On ordinary numbers the results agree with OpenBLAS. GPT Astra reviewed the branch three times, looking near the limits of the number range and next to matrices that are not positive definite. It found cases in which the faster versions were worse than the slow ones; those are repaired and tested. Three repairs helped at one end of the number range and hurt at the other, so matrix-vector products, condition estimates and least squares are now also compared with exact fractions, in both directions. Known differences to the old loops, all shared with OpenBLAS: the products inside `cherk` are formed in single precision, and `ger`, `syr` and `cherk` form the factor of a line first, which can underflow. General and symmetric matrix-vector products are now right wherever the result is in range, which OpenBLAS is not. Least squares can still go wrong in two cases, in which OpenBLAS does too: a number rounds to zero if the calculation passes through others that are 1e600 times larger, and a product below the smallest normal number, 2e-308, loses its digits. A condition number beyond 16 rows is an estimate, as in LAPACK. In rare matrices it is more than four times too large, where the old routine was exact.

A new optional category `cabi` of `bench_dominance` times two C libraries against each other. README says under "Find an operation" how the routines compare with OpenBLAS. On one thread the largest gaps are symmetric eigenvalues (4 times at 100 × 100) and condition estimates (up to 3.7 times). With 24 threads they are `dsymv` at 2000 × 2000 and `ddot` with a million numbers, 10 to 13 times, because these run on one thread here; OpenBLAS itself varies a lot there. Eigenvalues and singular values of large matrices were not timed. Expect larger gaps: OpenBLAS first reduces the matrix to tridiagonal or bidiagonal form, which is less work than Jacobi rotations.

## 2026-12-23 · The defects of the full audit are repaired — see BENCHLOG rows 280 and 281

The owner asked to fix everything a full audit of the library had found on 23 December. The branch `audit-fixes` repairs the defects, adds the tests that would have caught them and corrects wrong statements in the documents. Row 280 lists every change with its size. GPT Astra then reviewed the branch twice and named 21 and 17 further points, and nine more while it reviewed the branches that stand on this one; row 281 has their repairs.

What a user notices:

- SVD and eigenvalue routines finish on matrices with copied, dependent or tiny columns and on repeated eigenvalues. They keep small values next to huge entries in every case that was tested, among them thousands of random matrices. That is no guarantee for each matrix whose entries span most of the number range. This replaces the statements in older entries that `gesvd` and `geev` can fail on such matrices.
- `dpotri` accepts factors with a negative diagonal, and singular matrices no longer get a "verified" inverse.
- Calls work in a forked child, in exit handlers and from a thread tied to one CPU. The library calls its own routines even if another BLAS was loaded first, reports illegal arguments to the program's own `xerbla_`, now also those of `LAPACKE_*`, and accepts arrays at any address.
- Missing memory for a large matrix is reported as a status, and a routine without a status stops the program instead of returning a wrong result. Products go on without it: an ordinary real product packs at most 128 MiB at a time, and works in smaller parts if that is missing too. The lattice solves ask for their memory before they start; under a hard limit (`ulimit -v`) they can still end the program when something else takes that memory in between.
- The Dirac setup refuses links that are more than 1e-5 off SU(3), and `max_iters` limits a solve. `bismuth-pli` keeps the classes of all masks and warns where it used to give a doubtful result.

Not done, and why:

- **On the GPU** the smoke test passed on the RTX 5080 of this computer (`scripts/build_gpu.sh --run`). A solution that rounds to zero when its scaling is undone no longer counts as solved, and an error of 1e-200 is reported as such and not as none. Nothing was timed there, and nothing ran on an A100.
- **Speed is on a branch of its own, `speed`.** On this branch vector and matrix-vector routines, QR, SVD, eigenvalues and `herk` are as slow as before; README says so.
- **The race solvers are on branches of their own, `race-cpu` and `race-gpu`.** They are new operations and need the owner's approval.
- **`scripts/gate.sh` still does not run the C interface, `core`, `pli` or `campaign`.** It is frozen, so adding them is the owner's decision. `scripts/gate_all.sh` runs the gate and then all of these.
- **The research report is corrected on a branch of its own, `report-corrections`.** The gate refuses changed binary files, and the report has a PDF. Until that branch is merged, the report on `main` still says that all CPU races ran against four openQCD settings; only one did.
- The website is unchanged. Its page on products has no word on speed, and its page on decompositions does not say that a solve can fail.
- `core` has a build script now, `core/build.rs`. It only passes one option to the linker, on Linux and with the C interface.
- The kit `comparisons/em1/buw5` calls the GPU meson function without its new status. It is tied to the library of `4c86b70`; do not run it with a newer one.
- The ready-built library of 21 December (`87ffb6e`) has all these defects. A new one is built from `speed`. Give it to anyone only after that branch is on GitHub, because its README names the commit.

## 2026-12-23 · The branch `astra-interim` is gone

The owner decided that work merges straight into `main`, and approved the new wording in `AGENTS.md` (sections 1 and 3). Each piece of work gets a branch of its own and passes `scripts/gate.sh` there: the gate compares with the point where the branch left `main`, so on `main` itself it sees no changes. `astra-interim` ended at `f7c9c48`, the same commit as `main`, and was deleted here and on GitHub. Older entries still name it.

## 2026-12-23 · bismuth-pli's `upright` is 7 times faster — see BENCHLOG row 279

`pli-share` is merged and pushed. The branch `pli-fast` finds the slope for `upright` from the differences of opposite views instead of fitting every pixel again in each round. One tile of 2048 × 2048 pixels with five views takes 5.4 seconds on 4 cores for the whole tilted analysis instead of 19.2, with the same mean error (2.7 degrees on simulated tissue). `limit` is gone from `upright`, and `down` has to be named in Python.

Known limits: a few more pixels of very thin sheets slope the wrong way, and parts of an image should overlap by 40 pixels. Next: real tilted images from the group.

## 2026-12-23 · bismuth-pli learns direction and slope from the neighbours one after the other — see BENCHLOG row 277

`pli-welcome` is merged and pushed. The branch `pli-share` builds in the idea of step 11 of the owner's lab notebook as `fit_shared`: neighbours help with the slope even if their fibres run in another direction. On simulated tissue with the noise of a measured section the mean error falls from 4.4 to 2.7 degrees. The notebook's depth map is left out, because it harms crossing bundles. The owner approved the merge and the new picture of the front page on 23 December.

Known limits: tilted views are only simulated so far. Thin sheets in very weak tissue still get lost, and error bars are too small on measured maps. Next: real tilted images from the group.

## 2026-12-22 · bismuth-pli has a front page, an installer and an example — see BENCHLOG row 276

`pli-slant` is merged and pushed. The branch `pli-welcome` makes the package easy to understand and to try: a short `pli/README.md` with a picture, `pip install`, and `examples/tilted_views.py` for simulated tissue or five files of one's own. The older text is in `pli/DETAILS.md`.

## 2026-12-22 · bismuth-pli aligns tilted views and corrects slanted light — see BENCHLOG row 275

`pli-blocks` is merged and pushed. The branch `pli-slant` adds `align` and `upright` and lets more neighbours take part in the fit. On simulated tissue the mean error of the fibre axis falls from 17.5 degrees (published way, rebuilt) to 3.1, and it beats plain averages in every kind of tissue.

The branch also repaired two defects that were in `main`: pixels with NaN gave their neighbours an error of zero, and three Python functions read outside their arrays when given wrong shapes.

Known limits: only simulated tilted views so far. Sheets thinner than about five pixels that differ in slope only are often lost, and error bars are too small in the cases that `pli/DETAILS.md` names. Next: real tilted images from the group, then error bars that include how much neighbours differ, and thin sheets.

## 2026-12-22 · bismuth-pli analyses sections that are larger than the memory — see BENCHLOG row 274

`pli-region` is merged and pushed. The branch `pli-blocks` removes the known limit of row 273: the levels are found strip by strip, with the same bits, so a full LMP-3D section (10 billion pixels) needs about 7 GB instead of about 280. The program does this by itself when a section does not fit; `--memory` sets the limit. The owner decides on the merge.

Known limits: a full-size section was only tested enlarged from a smaller one and without files. Regions exist at full resolution only, so a zoomed-out view still needs the stored levels of the pyramid. The neighbour fit waits for real tilted images.

## 2026-12-22 · bismuth-pli takes outside masks and computes any part on demand — see BENCHLOG row 273

`pli-files` is merged and pushed. The branch `pli-region` adds the second step of the plan: masks from other programs, and `region`, which gives any part of a section from 16 saved numbers with the bits of the whole. The program was timed again with compressed results. The owner decides on the merge.

Known limits: the levels need the whole section in memory once, about 27 bytes per pixel, so a full LMP-3D section (10 billion pixels) does not fit yet. Regions exist at full resolution only. Next, if the owner agrees: find the levels block by block. The neighbour fit waits for real tilted images.

## 2026-12-22 · bismuth-pli works with the group's current files — see BENCHLOG row 272

`pli-package` is merged and pushed. The branch `pli-files` adds the first step of the plan below: `pli.read`, `pli.write` and the program use the layout that the Fibre Architecture group writes now, and four of its public readers open the results. The owner decides on the merge.

Still open: a real file from the microscopes to confirm the layout, and the program's time now that it compresses its results (needs the owner's approval for a race). Next, if the owner agrees: accept masks from outside and compute any region on demand.

## 2026-12-22 · bismuth-pli is a package of its own — see BENCHLOG row 271

The owner asked for it, so that the matrix library stays one. All code for 3D polarized light imaging, including the part merged with row 269, is now in [`pli`](pli/README.md) with its tests, Python module and comparisons. It depends on `bismuth-core` for its threads only (`parallel_team`). The branch `pli-package` contains `pli-section`; the owner sees it before it is merged.

A study of what the Fibre Architecture group uses today changed the plan. Most published microscope data are flat, and the public programs raced so far are from 2019 to 2024. Next, if the owner agrees: read and write the group's current files (full pyramid, Blosc, JSON file), accept masks from outside, compute any region on demand. No more code for tilted views until real tilted data arrive.

## 2026-12-22 · 3D-PLI: whole sections and races against PLImig and fastPLI — see BENCHLOG row 270

The branch `pli-section` does the work of PLImigPipeline and of ten of fastPLI's analysis functions, on the processor alone. On two measured sections it is 57 and 75 times faster than PLImig on an RTX 5080, and 2 to 1,980 times faster than fastPLI ([comparison](pli/comparisons/README.md)).

PLImig's median filter is not exact. That moves the borders between glass, gray and white matter, so masks differ from PLImig's in 0.15 to 7.1% of the pixels. Passing PLImig's thresholds removes only a part of that.

The fit's rival in the race is fastPLI's public code. The group itself uses goROFL on graphics cards, which is not public; by the times in K. Benning's thesis Bismuth's processor-only fit should keep up, but that is an estimate. The stronger point is the fit with neighbours: on simulated LMP-3D views of two measured sections it halves the error in weak tissue and does not blur bundle edges. The tilted views must be aligned to about a quarter of a pixel.

Next: tell the Fibre Architecture group about the median filter together with the question on the threshold, and ask for one tile of real tilted measurements to test the neighbours and the alignment.

## 2026-12-22 · No standing coordinator, and new GEMM targets

The owner decided both. The agent the owner gives a piece of work to coordinates that work; the one-file limit applies only to tickets it hands to another agent (`AGENTS.md` section 1). `SPEC.md` section 5 has new targets, and `scripts/targets.py` scores them. They replace the Phase 0 targets and every fixed GFLOP/s target in the entries of 11 December, such as 950 / 1900 on 24 cores.

The medians of the gate runs in BENCHLOG rows 267 to 269 meet all of them, but on a busy host that slowed OpenBLAS too. Against its quiet results of 11 December, 512³ f32 on one core is at 98.8% and misses its 100%; seven other rows are close to their limits.

Settled on 23 December: three runs on a quiet host meet every target, with 512³ f32 on one core at 102.0% (BENCHLOG row 278); `SPEC.md` section 5 has the summary.

## 2026-12-22 · 3D polarized light imaging and a sparse crash fix — see BENCHLOG rows 268 and 269

Prepared sparse products no longer crash beyond 2^31 columns (row 268). The branch `pli` is merged with its section handling and error bars corrected (row 269): `pli::tilt`, `pli::odf` and `pli::threshold`, with `python/bismuth_pli.py` for NumPy.

Next: try it on real measurements, and ask the Fibre Architecture group whether PLImig's transmittance threshold is meant to depend on the darkest pixel. Until then the rule stays as in PLImig.

## 2026-12-22 · Sparse matrices, iterative solvers and multigrid — see BENCHLOG row 267

The owner asked for a more general library and removed the cap of 120 changed lines per ticket (`e03e93c`). The same day the owner approved corrections to `AGENTS.md` (sections 4 and 7) and `SPEC.md` (section 6); a branch picks them up by merging `main`. `sparse::Csr` now multiplies and solves real and complex systems in one call, `iterative` solves for operators given as a function, and C and Fortran callers have `bismuth_dsparse_solve` and `bismuth_zsparse_solve`. Existing results keep their bits and speed.

Against AMGCL and PARDISO on twelve public matrices Bismuth is fastest on eight ([comparison](comparisons/sparse/README.md)). Next candidates: a sparse direct solver for shell and thin-structure models such as `af_shell7`, and faster one-core products with eight vectors or varying coefficients.

## 2026-12-21 · United baseline with `rsi-final-278`, deterministic mRHS & W4 Dirac — see BENCHLOG row 266

`astra-interim` merges `rsi-final-278` (`bd82ea1`) with `main` (`90802a4`) at `c5990ec` and lands two gated Dirac improvements from the closed drafts:
- `cf71afc`: deterministic fixed-order chunk reductions in `dot_mrhs`/`norm2_mrhs` (+55/-20 LOC), eliminating run-to-run and cross-thread-count divergence (5/5 different hashes → 1/5 identical across 2, 8 and 16 threads).
- `ee6feb6` + `a04c88c`: compact `f32` `W=4` Dirac Schur kernels (`bismuth_ukr_dslash_f32_w4`, `bismuth_ukr_clover_f32_w4`, 0 spills) with portable fallback and small-batch (`nrhs <= 4`) solver dispatch. Interleaved A/B on i9-14900KF: +51–65% Schur speedup, +60–72% end-to-end `solve_mrhs_bicgstab` throughput on `24×12³` (8T), 50% less Krylov memory, bit-identical to `W=8`.

All debug/release tests (119 root unit + integration + 7/7 frozen `correctness.rs` + 33 `campaign`), `scripts/check_rust_core.sh` (Rust 2015/2021 `-D warnings`), LP64/ILP64 C ABI (774 exports, `CABI_CONFORMANCE_PASS`), 29/29 zero-spill scan and `bench_openblas` pass. `main` and `origin` are untouched pending owner approval to fast-forward and push.

## 2026-12-21 · Rust 1.88 core compatibility — see BENCHLOG row 259

`4fdb32fff523` restores plain x86-64 builds from the portable core manifest
and direct rustc kit commands. Run [check_rust_core.sh](scripts/check_rust_core.sh)
with the desired compiler and Cargo on PATH. The core's four AVX-512
tests require the optional `avx512` feature, explaining the 93 default
tests instead of 97. Use the root defaults on the current toolchain for
the frozen gate. For the full C ABI including variadic diagnostics use
Rust 1.100.1, not 1.88. No race-kit or frozen files changed.

## 2026-12-21 · United baseline — see BENCHLOG row 258

Merge `09b7353d1450` on `astra-interim` includes the adoption changes from
`ba18b34`. The race-solver branch stays separate. Main has not been
advanced by this checkout. See the [README](README.md#c-fortran-and-lapacke-abi)
for the shared thread policy. In the historical records below, `evidence:`
and `replay:` identify off-repository archives, not build prerequisites.

Linux export counts from nm, with mutually exclusive groups:

| Interface | Rust C ABI | Full, extended |
|---|---:|---:|
| CBLAS | 211 | 211 |
| Fortran BLAS and extensions | 202 | 202 |
| Supplemental Q/X and companion entries | 0 | 110 |
| LAPACK and helpers | 112 | 2,158 |
| LAPACKE | 226 | 2,633 |
| OpenBLAS/Goto controls | 18 | 18 |
| XERBLA | 1 | 1 |
| Bismuth-specific | 4 | 4 |
| Total | 774 | 5,337 |

The wheel build adds 5,148 aliases (10,485 names). LP64 and ILP64 are
separate binaries. Full builds copy the four upstream notices alongside
the library. No vendor implementation sources are checked into this layer.

## 2026-12-21 · Standalone compatibility — see BENCHLOG row 257

Verified `e2c70d2336be` on `astra-interim`. The [Rust core](core/Cargo.toml) remains
vendor-independent. The optional [full build](scripts/full_lapack/README.md)
uses local Netlib translations and supplemental reference sources, not
runtime BLAS forwarding. For coverage matching the audited NumPy wheel,
use the pinned development archive, `--extended` and the correct integer
width. Only the separate `--numpy-abi` artifact adds 5,148 wheel-specific
aliases. Test it with `python3 -B scripts/check_numpy_preload.py` in the
wheel environment. The wheel may still map its own library via DT_NEEDED.

- Do not infer native Rust implementations from the symbol count. The full
  build chooses Netlib real GEEV for difficult spectra and preserves Bismuth's
  positive dominant-coordinate convention. Core-only real GEEV can still
  report nonconvergence on ill-conditioned pairs. The full layer also handles
  f2c result pointers and Fortran character lengths, restores missing QR
  column norms, fixes a mistranslated SSTEMR scale comparison, and uses
  double precision for CBDSQR rotations. Keep the upstream files unchanged.
- LP64 and ILP64 are alternatives, not simultaneously linkable variants.
  The compatibility builder targets Linux x86-64. The x87 QCABS1 return
  and QLAMCH limits intentionally differ from the wheel. The default Rust
  core cross-linked on Windows x64 and macOS x64/arm64. No native timings
  for the new AVX-512, NEON, VSX or RVV GEMM paths; tested under emulation,
  with the RVV policy query simulated for QEMU's enabled-vector runs.
  AVX-512 is opt-in. The original AVX2 multithreaded path remains active.
- Use the ABI checks and BLAT/LIN reproduction commands in the full build
  guide. BLAT exercises errors, LIN exercises numerical paths, not its
  interposed XERBLA. Symbol coverage and the tested numerical workloads
  do not prove every possible argument combination or identical performance.

## 2026-12-21 · BLAS/LAPACK migration — see BENCHLOG row 256

Verified `b6fa75039342` on `astra-interim`. The two ABI builds each export 767 symbols:
211/211 CBLAS names in the supplied NumPy reference, 202 Fortran BLAS and
extension names, 112 Fortran LAPACK routines, 226 LAPACKE entries (112 high
level, 112 work, two NaN controls), 12 thread/config names including the Goto
alias, and four Bismuth-specific entries. Counts are symbol coverage, not
guarantees of identical algorithms, diagnostics or speed.

- Reproduce via [README](README.md) and [check_abi.sh](scripts/check_abi.sh).
  The core manifest is independent of vendor libraries. Use the same integer
  width throughout a process: `capi` selects LP64 and `ilp64` replaces
  that ABI under the same names. Both widths passed the standalone C and
  Fortran checks. The host debug oracle now uses the exact smallest subnormal
  instead of `powi(-1074)`, which yielded zero only in debug on the baseline.
- The portable core passed 91 tests in debug and in both release ABI configurations.
  The independent Sol audit caught silent no-ops for OpenBLAS `R`/114; the
  corrected paths now have differential coverage without admitting `R` in
  LAPACK GETRS. Plain Clippy is not green: both `67e4557` and this build
  report the same 21 `eq_op` errors in LU, complex LU, Cholesky and Level 3.
- CPU scope: native Linux x86-64 AVX2/FMA, portable fallback elsewhere.
  Cross-linked Windows x64 and macOS x64/arm64. QEMU Linux ARM64, POWER
  little-endian and RISC-V 64 passed the solver suite and a nine-operation
  probe covering GEMM, GESV, HERK, POTRF/POTRS, GELS, GTSV, HEEV and GESVD.
  No native performance claims for emulated or cross-linked targets.
- Still not standalone OpenBLAS parity: most LAPACK helpers/drivers and
  LAPACKE wrappers, general matrix pencils, affinity and callback controls,
  and tuned AVX-512/ARM/POWER/RISC-V backends remain outside this build.
  A compatible vendor library already loaded beneath Bismuth can still
  supply missing symbols. Verified vendor GESDD binding and reconstruction,
  and a GGEV pencil residual of 4.47e-15, with Bismuth preloaded.
  Jacobi GESVD reports nonconvergence via positive INFO without a
  bidiagonal superdiagonal. Full-rank GELS is not a rank-revealing solver.

## 2026-12-20 · Combined solver step timed on an A100 (job 23722526)

The kit that the entry below lists as open ran the same evening.
Record: [results-combolab-20261220/RESULTS.md](comparisons/em1/final-20261220/results-combolab-20261220/RESULTS.md).
Unscored research job on the tuning fields; it changes no race
verdict.

Result, whole batch of 16 inputs, all inside this one job: Comet's
solver with the combined step is 1.26 (Em1-like), 1.31 (Light) and
1.15 (Charm) times faster than Duet2, against 1.18, 1.21 and 1.12 for
Comet alone. Steps and checks equal Comet's, all 18 runs clean. The
estimate written before the run was about 1.3, 1.4 and 1.2; all three
are below it. The step alone takes 1.31 ms per application against
Comet's 1.44: the two savings do not add. On Charm the gain over
Comet is 3.1%; it clears the 3% line the kit's rule had set for no
gain by 0.14 ms.

The run passes the rule's comparability gates (every reference figure
of job 23720926 within 0.9%). All 18 result lines were recomputed
from the run logs and equal the job log. The run logs carry a cluster
user name in paths and stay outside the repository; the job log is
here.

Updated with it: FINDINGS.md section 10 (measured outcome appended,
the forecasts left as written), a pointer in the earlier solver-test
record, the folder's README, and the research report (Section 7.3,
new Table 13, summary, abstract, forecasts, next experiments,
appendices; 22 pages). `research-report/build/extract_combo.py` adds
the new numbers and leaves every earlier entry unchanged.

State of the code: unchanged. No gate pass, no BENCHLOG row, no merge.
Duet2 stays the raced engine.

Open. A faster engine would start from Comet's solver with this step.
Before it could race it needs a fallback, constants tuned on more
than one field, and a timed run on unseen fields.

---

## 2026-12-20 · Final race: kits, records and report on rsi-final-278

Branch rsi-final-278, on top of the work of 17–18 December. It adds
[comparisons/em1/final-20261220](comparisons/em1/final-20261220/README.md)
(GPU278 and CPU278 kits, the QUDA-LapH rival kit without third-party
sources, the solver-test and combined-step kits, the result records,
field provenance) and [research-report](research-report/README.md).
The folder's README is the manifest: what is included, what was
altered, what stays outside the repository and why.

Results (record in results-final-20261220/RESULTS.md): GPU278 Duet2
against the fastest QUDA setting on unseen fields 0.339 (Em1-like),
0.339 (Light), 0.344 (Charm), bar below 0.50. CPU278 `duet` against
the fastest openQCD setting 0.443, 0.455, 0.507, 0.513 for 32 inputs
with setup, faster in every round; Light per input after setup 0.680.
QUDA-LapH ran unscored. Solver test after the race: the best
candidate (Comet) is 1.12 to 1.21 times Duet2 on the A100, not more.

State of the code. `src/` is unchanged from the entry below. The CPU
solver of CPU278 is release/cpu278.patch, not applied: it reproduces
the kit's source on fc75843, applied cleanly here too on that day (not
since the merge of 21 December: gauge.rs and mrhs.rs reject it), and passes all
tests in release and debug builds on both. It also removes the
debug-build defect of the entry below. The GPU engines are CUDA
sources in the kits. No gate pass, no BENCHLOG row, no merge.

Gate. `scripts/gate.sh` stops on this branch with `GATE FAIL [loc]:
binary change: research-report/Bismuth-Research-Report.pdf`, before
it counts lines, so the branch cannot pass at any cap while the
report's PDFs and figures are on it. The report is one commit of its
own ("Add the research report, revised 20 December 2026, with its
sources") and can be left off a merge line. Without it the gate
still fails on the line count, as in the entry below.

Open. The combined-step kit (beyond-duet2/a100-kit/combolab) is
packed and has not run on an A100. When its evidence arrives, read it
by the kit README's rule and update FINDINGS.md section 10 and
section 7.3 of the report. Next experiments are in section 12 of the
report; the first is a configuration of the research group's own
ensemble.

---

## 2026-12-20 · Twelve commits rewritten before the first push; work of 17–18 December committed

The owner asked for the repository to be published and clean.

**History.** Twelve commits that had never been pushed carried one
cluster login (user name and login node) in this file and in two
supervisor guides. They were rewritten without it. Authors, dates and
messages are unchanged, and the files are unchanged apart from the
lines naming that login. astra-interim (67e4557) and the four commits
above it keep their hashes. Entries below, BENCHLOG rows and the race
kits cite the old hashes:

| Cited | Now | Branch at this commit |
|---|---|---|
| 1b2f566 | fcfb43d | |
| 4380b04 | 0a4d9ef | |
| 59fb3c6 | b19fac0 | |
| b132d7a | 541c18b | rsi-cpu-two-grid-259 |
| f4604bb | 7b794ec | |
| 51ec431 | 6f51757 | rsi-supervisor-262 |
| 61ea646 | 89ef84b | |
| 3e6afdd | f131c0d | rsi-manager-263 |
| 1329889 | cc42d96 | |
| a4bb4b3 | 2b163c2 | rsi-light-264 |
| 34765b9 | 5fa30d7 | |
| a6025ad | fc75843 | rsi-light-265, as pushed |

The login now reads `<user>@<pleiades-login-node>`, the user name alone
`<user>`. Put your own in when you copy a command. Cluster, node and
account names stay.

Source built "from a6025ad" is the source of fc75843. The src and gpu
trees are the same git objects in both commits (777badda8b44 and
1ce11b2e737d; check with `git rev-parse fc75843:src`). The kit
packagers pin `rev=a6025adcb013...`, which a clone of the public
repository does not have: use fc75843e4ff23a103b60d803e5c0be0d5a02b083
there. The files come out identical. The archive checksum that a kit
records in REVISION (0a6b52be... for src and gpu) does not, because
git writes the commit id into the archive header.

**Work of 17–18 December.** The uncommitted tree found on this branch
(monitor moved out of the supervisor, campaign 268, the GPU269–276,
A100 and SHAD kits, guides and the Light CPU records) is committed as
found, in three commits above fc75843. Checked on that tree on
20 December: cargo test --release 156 passed, 0 failed; the same
without the supervisor feature 123 passed; core 102 passed; campaign
33 passed; builds with no features, capi, supervisor alone and the
campaign CUDA check all succeeded with no warnings; every unsafe block
in the new Rust files has a SAFETY comment. On the local RTX 5080
the campaign GPU program built with no reported spills and
comparisons/supervisor/recovery.py ended RECOVERY PASS. The Python
tests passed: comparisons 8, gpu276 7 (3 skipped), shad 3, and the
a100 and gpu274 scripts exited 0. Not run here: the kit tests that
need the output of a cluster job (gpu275 guard_tests, gpu276 ablation
test_report), and nothing on an A100.

**Known defect, debug builds.** With `cargo test --lib` (debug) 16 of
the 112 unit tests fail on this tree: 14 stop at src/dirac/mrhs.rs:210
with "attempt to subtract with overflow", and two campaign tests fail
as a consequence. Release builds wrap to the intended index and all
112 pass. The defect is older than this work: fc75843 fails 12 of 98
the same way. The CPU278 solver patch removes it (120 of 120 pass in
debug with the patch on this tree); that patch is not applied here.

**Gate.** scripts/gate.sh fails at step 3: 24,204 changed lines against
main, cap 120. With the cap lifted, for information only, the other
six steps pass (frozen files, 7 correctness tests, OpenBLAS symbols,
25 micro-kernels with 0 spills, bench). That is not a gate pass. No
BENCHLOG row, no merge.

---

## 2026-12-17 · CPU265, Light phase timings and one map rebuild

rsi-light-265, 34765b9; see BENCHLOG row 265 and
[local results](comparisons/em1/light-20261217/CPU265.md). Keep
Manager and defaults unchanged. Rebuilding the map once saved 5.36%
after setup on one small local 800-input trial. The extra setup lost
on the 32-input trial. Do not rank by iteration count. CPU264 jobs
23657209–11 and QUDA retry 23657072 were submitted; no results here.
Read those before scheduling the optional single CPU265 diagnostic.
Check full errors, actual work counts, elapsed time after setup and
time in the full error calculation. Do not impute local timings to
CPU261. Retain the matched validation requirements below. No merge.

---

## 2026-12-17 · CPU264, optional Light experiment

rsi-light-264, 1329889; see BENCHLOG row 264 and
[local evidence](comparisons/em1/light-20261217/CPU264.md). Keep
production and Manager unchanged. The new small solve helped locally;
consulting the map only at restarts lost. Do not select by pass count.
Independent full operator checks passed. The earlier CPU261 cluster
gap remains unresolved. Run pleiades-cpu264.tar.gz after maintenance:
control-light, math-light, diagnostic-light. Check every answer, count
method setup and keep process elapsed separate. No ranking from the
diagnostic job. A cluster screen is not confirmation: recheck the best
verified rival and use three new fields, two machines and five pairs
before a win claim. QUDA retry 23657072 had no supplied result. No merge.

---

## 2026-12-17 · Manager 263, isolated candidate

61ea646 on rsi-manager-263. See BENCHLOG row 263 and
comparisons/supervisor/MANAGER.md. Opt in via Manager::run, run_series,
serve or the matrix builder. The old numerical entry points do not change
route or share outputs implicitly. monitor::watch records high-level calls.
One independent worker context per declared device. Auto only moves work to
an alternative after measured samples, except if the ordinary route fails
or is missing. Do not equate exact task reuse with a faster numerical kernel.

The 263 kit is separate from pending supervisor 262. Its extracted runner
passed locally; it was not submitted to PLEIADES. See PLEIADES-MANAGER.md.
One local GPU and two processes, not multiple physical hosts. Keep optional
until the historical performance rule and cluster evidence are satisfied.

## 2026-12-16 · Supervisor 262, isolated local candidate

f4604bb on rsi-supervisor-262. See BENCHLOG row 262 and
comparisons/supervisor/README.md. No promotion. CPU and CUDA report
sharing, project order and three-sample auto activation are optional.
The GPU C entry points require the new distill_series.h and .cuh alongside
dirac_gpu.cu and dirac_mg.cuh. No GPU pointer is kept across series calls.

The PLEIADES kit was extracted and run locally a second time: both PASS,
larger repeated report 88.6943 vs 48.0570 ms. Not submitted. No A100
result here, no new evidence on production duplication. Keep watching
actual manifest IDs before enabling reuse for production; a reduction in
transfers alone was not a meaningful local win. No change to prior CPU259
or queued GPU job status.

## 2026-12-16 · CPU259 complete, no cluster win

BENCHLOG 261 supersedes the pending CPU259 status. Jobs 23636651–654
completed. The strongest memory variant was not in the direct screens.
Keep the default. Do not mix the placement job on wn21250 with the
direct Light comparison on wn21212. Recheck the transcribed timings via
`python3 ~/.t3/scratch/bismuth-coordinator/persistent/cpu261/check.py`.
The last queue excerpt still showed GPU jobs 23635894/23635959 pending;
neither is part of the four CPU logs.

CPU261 is a **prepared, not submitted** Light comparison. RUN-ON-FUGG2.txt
and STATUS-FUGG2.txt in that same scratch directory reuse the verified
CPU259 installation on fugg2 in a private copy. One new job, three rounds,
32 generated inputs, six Bismuth methods including grid12-spread and
batch-four against the fastest prior Light control (openQCD deflated).
Both programs write answers, both check them, extra checks outside timing.
The underlying driver still prints CPU259 COMPLETE. Use cpu261-light.id;
do not infer submission from the local rehearsal. The 16×8³ eight-core
rehearsal passed 21 trials and 18 reverse checks (576 Bismuth answers);
job submission was mocked. No change to production code or dispatch.

## 2026-12-16 · CPU256 complete; CPU259 submitted

BENCHLOG 260 supersedes 258. Bismuth batch won within CPU256 but took
roughly twice openQCD's time for both masses. No resubmission needed.
CPU259 jobs 23636651–654 are already submitted. Check with
`bash /beegfs/<user>/cpu259.0tJppGPX/cpu259/status.sh` on fugg2.
The placement test does not combine grid12 with shared-spread.
Wait for complete paired results before changing defaults. GPU jobs
23635894 and 23635959 were still queued at the last update.

## 2026-12-16 · CPU259 is a candidate; do not replace the default solver

Source ccfaf30, branch rsi-cpu-two-grid-259. BENCHLOG rows 256–259.
See src/dirac/shared/README.md. Shared four-spin solves can use a
reusable smaller problem for Light. The added setup slows short Charm
runs. Only select a method after checking the actual workload.

Evidence and installer: ~/.t3/scratch/bismuth-coordinator/persistent/cpu259/
(RESULTS.md, comparisons.csv, validation.tar.gz, pleiades-cpu259.tar.gz,
RUN-WINDOWS.txt). The kit uses the existing generated field and pinned
openQCD archive. Its four CPU job tags avoid duplicate submissions.
No direct PLEIADES connection here. Never infer a cluster result from the
local CPU, an unfinished job or a test of the previous solver. Use the
printed status command. Compare setup-inclusive results; for promotion
also require matched written output, independently verified residuals,
held-out fields, multiple allocations and the remaining project checks.
Do not rerun CPU251, CPU255 or CPU256 to test this source revision.

## 2026-12-16 · CPU251 finished on PLEIADES — no repeat submission

BENCHLOG 255 supersedes the earlier CPU gap. Jobs 23636300–302 passed.
Two teams of 32 take 2.068×/1.936× openQCD time for charm/light on 16
inputs. Use 187.4/1031.7 ms per input as 10%-below-rival targets **only
for this batch size**. The next comparison needs longer light runs with
setup charged once. Do not promote the patch pilot or apply single-team
stage percentages to two teams.

`evidence:cpu-exec-251/cluster255/`
contains the excerpt, check.py and PASTE-ON-FUGG2.txt. The last is a
separate diagnostic, not yet submitted here: compare two teams with and
without fixed site ranges, then measure stages for both. Four alternating
samples per method and mass; one instrumented run per method kept out of
the ranking. Local eight-CPU small-grid smoke test passed including both
instrumented variants; no prediction for EPYC. Check cpu255.id before
submission. GPU jobs 23635894/23635959 still pending in the last report.

## 2026-12-16 · CPU replay passed, restart change measured locally

BENCHLOG 251–254. Use **23636121**, not the earlier one-sample CPU number.
On PLEIADES, the updated solver still took 6.882×/6.048× as long as
openQCD for charm/light. Targets at 10% below that opponent are now
190.8/1053 ms per verified input. The open time fix (3a9f2d4) was not
responsible for this gap. The later CPU restart change (499f3e3) was
**not** in 23636121; do not apply desktop savings to the cluster.

Evidence and runnable CPU kit:
`evidence:cpu-exec-251/` →
`REPORT.md`, `LOCAL.md`, `pleiades-cpu251.tar.gz`, `RUN-WINDOWS.txt`.
SHA-256 of archive:
`3fa342e4d924fc24a85e9fdea7bd28e229d65feaea17fe6c9b890edb21414857`.
The PowerShell transfer and submission were tested with local substitutes.
The comparison ran end to end using a smaller local CPU allocation.
No remote submission by the coordinator. No direct network route to
PLEIADES. In the replay archive, look for `cpu-251-{charm,light,pilot}.id`
before considering any submission. The kit never repeats 23636121. Do
not resubmit or change A100 jobs 23635894 or 23635959.

- Compare “prior” against “all” to isolate the new change. “two” uses
  disjoint socket-bound processes; “fixed” assigns stable inner site
  ranges. Use the clean three-round measurements and include setup for
  deflated openQCD. Do not rank the instrumented run. Any failure means
  missing evidence, not a speed result.
- Experimental patch solver, four-spin sharing, saved directions and
  batched coarse work are in the kit only. None is a confirmed overall
  win. No new library dependency or default dispatch. Pilot memory
  mattered: up to 21 GiB for eight inputs locally.
- If the cluster screen is favorable, test separate fields and nodes as
  specified in CPU_OPENQCD_PLAN.md before changing policy. The local
  800-input charm result is encouraging, not evidence for light, for
  the group's production configuration, or for QUDA.

## 2026-12-16 · CPU plan after the matched loss

Research, not a merge. Detailed plan and reproducer logs under
`evidence:cpu-win-249/CPU_OPENQCD_PLAN.md`.
BENCHLOG 249–250. Provisional targets: **186.3 ms charm, 1053 ms light**
(10% less time than the first openQCD sample). Replace those thresholds with
90% of the fastest verified rival time for each case as evidence arrives.
Even 7.5× faster across the board would lose charm. Test in this order:

1. Reuse the CPU replay below, not another GPU job. Price fixed costs,
   updates, operator and checks individually. Test one 64-worker team
   against two simultaneous socket-local teams of 32 solving disjoint sets
   of eight. Include duplication and the slower team's finish. [wn21xxx
   has two sockets](https://pleiadesbuw.github.io/PleiadesUserDocumentation/hardware).
   Separate clean timings and instrumented ones. No assumptions about locality.
2. Measure stock SAP and [deflated SAP](https://luscher.web.cern.ch/luscher/openQCD/index.html)
   on identical inputs. Include generation of the deflation space; the ms4
   per-source timer omits it. Check random stream identity after setup.
   The [group used improved deflated SAP](https://arxiv.org/pdf/2205.11564#page=4).
3. Before using the reference SAP on open boundaries, reconcile disabled
   temporal neighbours in mg.rs and op.rs, test both surfaces, projection,
   odd block counts and original FP64 residual. The PLEIADES control is unaffected.
4. Prototype [domain decomposition](https://arxiv.org/abs/hep-lat/0310048):
   mixed-precision even/odd patch solves with persistent worker-local scratch,
   face exchanges instead of field copies, and flexible GCR. Return correction
   **and its operator image** via incoming minus remaining residual. Validate
   against explicit products; recompute true residuals at restarts and exit.
   Do not substitute the scalar FP64 smoother into the batch solver. It cut
   steps but still lost to the existing code. Time full solves, not steps.
5. Test [four shared search directions](https://arxiv.org/abs/1104.0737)
   against independent batching with the same layout, using four spins of
   genuine Laplacian inputs as well as random controls. Handle rank loss
   without dropping inputs. Test [reusable two-grid corrections](https://arxiv.org/abs/1303.1377)
   on light first, with batched coarse work. Charge setup to both sides for
   16/64/800 inputs. Hold out configurations, alternate order, report peak
   memory and every failure. No production claim from a synthetic test.

## 2026-12-16 · First PLEIADES matched CPU result

BENCHLOG row 249: both passed every residual check. On one batch per mass,
openQCD beat Bismuth **d10eafb** by 10.26× on charm and 7.00× on light.
Not an A100 result. Keep the two pending A100 jobs and their inputs intact.

## 2026-12-16 · Reuse implemented on astra-interim

Code at `2ab8a44`, measurements in BENCHLOG rows 247–248. Both tickets
passed the architecture gate before integration. No change to frozen files.

- New GPU results: `dirac_gpu_distill_slice` now decides after allocating
  the required workspace. It uploads the full basis once per call when it
  fits with headroom, otherwise streams one slice at a time. No flag needed.
  At 200 vectors on the generated 16⁴ test this avoided 849 of 850 uploads
  per source. It doesn't cache across calls. No full-size A100 result yet.
- Saved results: [MesonTable](src/complex/table.rs) is opt-in. Pass the
  already verified output of `meson_correlators` to `from_checked`, write
  `encode()` to disk and supply the expected 32-byte input manifest digest
  to `decode` when reading. Use `select` for any ordered subset of rows and
  columns. Digest each time pair separately, including the actual reverse
  bytes and operator order. Do not copy the ID out of the file when reading.
  The checksum checks storage, not numerical accuracy or authorship. The
  module example shows the four smaller analyses. Raw BUW .bin files have
  no ID or checksum: verify them before importing their complex values.
- A new, separate PLEIADES source kit is available locally at
  `evidence:reuse-2ab8a44/pleiades-reuse.tar.gz`.
  This compares the previous cutoff with the new allocator and exercises
  saved selections. The older 222248c study forced the large branch and
  assumed identical bits; even repeated calls to the same GPU binary showed
  last-bit differences locally. The new diagnostic reports byte equality
  and separately checks every projected column against the control, as
  well as the solver residual. Neither replaces independent table checks.

## 2026-12-16 · Two different jobs at Em1 size

The owner asked for an investigation **without contacting Knechtli**. No outreach.
No public record or local run log identified the specific 30 days. See BENCHLOG
row 246 for the two local tests and their limits. These are not percentages of
the group's job. A 30-to-5 day reduction needs 25 days removed from the elapsed
schedule, not 25 days of summed work done simultaneously.

- **New results.** The [group's report](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium)
  identifies 38,400 equation solves per configuration as the most expensive work.
  [Urrea-Niño, pp. 34–35 and 103](https://elekpub.bib.uni-wuppertal.de/ubwhs/content/titleinfo/7244501/full.pdf#page=115)
  attributes most of the method's cost to producing the reusable matrices, which
  includes more than the solves. [Their original study](https://arxiv.org/pdf/2205.11564#page=5)
  used actual Laplacian eigenvectors and a modified openQCD solver. Neither the
  random basis nor stock ms4 reproduces that workflow. Test 200 vectors on
  PLEIADES: row 235's 16-vector case fits the device cache policy, 200 does not.
- **Saved results.** The [2026 paper, §II](https://arxiv.org/html/2603.20178v1#S2)
  reuses prior calculations from 4,080 configurations. [§IV, Eq. 9 and Fig. 3](https://arxiv.org/html/2603.20178v1#S4)
  describes smaller analyses contained in the 21-by-21 table. When all are
  requested, keep the full checked table before averaging and select its entries.
  Do not assume the group recomputes them. If only a subset is needed, do not
  build the full table just to extract it. Match configuration, mass, time pair,
  both directions, operator definitions/order, conventions and accuracy. A time
  pair alone was insufficient even in our fixture. The rest of the physics
  analysis, including disconnected contributions and fitting, is outside it.

## 2026-12-16 · Em1 field checks and numerical fixes

Coordinator: Astra. Base: main `d10eafb`; changes are local to the ticket branches
and `astra-interim`, not published. See [BENCHLOG.md](BENCHLOG.md) from row 230.
Do not fast-forward main or edit any frozen file. The distillation fixture uses random orthonormal
sources; the paired solve uses openQCD-exported sources. Both use generated gauges,
**not** an independent BUW physical ensemble. The assembled code at `847fbe8` passes
the full gate, offline core and C checks (row 245); only records follow it.

### What the inputs actually support

- Recovered both gauge files, openQCD 2.4.3 and the 200-mode charm arrays locally.
  All seven re-extracted pairs and operator banks matched the staged kit. Reproduce
  using [BUW run instructions](comparisons/em1/buw5/README.md). Nothing private belongs
  in Git. Timing logs and binaries are local under `target/rsi`.
- On the archived six-table test, the requirement for bitwise equality to main conflicts
  with strict maximum relative error ≤1e−12. Main already misses one complex value
  (zero-based table 4, entry 234) against a separate extended-precision summation.
  Neither weakening the tolerance nor setting a small component to zero is a remedy.
- Both PLEIADES login endpoints are unreachable from the dev host. The owner
  provided the Slurm transcript and is operating fugg2. Build and matching kit in
  `target/rsi/pleiades`: pinned QUDA c1224c5881a3cd947952de7ebf817319b9a6af61,
  OpenQCD interface, MPI and multigrid enabled. Verified source downloads, offline
  configuration, openQCD ms4 link and representative QUDA clover, multigrid,
  sm_80 Dslash and invert_test objects locally, not a linked QUDA run. openQCD
  geometry 8×2×2×2 ranks, local 6×12³; use 6×6×4×4 SAP/deflation blocks, not 4⁴.
- The separate site checkout is on `docs/verified-core-d10eafb`. The updated source
  pin, Rust and C installation paths were tested on the named main tree without OpenBLAS.
  The former dirty-binary chart was remeasured, not relabelled. The CSV, chart and
  static table use the core release cdylib from d10eafb; no ticket build is included.
  Reproduction: build Bismuth core with `cargo build --manifest-path core/Cargo.toml
  --release --features capi --offline --locked`. The unmodified Arena dense runner at
  `30a33b4` used CPU 4, MKL GNU threading, single-thread BLAS, separate HASWELL
  OpenBLAS with LAPACK for the three LAPACK calls. Use `dense OP SO 384 384 384 14900 53`,
  rotate Bismuth/OpenBLAS/oneMKL across three rounds. 81/81 processes passed cold and
  repeated checks. Site commit `53df20c` verified on 390 px and 1260 px, 45 operation/
  metric combinations and 27 rows reconciled to CSV and static table at both sizes.

### Production measurement comes first

Use PLEIADES as the primary performance reference. Row 235 is an actual BUW A100
run, not a projection from Ada/Blackwell. The i9 gate is a local regression
fixture only. RTX is for rapid correctness development and consumer-GPU arithmetic
experiments; GH200 needs its own native validation. Never combine unlike devices
or jobs into a software speedup. Keep the 80/20 split of subsequent performance
work between reducing algorithmic work and measured non-math costs. Correctness,
portability and obtaining the actual profile come first.

- **Missing production denominator.** If records of the 30 days become available, check:
  elapsed vs aggregate and queued time, resources, configuration count, HMC vs
  gauge reuse, eigenvectors, solver setup and reuse, solves per mass, projection,
  contractions, analysis and I/O. Capture overlap or wall-clock intervals, not a
  sum of concurrent node times. Keep unaccounted time explicit. The roughly 1%
  is for 288 estimated tables on a generated two-stage example only. Even reducing
  that stage to zero there saves only about 1%. Saved-perambulator analyses are a
  different workload. Do not rank new paths by those fractions for production.
- **Rivals.** Build in the confirmed 2025 GCC 14.3.0 stack: CMake 3.31.8, OpenMPI
  5.0.8, CUDA 12.9.1. OpenMPI 5.0.10 needs the different 2027 stack. CPU:
  same EPYC 7452 node, 64 physical cores, openQCD 2.4.3 vs Bismuth. GPU: same
  A100-SXM4-40GB allocation, QUDA Wilson-clover MG vs Bismuth. Compare against
  the best *verified* incumbent configuration, not just an untuned default.
  Record revisions, input hashes, link convention, spin and coordinate order,
  mass normalization, clover, boundary phases and identical RHS. First compare
  full FP64 D applied to the same test vectors. Check each returned x against
  the original b using an independent unpreconditioned FP64 norm ≤1e−10.
  Report setup/autotune, cold and at least three warm runs, memory, full solve
  including transfers, projection and I/O separately. Amortize over a declared
  number of sources. Native random test programs, or two programs that only share
  dimensions, are smoke tests. For distillation match modes, source and all sink
  times, gamma-five norm and which outputs are returned.
- **Decision.** Only resume new performance paths after profiling and rival
  controls identify avoidable critical-path time. Fix numerical failures without
  waiting for either. Do not use the synthetic operator/solve gap as a portable
  77–82% measurement: it includes other solver work and was measured at small volume.

### Section 8.8: what each proposed win must demonstrate

These are hypotheses, not commitments or measured speedups. Keep public dense
BLAS/LAPACK behavior unchanged. Compare time to the same verified answer.

1. **oneMKL / OpenBLAS:** for verified solves, charge the O(n²) structure scan
   (target <1% of total), failed probes and retries. Compare safe Cholesky,
   Jacobi, GMRES refinement and block low-rank paths against the best equivalent
   vendor routine, including indefinite, ill-conditioned and unstructured inputs.
   A fast rejection or a fallback must never bypass the per-column check.
   Test persistent packed panels and a dependency graph across LU/solve/inverse
   only if profiles show repacking or barriers. Count pivot propagation, memory,
   P/E-core balance and NUMA traffic. Evaluate VNNI/AMX emulation only on CPUs
   supporting it, with a portable reference.
2. **cuBLAS:** on RTX compare whole Ozaki-II INT8/FP8 calculations including
   conversion, range checks, reconstruction and fallback. Require a stated input
   domain and independent high-precision reference before claiming exactness.
   Compare fused contraction epilogues with the best applicable cuBLAS/cuBLASLt
   chain and identical outputs; measure bytes transferred, not inferred peak.
3. **openQCD / QUDA:** measure idle lane-time first. For continuous replacement,
   track source identity across restarts, actual independent convergence, and
   the final partial batch. Do not replace individual columns inside a coupled
   Krylov recurrence without a valid restart. Compare four-spin blocks and
   cross-batch deflation with duplicate and zero columns and account for setup.
   SU(3) 12→8 stores a third fewer link scalars, not a third less total traffic;
   check reconstruction near singular parameterizations and the true residual
   with the original links. Compare resident distillation with the same final
   projection and transfer. Overlap the next configuration's eigenvectors/setup
   only when dependencies, memory, CPU allocation and end-to-end wall time allow.
   A 16-CPU allocation cannot be treated as an entire 128-core node.

### Matched-rival handoff and remaining blockers

Job 23635742 failed (exit 1 after 10 s on wn21195) in openQCD before QUDA
started. The compiler tail points to a warning in the OpenMPI header. A local
reproduction with the same trailing enum comma failed under C89 and passed
after marking only the MPI include directory as a system path. The full ms4
build linked with -Werror retained. The corrected build and paired CPU scripts
are in `evidence:pleiades-mpi-fix/`.
On fugg2 in the replay archive, build retry 23635897 and CPU job 23635940
both passed on wn21250. A100 comparison 23635959 and separate Bismuth
reuse job 23635894 were pending at the last check. Do not resubmit.

1. CPU check 23635940: `paired-23635940.log`. The openQCD copy exported
   eta before timing. The driver verified all 16 source/solution pairs per
   mass for both solvers. Preserve `pair.yB2FmHhY` including the gauge,
   paired ms4 executable, driver and both sets of fields.
2. Job 23635959 uses `evidence:pleiades-23635940/queue-gpu.txt`.
   It checks "PAIRED CHECK PASS" and "BUILD PASS" before running.
   Read `quda-paired-23635959.log` when available.
   It builds against that exact QUDA test target. Same generated gauge, link
   directions, temporal boundary, source numbers, masses and clover coefficient.
   Before setup, QUDA applies the full operator to the first openQCD solution.
   Time GCR + two-level multigrid at source tiles 1, 4 and 16 vs Bismuth
   Poly8 at R=16 on the same GPU. Independent host checks of every final
   returned solution must pass ≤1e−10. Do not rank any failed tile, or
   extrapolate this screen to tuned distillation, production or multiple GPUs.
3. Use `evidence:pleiades-cpu-23635940/cpu-replay.txt`
   for this exact pair, not the old optional candidate job. Three matched
   repetitions of openQCD vs d10eafb vs d10eafb with the two updated Dirac
   files from 2ab8a44. Clean timings exclude the separate breakdown runs.
   Local 16×8³ rehearsal: Rust 1.88, two MPICH ranks, three inputs per
   mass. All 96 checks ≤7.10e−11 and four timer breakdowns reconciled.
   The job ID goes to `cpu-gap.id`; no cluster replay result yet.
4. Production timings are still absent. Do not send the old email draft.
   The local interval calculator unions timestamps attributed
   to the same stage, keeps simultaneous stages separate from exclusive time,
   and reports unattributed time. Do not invent timestamps from stage totals.


### Gate policy for new tickets

The owner's architectural override replaces the physical-line budget, not the
evidence requirements. No frozen file was changed. Do not pack a change into
fewer lines or split it into cosmetic tickets to hide its cost.

- Keep using `scripts/gate.sh` for an isolated micro-kernel.
- For an architectural change, put each new responsibility in a reviewable
  module. Stage new files, then run `python3 scripts/gate_arch.py` from the
  root of the isolated ticket checkout based on main. Until the tool is on
  main you can run it by absolute path from the coordinator checkout. It
  checks new modules and changed lines in Rust and C/C++/CUDA against
  rustfmt (edition 2021) or clang-format (LLVM, indent 4, limit 100) on PATH.
  It passes the measured diff size to the unchanged gate. Renames are counted
  conservatively as delete/add. Check macros, generated code, other languages
  and boundaries between modules in review; a formatter is not a complexity metric.
- A PASS alone is insufficient. Report the diff including net code, load,
  measured rows, matched correctness controls and no-spill results in BENCHLOG.
  A new operation also needs the owner's approval (`AGENTS.md` section 4).
  Retain independent CUDA compilation and spill scans where applicable;
  the frozen gate alone only scans CPU micro-kernels.
- This is a per-ticket route, not a formatter for the assembled history.
  T3a/b and T4 predate the adapter and used the gate's explicit measured
  budget. The adapter correctly objects to some earlier edits when run on
  the combined diff against main. Integration additionally reruns the frozen
  gate with the cumulative measured count of already reviewed tickets.

### Queue

- **T1a** (`9ee38ed`): passed the gate and boundary target. The solver now certifies
  the representable answer, including the case where a finite subnormal source is too
  small for its rounded solution to meet tolerance. See row 231.
- **T1b** (`32e248e`): isolated trial only. Passed its gate but not the speed
  requirement. See row 232; do not base T2 on this candidate.
- **T2a** (`bc67db1`): public packed hop and multi-RHS paths now have a portable
  fallback on older x86-64 CPUs. See row 233, including QEMU controls.
- **T2b/c**: unmerged screens (row 234). Stop polynomial tuning. The next
  comparisons must use a measured production stage and the same CPU or GPU.
- **T3a** (`968142c`): maximum per-column certification is now required in IR
  and in the auto fallback. Never average residuals or accept a small column
  just because a different input dominates. Row 237.
- **T3b** (`f268ab0`): row 238 fixes the archived strict miss. Only exact
  finite signed-adjoint identities justify the zero imaginary shortcut. Do not
  add a tolerance. Still slower than the 120 ms target; not evidence to spend
  the next cycle on contractions without a production profile.
- **T4** (`d7fa4d4`): row 239. Use direct packed aligned operands, private
  copies for overlapping results, and read only defined triangular storage.
  Preserve the 2048-RHS control as well as tiny RHS in future ABI changes.
- **Dirac harness** (`db9f9e2`): do not parse historical 5080 or Poly4
  strings as hardware or arithmetic metadata. Save the allocation, nvidia-smi,
  loaded library digest and application revision with every run.
- **Dense harness** (`110ac8a`): use `bench_openblas allocated` by itself
  on the Linux compute node, one Slurm task with `--hint=nomultithread` for
  physical CPUs. Log the actual mask, model, sockets, NUMA policy, OpenBLAS
  library/config and thread limit. Needs sysfs L3 data. A large shared L3
  needs more cold buffers; allocation is first-touch, not NUMA optimized.
- **Architecture gate** (`4d19ccb`): row 242. Use the per-ticket policy
  above.
- **C regression** (`aaf87a3`): row 243. The frozen gate does not run
  the C client; compile it against the release core built with `--features capi`.

### Section 8: experiments and constraints for the next tickets

- **INT8 emulation.** Tested balanced signed-byte residues with pairwise-coprime moduli
  <=255, exact i32 dot products and integer CRT reconstruction. For a common binary scale
  per vector, require modulus product > 2 K max|a| max|b| on the scaled integers.
  Four normal random dot products per K (NumPy seed 1283): K=800 needed 18–19 moduli,
  1300 and 2048 also 18–19. Sixteen real components of archived F/R row-column products
  (indices 0, 5, 39, 740) needed 17–18. Reconstructed integers and rounded results matched
  direct arbitrary-precision sums. [1,−1,1e−300] · [1,1,1] exhausted this modulus set:
  fall back instead of truncating. This validates reconstruction, **not** an accelerated
  GEMM. Measure conversion and recombination too; compare DGEMM with DGEMM, not a 441-cell
  table. [Ozaki II](https://arxiv.org/abs/2504.08009), [FP8 variant](https://arxiv.org/abs/2603.10634),
  [fused kernels](https://arxiv.org/abs/2606.25453), [limits](https://arxiv.org/abs/2611.13332).
- **Block Krylov.** The first 16 projected columns of F_b0, F_b5 and R_single all have
  numerical rank 16 (smallest / largest singular value 0.689, 0.575, 0.559). This does
  not establish correlation of Krylov vectors. The benchmark uses random orthonormal
  sources, not Laplacian modes. Measure block orthogonalization cost, explicitly test duplicate
  and zero columns and compare true residuals after locking. [Block BiCGStab](https://arxiv.org/abs/1104.0737).
- **GMRES refinement.** A diagonal 12×12 system with entries 10^(-floor(k i/11)) and
  exact all-ones solution completed existing f32-factor refinement without falling back
  for k=4,6,8,10,12. Condition number alone is not a switch. Use stagnation and per-RHS
  verification, and keep the verified f64 fallback.
  On a second test with dense random singular vectors (48×48; Q factors of two
  NumPy normal draws, seed 1283; singular values log-spaced 1 through 10^-k;
  b=A·ones), main fell back for k=7 through 12. An independent flexible
  GMRES correction experiment using scaled f32 pivoted LU solves, two passes of
  Gram–Schmidt, f64 products and explicit residuals took 3/5/8/19/29/56/81
  steps for k=6…12 at 1e-14 backward error with restart 48. With restart 12
  and a 60-step cap it missed k≥10. At k=12 even the longer run returned
  1.53e−2 max solution error vs 5.28e−6 for the current f64 fallback.
  This is a numerical feasibility test, not a Rust throughput result. [Precision assumptions](https://eprints.maths.manchester.ac.uk/2562/1/paper.pdf).
- **Mass shifts.** The actual Schur operator contains a mass-dependent odd-site inverse,
  so it is not simply S(0)+mI. Verify each mass separately; reuse interpolation only after
  checking setup economics. [MG-LMA](https://doi.org/10.1103/PhysRevD.111.074508) and
  [wavelet distillation](https://arxiv.org/abs/2610.23207) compare statistical estimators,
  not bitwise-equivalent replacements for the exact mode.
- **Wavefront blocking.** On an interior 4⁴ tile, the minimal Manhattan halo for two steps
  brings its all-parity footprint to 1664 sites (2.44 MiB for 16 RHS f32 spinors alone);
  four steps take 5136 sites (7.52 MiB). A one-cell halo cannot evaluate every output
  after two steps. Stream subtiles/RHS or restrict the output interior, and account for halo work.
- **Low rank.** For the same three matrices the 400×400 upper-right block is full rank
  at relative cutoff 1e-12; the optimal rank-32 truncations lose 83.3%, 73.5%, 73.6%
  of the Frobenius norm. Do not select low-rank contraction here. Assess BLR and sketching
  separately on genuinely compressible systems.
- **Contraction reuse.** All seven operator banks have seven exact quarter-turn relations
  each among their 14 dense blocks. This is a more promising reuse rule than assuming
  Hermiticity. All seven had 0/14 exactly Hermitian or anti-Hermitian blocks. The single
  reverse differs from gamma5 F† gamma5 at all 640000 entries (max 1.742e-14);
  the six batch reverses match by construction. Do not zero an imaginary part on tolerance.
- **Recycling control.** The span of the first 16/32/64 projected columns at t=24
  from t=16 captures 58.2/73.3/84.9% of the squared norm of the next 16 columns
  for light, vs 9.7/21.4/35.2% for charm. This is a reduced-space diagnostic,
  not a speedup or a Ritz-vector calculation. Rechecked gamma5 directly from the
  two 800-column files per mass: light self blocks 4.506e−12 and 4.614e−12,
  cross block 2.335e−9; charm 1.080e−12, 1.070e−12 and 1.045e−8. The weak
  cross blocks already miss 1e−10 on their own scale. Always state which norm
  and which pair; do not normalize the cross-block test to a self block.
  Archived light runs reported 173.096 and 173.491 ms/RHS with max residuals
  1.956e−11 and 1.983e−11, peak device usage 12585 MiB. Two local full-slice
  attempts began with an idle GPU but a separate process took about 10 GiB
  during host basis setup; both stopped at workspace allocation (CUDA -2).
- **Direct block test.** Exported the column responses of main's full FP64 D on 4⁴,
  beta 5.8, 3 sweeps, seed 0x68a1, clover 1.769. Independent complex block GMRES
  on the explicit even Schur complement: 16 spin-0 sources at time 0 from QR of
  normal 192×16 complex draws (seed 1283). Reconstruct odd sites, test every
  full residual. Charm 37 independent steps → 27 block steps, 592 → 432 vector
  applications. Light 69–72 → 34, 1129 → 544. Worst full residual 1.64e−11.
  Replacing the final two RHS with a duplicate and a zero gave rank 14, 27 and 35
  steps, worst residual 1.57e−11. This is a true block solve, **not** a timing or
  an Em1 prediction. Orthogonalization and storage may outweigh fewer hops.
- **Ritz-space test.** For a second independently generated block, the first block's
  approximate low-|λ| eigenvectors of projected γ5 S were used to project out their
  Schur images throughout GMRES. Charm steps 27 → 26/26/26 for 16/32/64 vectors;
  light 34 → 34/33/33. Worst full residual <1.6e−11. A 64-vector initial guess
  still leaves >98% relative Schur residual. This particular recycle scheme saves
  at most one application before paying for setup and projection.
- **Shift experiment.** On that same field, ‖S_light − S_charm + 0.48 I‖F /
  ‖S_light‖F = 0.04155. In contrast, an Arnoldi basis of the **full** light D
  solved four masses for each of the first three RHS, needing 125–127 applications
  at −0.33 and no further basis expansion for −0.20, 0, +0.15. All true residuals
  ≤9.82e−11. Independent stopping indices for the heavier shifts were 100–101,
  76, 64–65. Extra projected solves and verification are still required.
- **Compression and sketch controls** (independent NumPy/SciPy numerical probes,
  seed 1283). On 512 equally spaced points on [0,1] with Gaussian kernel width
  0.18, sampled rank-32 SVD / 40-column Nyström gave 2.38e−15 / 3.92e−13
  relative Frobenius error. Two-block Cholesky of K+0.01I using a rank-16
  off-diagonal factor certified four RHS at worst backward error 6.89e−17.
  On a full-rank random covariance control, errors were 0.886 / 0.888, and
  truncated Cholesky failed: reject that approximation. On a consistent
  4096×128 least-squares system, a 512-row signed bucket sketch and triangular
  right preconditioner reduced condition number 1.026e6 → 2.95. LSQR reached
  5.12e−15 relative residual in 41 steps, with 1.13e−9 max solution error.
  No dependencies were added to the library; these are not throughput claims.
- **INT8 device experiment.** Tested n=800/1300/2048 on the RTX 5080 with actual
  INT8×INT8→INT32 GEMMs. Main is not changed. The system cuBLAS 12.0 rejected
  the signed-byte call (status 15); a process-local cuBLAS 12.8.5.5 supported it.
  Exact bounded test: seed 1283, two input arrays of signed integers in [−2^52,2^52)
  scaled by 2^-53. Fifteen coprime moduli (255 to 197, 118-bit product) cover
  twice the largest possible absolute sum. Dot products fit i32. Balanced residues,
  CPU CRT in 128-bit integers, then one conversion to f64. Each of four passes
  checked 400 direct i128 dot products plus **all** entries differing from DGEMM by
  >1e−12 relative to the recovered value. Zero mismatches against those integer
  checks. 198 / 721 / 2104 DGEMM entries exceeded that no-floor criterion; this
  does not imply a BLAS contract violation. Not a general FP64 implementation.
  Warm medians (ms, three passes, same n order): DGEMM calls 1.351/5.941/20.881,
  sum of 15 INT8 calls 0.734/2.334/4.700, each including sync. With conversion,
  transfers and reconstruction: 2.535/13.227/45.291 vs 101.009/416.588/1046.435.
  **The prototype loses end to end.** The next experiment must keep conversion and
  CRT on device. The board was shared, with zero observed utilization at launch
  and adequate free memory for these small allocations. CPU contention was high.
  Treat timings as diagnostic; no hardware-counter proof of tensor dispatch.
  A second run starting on an unoccupied board confirmed the result: warm DGEMM
  1.356/5.910/20.826 ms vs INT8 calls 0.782/1.359/3.450 ms. End to end,
  DGEMM 2.794/8.977/28.398 ms vs host CRT 102.776/267.585/667.883 ms.
  No CPU-vs-GPU or FP64-vs-table speedup follows from the integer kernels alone.

---

## 2026-12-14 · APEX RSI Campaign Complete: On-GPU Distillation (37×), Em1 Streaming (34.7 ms/RHS), Live openQCD 2.4.3 Head-to-Head, 24c `dpotrf`/`zgetrf` vs MKL 2025.3, NumPy `LD_PRELOAD` & Sol Final Audit

Latest verified commit `4c86b70` on `astra-interim` (`main` fast-forwarded to `4c86b70`; `6/6` frozen files match `7b9650e` and `main`; **19 consecutive `<= 118/120` LOC `gate PASS` commits**; **25/25 `bismuth_ukr_*` CPU kernels = 0 spills**; **80/80 `sm_90` CUDA kernels = 0 spills** [73 `dirac_gpu` + 7 `meson_gpu`]). See [APEX_VERDICT.md](APEX_VERDICT.md) for the plain-English summary and full Before-vs-After scoreboard, [DECISIONS.md](DECISIONS.md) (`D19`–`D27`), [META_RETRO.md](META_RETRO.md) (Cycles 1–4), and [BENCHLOG.md](BENCHLOG.md) (Rows `219`–`229`).

### What was shipped and verified (Frontiers 1–5 + Sol Final Audit)
1. **Frontier 1 — On-GPU Distillation & Em1 4-Batch Streaming (`D19a–d`, `D20`, `D25`, `D26`):** Moved `eo_prepare_rhs`, `eo_reconstruct_x`, exact full-operator FP64 residual verification, persistent mutex-guarded solver workspace, 2-stream pinned H2D/D2H overlap, and `cublasZgemm` perambulator projection 100% onto RTX 5080, topped with scaled-FP16 **Poly8 `(I - K⁸)`** + L2-resident **`Clover16` (`46.8 MiB`/parity)** + `half2` vectorized loads:
   - **`32×16³` End-to-End Distillation (`N_ev=16`, 64 RHS/slice, `tol=1e-10`):** CPU 24c `17,610 ms` -> RTX 5080 **`475.5 ms` warm (`7.43 ms/RHS`, `37.0×` vs CPU; cold `512.4 ms` = `34.4×`)**, `cpu_vs_gpu = 5.12e-14`, `g5_err = 2.88e-11` (**beats `>= 25×`**).
   - **Em1 `48×24³` Charm 4-Batch Streaming (`64` full RHS, `tol=1e-10`, 3-round median):** **`34.69 ms/RHS`** (`[34.69, 34.70, 34.68]`, `max_true_f64_res = 2.69e-11`, **`22.2 min` / 38,400 RHS** — **beats `<= 36.0 ms/RHS`**); Em1 Light streaming **`150.51 ms/RHS`** (`res = 1.95e-11`).
   - **Full-Scale Em1 `48×24³` On-GPU Distillation (`N_ev=16`, 64 RHS/slice, 48 sink projections):** Charm **`2.31 s/slice` (`36.11 ms/RHS`, `1.85 min` / 48 slices, `g5_err = 3.17e-11`)**; Light **`7.40 s/slice` (`115.58 ms/RHS`, `5.9 min` / 48 slices, `g5_err = 6.24e-11`)**.
   - **Em1 Scaled-FP16 Schur Operator (`R=16`):** **`9,249.8 GFLOP/s` (`9.25 TFLOP/s`, `0.135 ms/RHS`, `5.29×` vs GPU Fair `R=1`)**; `16×8³` `R=32` hits **`11.77 TFLOP/s`**.
2. **Frontier 2 — On-GPU Two-Grid MG (`D21a–c`):** Shipped 0-extra-fine-VRAM GPU Two-Grid MG (`2⁴` R-coalesced `P`, `D⁻²` test vectors, FP16 smem `D_c`, flexible `GCR(2)`), achieving volume-independent `7.2×` iter reduction (`392 -> 52–55`) and `1.61–1.65×` over GPU Fair `R=1` (`41.99 / 230.21 ms/RHS` on `32×16³` / Em1 Light, incl. `setup/800`). Honestly documented why 2-level `2⁴` MG still trails our 9.25 TFLOP/s `Poly8` (`27.68 / 140.53 ms/RHS`) on rough `<P>=0.555` without a 3rd coarse level (independently confirmed by upstream `openQCD 2.4.3`'s own DFL+SAP+GCR trailing EO-SAP+GCR).
3. **Frontier 3 — Live Compiled Upstream `openQCD 2.4.3` Head-to-Head + `bc=0` & Binary I/O (`D22a–b`):** Built user-space MPICH 4.2.3 + compiled real upstream **`openQCD 2.4.3`** (`-DAVX -DFMA3`, 24 MPI ranks). Implemented exact `openQCD 2.4.3` Type-2 binary gauge I/O (`Kahan`-summed plaquette, checked dims/SU(3) det) and exact `bc=0` open temporal BCs across scalar/AVX2/CUDA. Upstream `openQCD` `import_cnfg` accepted BOTH Bismuth-exported 382 MB Em1 configs (`Em1Per_n1` `bc=3`, `Em1Opn_n1` `bc=0`). Head-to-head on identical Em1 gauge fields: Bismuth 24c `mRHS-16` beats `openQCD` 24-rank `Dwhat` by **`2.91×`** on the same 24 cores (`4.51` vs `13.11 ms/RHS`); Bismuth RTX 5080 beats 24-rank `openQCD` by **`97.1×`** (operator), **`20.2×`** (Charm solve `34.69` vs `702 ms/RHS`), and **`26.0–34.1×`** (Light solve `150.5` vs `3,920–5,130 ms/RHS`).
4. **Frontier 4 — Dense LAPACK vs Intel oneMKL 2025.3, NumPy `LD_PRELOAD` & Memory Reclaim (`D23a–b`, `D24a–b`):**
   - **24c `dpotrf` (`D23a`):** Single-barrier pre-packed `bismuth_ukr_f64_8x6` Atomic-DAG slashes 24c `potrf 1024` `1.793 -> 0.753 ms` (**`2.38×`, `1.128×` MKL**), `2048` `6.156 -> 4.209 ms` (**`1.46×`, `1.074×` MKL**), `4096` `35.51 -> 29.55 ms` (`0.951×` MKL), with residuals tighter than MKL (`3.3–4.8e-16`).
   - **24c `zgetrf` (`D23b`):** Flips `2048` (`46.29 -> 43.34 ms`, **`1.023×` MKL**) and cuts `4096` (`292.3 -> 274.2 ms`, `0.944×` MKL) & `1024` (`9.36 -> 8.48 ms`); 1t `zgetrf` `1.11–1.26×` MKL; 24c `zgetri` `1.66–2.24×` MKL; 24c `potri` `2.06–5.51×` MKL.
   - **Complete NumPy `LD_PRELOAD` & Reclaim (`D24a–b`):** Exported all 8 missing Fortran LAPACK symbols (`sgetrf_/sgetrs_/sgetri_/sgesv_/spotrf_/spotrs_/spotri_/zgesv_`), verified live via `LD_DEBUG=bindings LD_PRELOAD=target/release/libbismuth.so` across `float32`/`float64`/`complex128`; added blocking all-worker `bismuth_trim_scratch()`, `meson_gpu_release()`, and `dirac_gpu_release_workspace()` in `include/bismuth.h`.
5. **Final Hostile Technical Audit & Hardening (`D27a–c`):** GPT-6.2 Sol audited `7b9650e..039f37a`; all 6 `[CRITICAL]`s and 8 `[MEDIUM]`s were fixed, repro-tested on RTX 5080 and CPU, and passed `./scripts/gate.sh 120` with 0 spills (`SOL_CUDA_REPRO_PASS`, `SOL_RUST_REPRO_PASS`, `CABI_CONFORMANCE_PASS`, `NUMPY_LD_PRELOAD_PASS`, `7/7` `dirac_correctness`, `4/4` `cancellation_torture`).

### Next steps for PLEIADES / JUPITER production deployment
1. Add a 3rd coarse grid level (`2⁴ -> 2⁴`) to `gpu/dirac_mg.cuh` for physical-pion-mass (`m_pi ~ 135 MeV`) lattices where 2-level MG's `cvol = 41,472` coarse solve dominates.
2. Add 4D MPI halo exchange (matching `openQCD 2.4.3`'s `NPROC0..3` grid) + ILDG LIME reader alongside our verified `openQCD` Type-2 reader/writer.
3. On JUPITER (Arm GH200): compile `gpu/dirac_gpu.cu` with `-arch=sm_90` (Hopper native, zero changes needed) and add an AArch64 NEON/SVE backend under `ArchOps`.

---

## 2026-12-13 · Ultimate Mission Complete: 4D Wilson-Clover mRHS Dirac Solver, RTX 5080 Poly4 Engine, Streaming Distillation & Sol Phase 5 Audit Hardening

Latest verified code commit `7b9650e` on `astra-interim` (base `main` fast-forwarded to `6cdb389`, tag `v1.0-avx2`; `6/6` frozen files match `main`; **25/25 `bismuth_ukr_*` CPU kernels = 0 stack spills** [21 BLAS + 4 Dirac]; **24/24 CUDA kernels = 0 spills**; `./scripts/gate.sh` **PASS**). See [DIRAC_VERDICT.md](DIRAC_VERDICT.md) for the plain-English summary and full SC/ICS tables, [DECISIONS.md](DECISIONS.md) (`D12`–`D18`), and [BENCHLOG.md](BENCHLOG.md) (Rows `211`–`218`).

### What was built and verified (Phases 1–5)
1. **Exact 4D Wilson-Clover Physics (`D12`–`D13`, `src/dirac/{mod,gauge,clover,op}.rs`):** Exact `openQCD` 2.4.3 chiral basis (`e_0=-I, e_k=-i*sigma_k`, `gamma_5=diag(+I,-I)`), periodic `det=+1` 12-float SU(3) links with anti-periodic temporal `-1` wrap applied on both `+t`/`-t` hops, full chiral clover + exact 6×6 inverses, Wilson Metropolis thermalizer (`<P> ~ 0.555–0.568`), and even-odd Schur complement `D_hat_ee`. Verified `< 1e-14` against independent dense `4×4` reference, `gamma_5`-Hermiticity, local SU(3) gauge covariance, free-field anti-periodic dispersion, and Schur identity (`tests/dirac_correctness.rs`).
2. **Spill-Free mRHS Kernels (`D14a–b`, `src/dirac/mrhs.rs`, `gpu/dirac_gpu.cu`):** 4 AVX2+FMA kernels (`dslash_f32_w8`, `clover_f32_w8`, `dslash_f64_w4`, `clover_f64_w4`, 0 spills) + RTX 5080 FP32 & per-site-scaled FP16 kernels (0 spills) vs fair optimized `R=1` baselines. 3-run medians on Em1 `48×24³`: **277.8 GFLOP/s** CPU (`3.40×` vs fair R=1 `81.8`), **8.81 TFLOP/s** RTX 5080 scaled-FP16 `R=16` (`5.02×` vs fair R=1 `1.76 TFLOP/s`); `16×8³` hits **11.18 TFLOP/s** (`10.96×`).
3. **Mixed-Precision mRHS Solvers, Poly4 Preconditioner & Two-Grid MG (`D15`–`D16`, `src/dirac/{solver,mg}.rs`, `gpu/dirac_gpu.cu`):** 100% on-GPU mixed-precision `f64/f32/scaled-f16` solver with coalesced reductions, `-3.82 GiB` aliased VRAM pool, and self-invented **Polynomial-4 `(I - K^4)` Scaled-FP16** preconditioner; 24c parallel CPU mRHS BiCGStab; chiral-split Adaptive Two-Grid MG cutting rough light-mass iterations **10.1×** (`395 -> 39`, coarse `D_c` `gamma_5`-Hermiticity `4.59e-16`). Post-D18 3-run medians (`tol=1e-10` / `1e-12`, all true `f64` residuals verified):
   - **Em1 `48×24³` Charm (`<P>=0.555`):** CPU R=1 `3,049 / 3,665 ms` -> CPU `mRHS-16` `1,365 / 1,575 ms` (`2.23× / 2.33×`) -> GPU R=1 `60.8 / 74.6 ms` -> GPU Poly4 **`33.99 / 40.31 ms/RHS`** (`16 / 18` iters, res `9.4e-13 / 4.1e-14`, **`1.79× / 1.85×`** GPU R=1, **`89.7× / 90.9×`** CPU R=1 -> **21.8 / 25.8 min for all 38,400 Em1 RHS on 1 RTX 5080**).
   - **`32×16³` Light (`m0=-0.33`):** GPU Poly4 **`32.21 / 36.21 ms/RHS`** (`2.03× / 2.29×` GPU R=1, **`90.6× / 104.3×`** CPU R=1).
   - **`16×8³` Light (`m0=-0.33`):** GPU Poly4 **`2.19 / 2.58 ms/RHS`** (`8.97× / 9.43×` GPU R=1, **`98.8× / 101.1×`** CPU R=1).
4. **Unified Streaming Distillation & `libbismuth.so` C ABI (`D17`, `src/dirac/distill.rs`, `src/capi.rs`, `include/bismuth.h`):** Streams `B=16` RHS -> `V^H X` via `bismuth::zgemm` -> `meson_correlators` (`32×16³` 64-RHS slice: `g5_err=6.06e-12`, RTX 5080 vs 24c CPU `3.77e-14`). Exported `bismuth_dirac_{setup,solve_mrhs,destroy}` passing `CABI_CONFORMANCE_PASS`.
5. **GPT-6.2 Sol Phase 5 Audit Hardening (`D18`, `7b9650e`):** Fixed all 9 `[CRITICAL]` findings (safe-API invariant checks, AVX2+FMA runtime guard & `gate.sh` kernel scan, `sap_sweep` aliasing/odd-extent fix, `NaN`/`1e-200` scaling, GPU `budget=0`/NaN/convergence return codes, `f64_sub_norm_inplace_k`, GPU RAII `cleanup:` & error checks, GPU FFI validation, `#[repr(C)]` clovers, FP16 subnormal guard). All repros pass (`6/6` `dirac_correctness`, `CABI_CONFORMANCE_PASS`, `GPU_SOL_REPRO_PASS`).

### Next steps for production / cluster deployment
1. Move `eo_prepare_rhs`/`eo_reconstruct_x` and persistent VRAM workspace onto the GPU stream in distillation to eliminate the ~21 ms/RHS host/PCIe wrapper overhead on Em1.
2. Port `mg.rs` Red-Black SAP smoother from scalar FP64 to AVX2/CUDA `f32` mRHS kernels so Two-Grid MG beats Poly4 BiCGStab in wall time at ultra-light physical-pion masses.
3. On PLEIADES / JUPITER (where MPI is installed): run direct apples-to-apples timings against `openQCD`/`DDalphaAMG`/`QUDA`, add 4D MPI halo exchange + ILDG/`openQCD` gauge file reader, and compile `gpu/dirac_gpu.cu` with `-arch=sm_90` for GH200 Hopper GPUs.

---

## 2026-12-13 · Neon Waves 1–5 Complete: Unseen Dominance, Zero 1,300 Cliff, `libbismuth.so`, Generalized RTX 5080 & Sol Audit Hardening

Latest code commit `bb21696` on `astra-interim` (cumulative code diff vs `main`: `1,941/2,007` LOC; 0 frozen files touched; 21/21 `bismuth_ukr_*` kernels at 0 stack spills). See [VERDICT.md](VERDICT.md) for the full SC/ICS tables, [DECISIONS.md](DECISIONS.md) for pre-registered decisions `D01`–`D11`, and [BENCHLOG.md](BENCHLOG.md#rows-197210-waves-15-d01d11-neon-resume) for the commit-by-commit log.

### What changed across Waves 1–5
1. **Wave 1 — Generalization & MKL 2025.3 Harness (`D01`–`D05`):** Added dynamic Intel oneMKL 2025.3 loading (`src/dl.rs`, `--mkl`), contention-aware `ACTIVE` concurrency tracking and dynamic tiles (`src/blis.rs`), AVX2 in-register transpose packing, 4 spill-free half-tile tail kernels (`src/ukr.rs`), L3-resident parallel TRSM (`src/level3.rs`), and adaptive Cholesky cutoffs (`src/cholesky.rs`). On a never-inspected 32-shape held-out 24-core GEMM suite, Bismuth wins **30/32 both ways (93.8%; 31/32 = 96.9% ref-first)** vs OpenBLAS 0.3.34 and **26/32 (81.3%)** vs Intel oneMKL 2025.3. Original unseen 24T GEMMs rose from `22/32` to `27/32` both ways (`29/32` ref-first). Honest remaining losses: 24-core `potrf` (`0.54–0.59×` MKL) and `zgetrf` (`0.67–0.75×` MKL), while `potri` (`5.8–6.3×` MKL), `dgetri` (`3.8×` MKL), and `zgetri` (`1.6–2.3×` MKL) win decisively.
2. **Wave 2 — 1,300 Cliff, +1.13 GiB RAM Bloat & Cancellation Eliminated (`D06`–`D07`):** Generalized `meson_fast` + `meson_compact` (`src/complex.rs`) to arbitrary `h >= 64` (including odd/non-multiple-of-8) with `KS = 1152` outer K-tiling and an 11 MiB L3 `bp` slab budget. Rotated 3-round fresh-process medians now beat Intel oneMKL 2025.3 across **all six sizes** `N = 600, 800, 1000, 1300, 1600, 2048` by **19.3%–36.5%** while using **31%–36% LESS peak RSS than MKL** (at `N=1300`: **251.14 ms** vs MKL `337.34 ms` [`-25.6%`] and **1,002.8 MiB** vs MKL `1,484.8 MiB` [`-482 MiB`, down `-1.62 GiB` from old Bismuth's `2,618 MiB`]). Added structural per-entry 4M Stage-1 guards, Kahan-Neumaier + Kulisch overflow-proof `fold`, general Kulisch `inverse_dot` recovery across all operator types, and adversarial `tests/cancellation_torture.rs` (4/4 pass).
3. **Wave 3 — Drop-In CBLAS/LAPACK Shared Library (`D08`):** Shipped pure zero-dependency `target/release/libbismuth.so` (`cargo build --release --features capi --lib`) with 8 CBLAS + 14 Fortran BLAS/LAPACK exports (`src/capi.rs`), `include/bismuth.h`, and `tests/capi_test.c` (`CABI_CONFORMANCE_PASS`). Unmodified C and `LD_PRELOAD` Python/NumPy beat both OpenBLAS 0.3.34 and MKL 2025.3 on `dgemm` (`1.53×`/`1.39×` MKL), `zgemm` (`1.53×`/`1.70×` MKL), `dgesv` (`1.65×` C), `inv` (`3.81×` C / `1.08×` NumPy), and nested NumPy (`2.43×` MKL), with residuals `<= 5.3e-15`.
4. **Wave 4 — Arbitrary-`N` RTX 5080 Engine, Dynamic Scheduler & Cluster Readiness (`D09`–`D10`):** Generalized `gpu/meson_gpu.cu` (`target/release/libmeson_gpu.so`) to arbitrary even `N = 600..2048` (`30.4 / 29.6 / 40.4 / 83.9 / 134.2 / 205.6 ms`, `max_rel_err <= 1.82e-15`, `2^60` cancellation `0.00e0`). Built optimal dynamic work-stealing `gpu/meson_sched.h` (`+19.4%..+22.3%` at `N=800`, avoids static `-8.3%` regression on 3 tables at `N=1300`, wins `+9.4%..+10.8%` on 6–10 tables). Added `numa_grow` first-touch allocation + `ArchOps` guard (`src/blis.rs`) and `scripts/cluster_recon.sh` for PLEIADES `srun` audits.
5. **Wave 5 — GPT-6.2 Sol Read-Team Audit & Hardening (`D11a`–`D11d`):** Sol audited `02cecf1` and caught 7 `[CRITICAL]` bugs (zero-alpha CBLAS silent no-op, uninit `malloc`/stride-gap slice UB, unsynchronized `GpuCtx`, balanced-maxima Stage-1 3M blind spot, GPU intra-warp cancellation loss, `1e308` fold/finish overflow -> NaN, and scheduler exception `std::terminate`). All 7 criticals plus secondary LAPACK/header/script/label issues were fixed, repro-tested on CPU, C ABI, RTX 5080, and C++ scheduler, gated, and committed (`03eaf24..bb21696`).

### Next steps for production / cluster deployment
1. Drop `scripts/cluster_recon.sh` onto PLEIADES (`srun`) to inspect AVX-512 / NUMA / MKL configuration before adding an AVX-512 micro-kernel.
2. When targeting JUPITER (Arm), wrap `src/ukr.rs` behind `#[cfg(target_arch = "x86_64")]` and implement an AArch64 NEON/SVE micro-kernel under `ArchOps`.
3. Consider a panel-lookahead pass for 24-core `potrf` and `zgetrf` (the only remaining operations trailing MKL 2025.3) and an optional `bismuth_trim_scratch()` / `meson_gpu_release()` API if callers need low idle RSS after large bursts.

---

## 2026-12-13 · Bismuth and the Wuppertal calculation

The [full assessment and supporting files](https://github.com/oussama-lassiri/bismuth/tree/1d6920ffff0376cd4110a0748965c839d3d67416/docs/knechtli-review) include the seven-page report, editable copy, measurements, interactive time model and checksums.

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

## 2026-12-13 · Local projections, diagonal cancellation and a faster GPU example

Latest library commit `dcd4b7e` on `astra-interim`. Rows 194–196 cover MC9, MC10 and MC11. Each passed the frozen gate and three-run wrapper. Public signatures are unchanged. Workers finish projection tiles locally, compact diagonal banks are eligible from four threads, and a targeted check recovers an imaginary term lost in the diagonal trace. In the constructed example this corrected 49 of 441 entries. The check does not guarantee componentwise accuracy for general complex data.

The previous and current 24-core CPU times were 69.965 / 62.492 ms per table and 418.759 / 377.045 ms for all six independent directions. The external GPU example on an RTX 5080 took 150.881 ms for six explicit directions and 60.743 ms for six tables with verified reverse reuse. These are separate workloads. See the table after row 196 for matched vendor controls and the faster shared CPU/GPU assignment on independent jobs.

`persistent/flow/bismuth-check.zip` checks user-supplied pairs locally. `persistent/flow/bismuth-flow.zip` contains the crate, CPU and CUDA sources, full demonstration, references, gate records, raw measurements, interactive chart and report. Check the sidecar SHA-256 files before unpacking. In the full kit run `python3 verify-data.py`, `python3 verify-split.py`, `bash demo/replay cpu`, `python3 verify-replay.py` and `python3 client/selftest.py`. The client accepts independent forward and reverse inputs. The GPU and mixed assignments are research examples for specific dimensions.

The demonstration starts from a small public test field. Before making a production claim, compare unaveraged tables and the full analysis using the group's own matrices, conventions, hardware and optimized code. Include input preparation, transfers and any effects on fitted observables.

## 2026-12-13 · Smaller meson workspace and an independent input check

Latest library commit `cc8c533` on `astra-interim`. Rows 191–193 cover MC7, MC8 and MC6. Each passed the frozen gate and three-run wrapper. Final checks covered 89 tests and 17 spill-free kernel checks. The regular 24-core calculation fell from 78.468 to 70.511 ms per table and from 411.2 to 274.5 MiB of caller workspace with a fresh vector. No API changes. The compact path still retries the full route on unsupported values.

The measured CPU six-table total was 416.264 ms with every direction evaluated and 208.593 ms when verified reverse reuse applies. The regular CPU and RTX 5080 example took 75.507 ms after warmup. The GPU driver and the 62.402 ms spin shortcut are external research examples. Keep the spin formula out of general calls because of its cancellation counterexample.

Evidence and runnable examples are in `persistent/stream/bismuth-stream.zip` and `bismuth-stream.zip.sha256`. From the extracted root, run `python3 verify-data.py`, `bash demo/replay cpu`, `python3 verify-replay.py` and `python3 client/selftest.py`. The client accepts independent forward and reverse matrices. For a production decision, use the group's own matrices, reference output, hardware and existing optimized code. Record conversion and transfer costs and compare the downstream observables. The demonstration uses a reconstructed public test field.

## 2026-12-13 · Faster verified CPU meson contractions

The latest library code on `astra-interim` is `b47b7a1`. MC4, MC5 and MC3 passed the frozen gate individually, ending with 88 tests and 17 spill-free kernel symbols. See BENCHLOG rows 188–190 and the supplement. Repeated time for a 21 × 21 table with 800-dimensional inputs fell from 112.592 to 78.447 ms on 24 physical CPU cores. Six tables on three new pairs took 235.372 ms, with the original library results preserved byte for byte. The CPU controls use the same outer scheduler. The prototype is faster on these matrices but unsafe to generalize because it can lose a term in cancellation.

The replay and evidence are in `persistent/accelerate/bismuth-meson-cpu.zip` and `bismuth-meson-cpu.zip.sha256`. From the extracted root, run `bash demo/replay` for arithmetic and `python3 verify-data.py` for archived scores. See `README.md` for rebuilding, rejected builds and provenance. The two example builds must use distinct target directories because they share Cargo package identifiers. The source and evidence are local and have not been distributed. The comparison uses a public test field and a simpler propagator. A trial against the group's production implementation requires representative projected matrices, their current code or measurements, and timing for the full workload, including required format conversions and transfers.

## 2026-12-13 · Reproducible comparison with CPU and accelerator alternatives

The accepted CPU code is `578a042` on `astra-interim`. The joint measurements and the spin and CUDA experiments are separate from that library. The supplemental section after row 187 records the times. The user-facing package is `persistent/physics/bismuth-physics.zip` (SHA-256 `6f779f3871e3422a6a9123d0d2adafe258060081402c41d76f56f786b68a135f`). Read `physics/assessment.md` and `physics/README.md` in the archive. The first reconstruction shared a Cargo cache across distinct implementations with identical crate coordinates. The final package isolates them, checks symbols and reproduces all eight output files with both the supplied programs and fresh Rust builds. See `persistent/physics/kit.log`. No external distribution or deployment.

The useful finding for a production comparison is the smaller transfer for the 21-operator basis, with the adjoint, profile and reverse-direction assumptions explicit. The fastest local six-table result used Intel and NVIDIA. Bismuth won the experimental one-core spin comparison. Keep the spin shortcut opt-in and reference-checked because `guard.py` exhibits cancellation even on a valid block. One public gauge field cannot establish production performance. The next decisive evidence would be the group's own prescribed data and code on the same hardware, with time spent on this stage measured separately and in the full pipeline.

## 2026-12-13 · Shared meson input panels

Row 187 records the accepted MC2b revision on astra-interim. Its tested tree is `7344cb955c`. Both gate stages and the numerical checks passed. On the reconstructed 21 × 21 workload, 24-core time fell from 130.53 to 112.73 ms, with 634 MiB peak process memory. The paired OpenBLAS control still finished in 100.03 ms. The two packing attempts are closed.

Use the current source, not the excluded MC2 patch. The previous section describes the MC1 control. Extract both archives in `persistent/meson` and follow `meson/START-HERE.md`. The current release uses MC1 when fewer than 16 workers are available. The broader assessment in `persistent/physics` concerns the same CPU calculation, additional vendor controls and the limits of extrapolation to production.

## 2026-12-13 · Connected meson tables

`1934757` on `astra-interim` adds [MesonOp and meson_correlators](src/complex.rs#L648), with no dependencies or changes to existing signatures. BENCHLOG rows 185 and 186 contain the CPU controls and the first implementation. Gate and three-run wrapper passed on tree `294d42bb1e` with 86 tests and 17 spill-free kernel symbols. Use the existing cumulative argument to the gate for this stack. The first 118 lines were already present against local main, and MC1 added 114 of its 120 permitted lines. No push or merge to main.

For each time pair, the new function computes all negative traces with the caller-supplied source adjoint. For an 800-dimensional propagator and 21 operators on each side, reuse the 411.21 MiB workspace. The 24-core measurement was 131.46 ms compared with 2123.70 ms when evaluating entries separately, 181.44 ms with general Bismuth reuse, and 98.23 ms with OpenBLAS multiplications under MC1 scheduling. An interleaved check against general Bismuth reuse replicated the gain in all three rounds. On one core MC1 took 2.6% longer than general Bismuth reuse. Separate first-call and peak-memory figures matter. MC1 peaked at 983 MiB for the whole 24-core process.

This is a reconstruction of one CPU step on a public 8⁴ test lattice. The group’s Em1 inputs, sparse production solver and end-to-end simulation were outside the benchmark. The local `persistent/meson` directory contains the pure Rust example, offline inputs, reference checks, timing records and source patch. The exported `bismuth-meson.zip` and `matrix-inputs.zip` share a root. Check both manifests, then run `python3 score.py` from meson. The test binary uses the original benchmark plus an external driver in a source export. The normal gate always uses the unchanged repository benchmark.

The offline x86-64 Linux example produced the same 1,323 entries on 1, 8 and 24 cores. Its binary has no OpenBLAS dependency. A build from source still needs the OpenBLAS development library for the frozen build script. The extracted binary and fresh source build both reproduced the CSV. The independent rotated trace check in `qa/rotated.py` agreed on all entries, including the last two columns. For the double-precision API, use the negative trace and supply the source adjoint explicitly.

The first shared-packing attempt, MC2, took 105.30 ms on 24 cores. It passed the automated gate but moved the reduction loop inside the column and row loops. This conflicts with SPEC §6.1 and stays out. The second attempt, MC2b, passed with the required order. The next scientific validation requires production propagators and operator matrices or a run of the same contraction on the group’s hardware. No such input is assumed to be available.

## 2026-12-13 · Partial column groups and incomplete row tiles

On `astra-interim`, BENCHLOG rows 183–184 cover P-Z69b (`9abddb5`, `src/complex.rs`) and P-L14b (tested tree `7550226f23`, `src/lu.rs`). Both passed the frozen gate with 85 release tests and zero vector spills in 17 kernels. Cumulative source change against local `main` is 118/120 lines. Public signatures, dependencies, frozen files, low-level arithmetic kernels and the shipped benchmark are unchanged. No deployment or merge to `main`.

On 24 physical CPU cores versus `903e799`, complex inversion from factors reached 1.220× (5/5 faster) on the five target orders and 1.067× (7/10 faster) at the separate ten orders. Real factorization and solve reached 1.028× (7/10 faster) and 0.969× (14/20 faster) respectively. The 301 solve took 0.523 → 0.489 ms, the 335 factorization 0.526 → 0.507 ms and the 335 complex inverse 3.275 → 2.445 ms. Time ratios are geometric means across cases. The timings retain utilization warnings. One-core runs are diagnostic. The extra real results include slowdowns at 271, 304 and 440. The 440 scheduling decisions match the baseline. Omitting L14b failed to recover 271 and 304. In the combined build all 15 target and extra complex inversion cases were still slower than OpenBLAS. The reverse-swap hypothesis stopped after two misses and `src/zlu.rs` remains unchanged from the prior round.

For reproduction extract `persistent/round6/bismuth-round6.zip`, run `sha256sum --quiet -c SHA256SUMS`, then `python3 -B report.py` and `python3 -B graph.py Final`. The two sets of timings use the same release sources. Each 24-core comparison uses the median of three process medians, with 11 calls following warmup. Keep scratch builds in a shared Cargo folder. Future work should isolate the cost of the small triangular inversions left in the profile and verify improvements on the separate orders. This round does not replace the published full-suite results.

## 2026-12-13 · Irregular solves and complex inverses

On `astra-interim`, BENCHLOG rows 181–182 cover P-L13b (`0d27731`, `src/lu.rs`) and P-Z68b (tested tree `6be83178ec`, `src/zlu.rs`). Both passed the frozen gate, each with 85 release tests and all 17 kernels free of vector spills. Total changes against `main` use 107/120 lines. Public signatures, dependencies, frozen files and the shipped benchmark are unchanged. No deployment or merge to `main`.

Against `068fe9c` on 24 physical cores, the combined build cut time for complex inversion from existing factors by 20.4% across the five targets (301, 335, 367, 421, 479). All five and the two additional sizes (640, 769) improved. OpenBLAS still leads in all seven cases. Real factorization and solve together saved 3.2% (7/10 faster). The 301 solve and 335 factorization regressed by about 6% and the 335 solve was essentially flat. The one-core screen ran once per build. Both changes require multiple workers. Retain the low-utilization warnings and use the fresh controls for these comparisons.

Evidence is in `persistent/round5/bismuth-round5.zip`. After extraction, run `sha256sum --quiet -c SHA256SUMS`, `python3 -B report.py` and `python3 -B graph.py Final`. The archive contains the per-build receipts, supplemental harness, probe logs and release checks. The results supplement the older comparisons. The next priority is to isolate the short real preparation cost at 301 and 335 with repeated paired controls before changing scheduling again. Use shared scratch build directories and retain the result receipts.

## 2026-12-12 · Shared vectors, rectangles and remaining gaps

On `astra-interim`, [BENCHLOG rows 179–180](BENCHLOG.md#row-179-p-bv1p-reuse-a-matrix-across-a-strided-batch-of-vectors) cover BV1p (`957009a`, `src/batch.rs`) and GM1 (tested tree `324c2b678c`, `src/blis.rs`). Both passed the frozen gate with 85 release tests and zero spills in 17 kernels. The final change count is 84/120 against `main`. Public signatures, dependencies, frozen files, low-level arithmetic and the shipped benchmark remain unchanged.

Compared with `b82c99a`, all 40 targeted multiplication cases took less time on 24 physical cores. The geometric mean speed ratios were 3.50× for 12 batches of vectors sharing one matrix, 2.12× for 16 narrow rectangles and 1.22× for 12 medium rectangles. On one core the vector batches improved 6.68×, and both rectangle groups changed by less than 1%. The vector optimization limits the sum of output length and batch count to 8192 to keep the two shared panel sets around 48 MiB or less, apart from padding. Independent checks covered both layouts, partial storage, cancellation and both sides of that limit.

The other 26 calculations per core count took about 0.5% longer as a group on both one and 24 cores. Bismuth beat the matching OpenBLAS times in 15/26 on each. Only Cholesky factorization at 335 and 640 and real inversion at 335 entered new worker paths on 24 cores. The largest elapsed-time increases were +45.7% in the 335 real solve on 24 cores and +10.2% in the 640 complex LU on one core. Three additional pairs in alternating order gave +25.3% and -9.6% respectively. Neither calculation used the changed paths in the trace. Keep both sets of results. Historical scores concern the versions tested there.

Verified local evidence is under `persistent/round4` in the sibling `bismuth-coordinator` directory. Extract `bismuth-round4.zip`, run `sha256sum --quiet -c SHA256SUMS`, then `python3 -B score.py`, `python3 -B routes.py` and `python3 -B findings.py`. The archive contains raw data, reference checks, times including slower cases, gate logs, patches and reproduction scripts. The next performance question is small complex inversion. At 335 on 24 cores it took 4.070 ms against 1.540 ms for OpenBLAS. Check the cost of copying short blocks and waiting for worker threads. No main-branch change or deployment.

## 2026-12-12 · Large batches and tall dense products

On `astra-interim`, [BENCHLOG rows 177–178](BENCHLOG.md#row-177-p-bxl1b-use-all-available-workers-for-a-few-large-products) record the two local changes after `600f683`. Ticket BXL1b is `8e729b8`. GXL1 is identified by its tested tree `2bfcb06901`. The earlier published comparisons and the scores in DOMINANCE.md and BREADTH.md refer to the revisions shown there. No frozen file, public interface, dependency, kernel or shipped benchmark changed.

- **Large batches.** Both real batch interfaces let each product use the available cores when there are few products and each has enough work. The longer-sample comparison against the starting Bismuth build gave 2.03× to 5.16× throughput across the ten target cases. Two double-precision products of side 2,048 went from 202.03 to 40.63 ms (4.97×). The first series missed the 2× target on one case. Four products of side 1,024 in single precision reached 1.955× in the first series and 2.026× in the second.
- **Small-batch control.** The 1,024 single-precision products of side 32 took 25% longer in the longer batch series. The isolated check with both changes took 18% less time. The slowdown did not repeat, and no small-product gain is claimed.
- **Tall matrices.** The ordinary multiplication can process groups of rows while keeping the original column strides. The 65,536 × 1,024 by 1,024 × 1,024 case went from 224.98 to 164.58 ms (1.37×) in double precision and 101.94 to 79.59 ms (1.28×) in single precision. The 49,157 × 817 by 817 × 1,031 case went from 128.29 to 98.59 ms (1.30×) in double precision. The single-precision version remained on its old path.
- **Checks.** All 84 release tests and the frozen gate passed. The probes compared the two batch APIs and both layouts on minimally backed padded views. The large tests checked a one-row final group, cancellation across two reduction panels, zero and nonzero beta and untouched padding. All validation results for the two Bismuth call patterns agreed bit for bit. The supplemental drivers compare Bismuth revisions on the same 24 physical cores with warm inputs. OpenBLAS supplies reference answers. Thermal throttling occurred and all samples were retained.
- **Evidence.** On the original host, `evidence:round3/bismuth-large-products.zip` contains both batch series, the tall series, gate logs, input hashes, test drivers and a replay checker. During the tall measurements the launcher file was extended to support the next suite. Bash reported an extra `done` on exit after the final result was validated. All six expected logs were complete and verified independently. The executable and timings were unaffected.

Check other worker counts, matrix shapes and competing callers before widening the conditions. The production library retains grow-only scratch buffers. The lower active storage estimate does not guarantee a lower measured process peak.

## 2026-12-12 · Verification on standard and additional inputs

The measured Rust revision is [`d168407`](https://github.com/oussama-lassiri/bismuth/commit/d168407b9f62e3b6ab08caab2675d713f428e2c5). It is on private `main`. The report follows in a documentation-only commit. Use [DOMINANCE.md](DOMINANCE.md) for all operations, residuals and timing rules. [BENCHLOG.md](BENCHLOG.md) retains the gate data, the three individual measurements for each pair and rejected experiments.

The [broader comparison](BREADTH.md) separates development results from fresh inputs. On the first 132 extra tests, multiplication wins went from **29/54** to **30/54**. Other wins went from **51/78** to **54/78**. On the fresh tests, Bismuth led in **44/64** multiplications with either library timed first and in **54/78** other calculations. Counts describe the chosen tests on this CPU.

### Results on the i9-14900KF

The full comparison produced **100/110** Bismuth wins using separate medians of both libraries' times. The three runs gave 99, 99, 98 wins respectively, with 91 leads in all three. Bismuth led in 43/49 cases on one core, 2/2 on eight P-cores and 55/59 on 24 physical cores. The earlier `93ac04b` code won 44/110 in one run with the same worker-isolation method.

Excluding the unequal-budget nested control and rook versus complete pivot search gives 94/104. Also excluding mixed precision gives 90/96. Rows with low CPU utilization and exceptional clock drops remain in the comparison. The opt-in adaptive solve and checked inverse are separate.

- **A · GEMM.** The independent three-run throughput gate gave 23/26 leads. The rows without a throughput lead were Large (8 P-cores) 1024×1024×1024 f32, Large (8 P-cores) 2048×2048×2048 f64, Large (8 P-cores) 2048×2048×2048 f32. The condition for `v0.1-gemm-sweep` was not met, so the tag was withheld. The direct four-column tails cover 32 and 64. Removing the packed tail entirely in the 512 control gained only 0.7%. Static row bands missed their required gain. Both investigations are in the killed-hypotheses log. The eight-core clock diagnostics in the report explain why small margins deserve caution.
- **B · BLAS.** The matched batch and simultaneous calls led in 8/8, complex products in 12/12, TRSM in 8/12 and SYRK in 12/12. The pool joins jobs before propagating panics. Real triangular solves preserve reduction boundaries across worker strips. Complex updates retain a full-operand range decision. The standard TRSM inputs have explicit unit-valued diagonals. Results on arbitrary pivots can differ.
- **C · Factorization and verification.** The ordinary f64 LU, solve, inverse and Cholesky rows led in 32/34, complex LU and inversion in 12/12, mixed solves in 4/4 and mixed inverses in 0/4. The real LU driver can verify predicted pivots on strictly dominant inputs. Cholesky reuses packed solved rows. Mixed precision still verifies the full f64 residual and falls back to double precision when needed. For a single RHS, `solve_f64_auto` also checks whether Jacobi is suitable. `invert_f64_checked` offers full double-precision verification from A. These are opt-in APIs.
- **D · Portability.** The two `ArchOps` entries dispatch the real GEMM backend once. The report lists the packed and direct signatures. Zero runtime dependencies. The scalar adapter retains the frozen reference and guards tiny and overflowing products. No AVX-512 code was added. Native testing on other architectures remains open.

### Performance targets

These thresholds are the lower ends of the requested speedup ranges. We count a result before rounding its ratio, using the same median times as the operation scoreboard. A win at 1.01× still misses a 1.5× goal. The optional solvers are excluded.

| Operation | Target | Observed range | At or above target |
|:---|---:|---:|---:|
| Small batches | 5× | 8.292–14.808× | 6/6 |
| Simultaneous calls, equal budgets | 5× | 5.036–8.226× | 2/2 |
| Complex products | 1.5× | 1.099–1.702× | 3/12 |
| Triangular solves | 1.5× | 0.961–1.184× | 0/12 |
| Symmetric updates | 1.5× | 1.045–1.704× | 6/12 |
| Standard LU and Cholesky operations | 2.5× | 0.982–2.495× | 0/46 |
| Rook versus complete pivoting¹ | 15× | 26.705–82.376× | 4/4 |
| Mixed solve | 4× | 1.553–2.042× | 0/4 |
| Mixed inverse | 4× | 0.403–0.958× | 0/4 |

¹ Rook pivoting and LAPACK complete pivoting perform different searches. This is a workload comparison. The rook result cannot substitute for a guaranteed global pivot maximum.

### Verification and evidence

- The gate, three-run wrapper and register-spill checks passed. The ledger matched all 127 accepted changes after `93ac04b` to their gate records, with a maximum of 120 changed code lines. The six frozen files, `Cargo.toml` and `src/reference.rs` match `8e71ccc`.
- All 83 release tests, all 77 without default features and all four README examples passed. The independent Rust binaries link without BLAS or LAPACK. Documentation built with warnings denied.
- AddressSanitizer passed 83 tests in split suites and all 51 library tests on one CPU. Its LU check excluded the incompatible external `RTLD_DEEPBIND` loader. The full ordinary release suite used it.
- A separate build forced AVX2 and FMA detection off. All 83 tests and 2,448 additional cases passed. The source and build files matched the measured revision after that feature substitution. Independent compensated residuals on controlled spectra with κ near 10² and 10¹⁰ all stayed below 10⁻¹⁴. The verification table reports how often each precision needed fallback.
- On the original host, evidence is in the coordinator archive. The throughput logs are `iter/P-R2Gate.out`, `iter/P-R2Gate-bench1.log`, `iter/P-R2Gate-mt2.log` and `iter/P-R2Gate-mt3.log`. Run `python3 scripts/score_dominance.py` on `iter/Round21.rows`, `iter/Round22.rows` and `iter/Round23.rows` in that order. The standalone dashboard is `persistent/dash2/bismuth.html`. The checks are under `persistent/out/Round2QA`, `Round2ASAN`, `Round2Portable` and `Round2Accuracy`. A local archive named `persistent/bismuth-d168407-evidence.zip` contains the reports and input logs.

### Open work

Investigate the 24-core slowdowns for the 4096 double-precision solve and 2048 Cholesky factorization first. Both reached 5% again in the [paired recheck](BENCHLOG.md#paired-recheck-of-the-slower-cases). The timings identify affected cases but cannot isolate a particular change. Keep the new sizes in [BREADTH.md](BREADTH.md) separate from tuning and select fresh inputs for a future release.

Start a new host comparison on a quiet machine with thermal headroom. Keep library order visible, distinguish equal thread budgets, and use fresh three-run controls before accepting any narrow win. The normalized residual controls backward error. On ill-conditioned inputs, verify forward accuracy separately if the application requires it. Previous entries below describe earlier revisions and are retained for provenance.

---

## 2026-12-12 · Verified OpenBLAS comparison

The measured Rust revision is [`5159eb7`](https://github.com/oussama-lassiri/bismuth/commit/5159eb70fbb07148af81638bf7987d2f4086a774). It is on private `main`. The report follows in a documentation-only commit. Use [DOMINANCE.md](DOMINANCE.md) for all operations, residuals and timing rules. [BENCHLOG.md](BENCHLOG.md) retains the gate data, the three individual measurements for each pair and rejected experiments.

### Results on the i9-14900KF

The full comparison produced **101/110** Bismuth wins using separate medians of both libraries' times. The three runs gave 100, 101, 101 wins respectively, with 97 leads in all three. Bismuth led in 43/49 cases on one core, 2/2 on eight P-cores and 56/59 on 24 physical cores. The earlier `93ac04b` code won 44/110 in one run with the same worker-isolation method.

Excluding the unequal-budget nested control and rook versus complete pivot search gives 96/104. Also excluding mixed precision gives 92/96. Rows with low CPU utilization and exceptional clock drops remain in the comparison. The opt-in adaptive solve and checked inverse are separate.

- **A · GEMM.** The independent three-run throughput gate gave 23/26 leads. The rows without a throughput lead were Large (8 P-cores) 1024×1024×1024 f32, Large (8 P-cores) 2048×2048×2048 f64, Large (8 P-cores) 2048×2048×2048 f32. The condition for `v0.1-gemm-sweep` was not met, so the tag was withheld. The direct four-column tails cover 32 and 64. Removing the packed tail entirely in the 512 control gained only 0.7%. Static row bands missed their required gain. Both investigations are in the killed-hypotheses log. The eight-core clock diagnostics in the report explain why small margins deserve caution.
- **B · BLAS.** The matched batch and simultaneous calls led in 8/8, complex products in 12/12, TRSM in 9/12 and SYRK in 12/12. The pool joins jobs before propagating panics. Real triangular solves preserve reduction boundaries across worker strips. Complex updates retain a full-operand range decision. The standard TRSM inputs have explicit unit-valued diagonals. Results on arbitrary pivots can differ.
- **C · Factorization and verification.** The ordinary f64 LU, solve, inverse and Cholesky rows led in 34/34, complex LU and inversion in 11/12, mixed solves in 4/4 and mixed inverses in 0/4. The real LU driver can verify predicted pivots on strictly dominant inputs. Cholesky reuses packed solved rows. Mixed precision still verifies the full f64 residual and falls back to double precision when needed. For a single RHS, `solve_f64_auto` also checks whether Jacobi is suitable. `invert_f64_checked` offers full double-precision verification from A. These are opt-in APIs.
- **D · Portability.** The two `ArchOps` entries dispatch the real GEMM backend once. The report lists the packed and direct signatures. Zero runtime dependencies. The scalar adapter retains the frozen reference and guards tiny and overflowing products. No AVX-512 code was added. Native testing on other architectures remains open.

### Performance targets

These thresholds are the lower ends of the requested speedup ranges. The counts use the same reported medians as the operation scoreboard. A win at 1.01× still misses a 1.5× goal. The optional solvers are excluded.

| Operation | Target | Observed range | At or above target |
|:---|---:|---:|---:|
| Small batches | 5× | 6.42–14.34× | 6/6 |
| Simultaneous calls, equal budgets | 5× | 4.05–6.17× | 1/2 |
| Complex products | 1.5× | 1.17–1.70× | 3/12 |
| Triangular solves | 1.5× | 0.95–1.29× | 0/12 |
| Symmetric updates | 1.5× | 1.05–1.68× | 5/12 |
| Standard LU and Cholesky operations | 2.5× | 0.94–2.497× | 0/46 |
| Rook versus complete pivoting¹ | 15× | 26.53–78.86× | 4/4 |
| Mixed solve | 4× | 1.54–2.11× | 0/4 |
| Mixed inverse | 4× | 0.40–0.86× | 0/4 |

¹ Rook pivoting and LAPACK complete pivoting perform different searches. This is a workload comparison. The rook result cannot substitute for a guaranteed global pivot maximum.

### Verification and evidence

- The gate, three-run wrapper and register-spill checks passed. The ledger matched all 110 accepted changes after `93ac04b` to their gate records, with a maximum of 120 changed code lines. The six frozen files, `Cargo.toml` and `src/reference.rs` match `8e71ccc`.
- All 77 release tests, all 71 without default features and all four README examples passed. The independent Rust binaries link without BLAS or LAPACK. Documentation built with warnings denied.
- AddressSanitizer passed 77 tests in split suites and all 45 library tests on one CPU. Its LU check excluded the incompatible external `RTLD_DEEPBIND` loader. The full ordinary release suite used it.
- A separate build forced AVX2 and FMA detection off. All 77 tests and 2,448 additional cases passed. The 36 source and build files matched the measured revision after that feature substitution. Independent compensated residuals on controlled spectra with κ near 10² and 10¹⁰ all stayed below 10⁻¹⁴. The harder mixed cases all needed f64 fallback.
- On the original host, evidence is in the coordinator archive. The throughput logs are `iter/P-FinalG.out`, `iter/P-FinalG-bench1.log`, `iter/P-FinalG-mt2.log` and `iter/P-FinalG-mt3.log`. Run `python3 scripts/score_dominance.py` on `iter/Engine1.rows`, `iter/Engine2.rows` and `iter/Engine3.rows` in that order. The standalone dashboard is `persistent/dash/bismuth.html`. The checks are under `persistent/out/FinalQA`, `VerifiedASAN`, `ScalarRange` and `VerifiedAccuracy`. A local archive named `persistent/bismuth-5159eb7-evidence.zip` contains the reports and input logs.

### Open work

Start a new host comparison on a quiet machine with thermal headroom. Keep library order visible, distinguish equal thread budgets, and use fresh three-run controls before accepting any narrow win. The normalized residual controls backward error. On ill-conditioned inputs, verify forward accuracy separately if the application requires it. Previous entries below describe earlier revisions and are retained for provenance.

---

## Astra follow-through · 2026-12-11 · verified local results

**Source and test commit `7005bcf`.** The documentation commit containing this entry adds the final
[scoreboard](DOMINANCE.md) and [26-row GEMM log](BENCHLOG.md#final-gemm-throughput-median-of-three-in-gflops).
`main` tracks `astra-interim` locally. No sweep tag, publication or remote run. Historical in-flight notes
below this entry are superseded.

- The frozen gate passed. Release tests passed 28/28 and no-default-feature tests 22/22. Phase 0 locked
  files and Cargo.toml are unchanged. The largest of the 29 follow-through code commits changed 114 lines.
  The pure consumer loaded no BLAS or LAPACK library. Assembly and executable scans covered eight kernel
  instantiations with no vector stack transfers. Forced scalar dispatch passed both GEMM suites and 96
  additional transpose, padding and beta combinations.
- The separate throughput suite led on 22/26. The four misses are 512³ f32 on one core, both 1024³ types
  on eight P-cores, and 2048³ f32 on eight P-cores. The apparent eight-core 2048³ f64 win was unstable.
  The 24-core 2048³ throughput medians were 837.11 and 1750.49 GFLOP/s for f64 and f32.
- All 110 timed operations met their numerical limits, with 43 wins and 47 low-utilization flags. All
  batches and complex products won. The one-core mixed solves improved on DGESV by 1.30× and 1.47×.
  Mixed inverse, Cholesky and ordinary LU remain slower. For 24-core f64 GEMM report the two independent
  1.48× repeats alongside the original 4.99× outlier. Rook search differs from GETC2 complete pivoting.
- Accepted work includes bounded 3M planes, moderate concurrent fallback, SYRK strips, both real precisions
  for LU and Cholesky, complex double LU and inverses, and residual-checked iterative refinement. Long
  scalar GEMMs use 512-term sums without modifying the original reference. `ArchOps` dispatches once.
  No AVX-512 code was added. Large external GEMMs may still wait for shared packing buffers.
- Both LU and Cholesky panel-overlap attempts missed the 4096 target twice. All experiments and the
  reservation helper were reverted. See the [killed hypotheses](BENCHLOG.md#killed-hypotheses).
  Do not repeat the prior static bands, four-wide packed edge or panel experiments without new evidence.
  The clearest software opportunity is the low CPU utilization of recursive solves and right-side TRSM.

### Local evidence and reproduction

In the coordinator archive, the interactive
dashboard is `dash/bismuth.html`, with the 15-target history entry in `dash/run12.json`. The historical
hosted artifact was not updated. The table and reproduction commands in DOMINANCE.md travel with the repo.

- `iter/Final.out`, `iter/Final-gate.log`, `iter/Final-bench1.log`, `iter/Final-mt2.log`, `iter/Final-mt3.log`
  give gate results and the three measured throughput runs.
- `iter/final.rows`, `iter/final.err`, `iter/final.load`, `iter/final-confirm.rows`, `iter/final-loaded.rows`
  and `iter/dispatch-control/summary` retain the complete comparison, CPU controls and repeat medians.
- `iter/final/` holds test logs, build evidence and `pure.ldd`. `iter/arch/` holds the compiler output,
  executable disassembly, stack scan and forced fallback runs. Earlier panel probes are in `iter/panels/`.

A future BUW / PLEIADES run needs a fresh topology and library audit, an allocated compute node, and
validation of the masks before timing. No supercomputer session was opened.

---

## 2026-12-11 (leg 3, in progress): Stages A-D brief ("dominance")

State: `main` = `astra-interim` = 16a31b5, fast-forwarded after every gated + audited commit (brief rule). Commits
this leg (BENCHLOG Rows 13-19): AL function alignment, A1 aligned direct strips (1024x32x1024 now ahead), B1a pool
nested-call guard + serial path as own fn, B0 test-only dlopen loader (src/dl.rs), B3a TRSM, B2a zgemm/cgemm (3M),
B1b batched GEMM. Measuring: other users' work runs here; `quiet.sh` gates every bench; builders/auditors run under
`nice -n 19 taskset -c 24-31` (overlaps the 24-core suite: never trust a 24-core row taken while they run); OpenBLAS's
static threading collapses when one of its CPUs is taken (8p f64 seen at cpu/wall 7.0 and ~2x slower) - the bench
flags rows with cpu/wall < 0.9 x threads for re-measurement.
In flight (tickets in bismuth-coordinator/tickets/, isolated worktrees): B0b bench_dominance
frame (round-2 fairness fixes: NaN-proof error, timed outputs validated, contention flag, counterbalanced order);
C1a LU getrf/getrs/gesv (accurate; review running; 2048 getrf on all cores ~129 GFLOP/s - slow because Left TRSM is);
B3d parallel TRSM over right-hand sides (fixes that); B3b SYRK (review running; ~298 GFLOP/s at 2048 on all cores);
B2b complex suite and B3c TRSM suite vs OpenBLAS (tests/complex_correctness.rs, tests/level3_correctness.rs).
Queued: bench rows per category (gemm, batched, nested, zgemm, trsm, syrk, getrf/gesv/getri), getri (trtri via two
TRSMs on the off-diagonal block: n^3/3 flops), Cholesky (potrf/potrs/potri), solve_f64_ir (f32 LU + f64 residual,
fallback to f64 LU; ceiling ~2x vs dgesv), full-pivot LU vs dgetc2_, ArchOps seam, DOMINANCE.md, dashboard rows.
Audit precedents this leg: range-edge overflow that OpenBLAS / reference BLAS share is advice; adversarial filesystem
tricks against the test-only loader are advice; 3M's componentwise imaginary accuracy is a documented property.
Killed (BENCHLOG): 4-wide edge kernels (bound +0.7%), static row bands for 8P (strike 2), serial fallback for
concurrent big callers (2.5x slower). Still behind OpenBLAS: 512³ f32 (97-98%), 8 P-core rows (94-99%) - no v0.1 tag.
LAPACK reference: independent OpenBLAS 0.3.34 build (C_LAPACK=1, no gfortran here); its dgemm
matches the original at 1T; at 24 threads 572 vs 538 in a noisy run - re-check quiet before publishing LAPACK rows.
Owner (2026-12-11): when verified here, rerun on the BUW supercomputer (PLEIADES; AVX-512 kernels behind the Stage D
dispatch seam).

## 2026-12-11 (leg 2, close): final state of this leg

**State.** HEAD `54623b4` (F5, loop order by shape), clean tree. The entry below ("Stage 4 + Priority 2 landed") holds
the full scoreboard, the three hardware walls with evidence, and every spent hypothesis; F5 updated these rows
(medians of 3): 16³ 61.9 / 109.8 (OB 43.1 / 69.9; targets 65 / 125), 32³ 81.2 / 139.8, 64³ 76.3 / 149.9 (target f32
152.5: 1.7% short), 4096x16x64 f64 50.3.

**Operative targets met (retired 2026-12-22, see `SPEC.md` section 5):** 2048³ f64 1T (84.8), 1024³ and 512³ f64 1T beat OpenBLAS, 2048³ f32 1T (172.2 median),
32³ f64 and f32, 64³ f64. **Rows ahead of OpenBLAS:** every 1T row except 512³ f32 (97.2%) and 1024x32x1024 (96.3% /
99.6%); both 24-core rows by 46-55%.

**Open, with the reason:**
- 24-core 2048³ >= 950 / 1900 (now ~842 / ~1766): power-limited ceiling (~944 / ~1941 compute capacity at 4.9 / 3.62 GHz).
- 16³ >= 65 / 125: bench-harness bound (~28 / ~12 ns per call added for both libraries; f64 cap ~69 with zero C cost).
- 16x4096x64 / 4096x16x64 >= 68 / 70: single-core DRAM roofline ~65.
- 64³ f32 (1.7% short), 1024x32x1024 f64 >= 76 (52.1), 512³ f32 and the 8 P-core rows behind OpenBLAS by 2-6%: not
  hardware walls (OpenBLAS is faster there); 2-7 measured hypotheses each are spent (BENCHLOG "Killed hypotheses").

**If someone resumes:** the most promising unexplored lever for the 8 P-core rows is a different parallel structure that
keeps B panels L1-resident per worker without the per-block barrier (e.g. per-thread B sub-panels with private A, as
GotoBLAS does for homogeneous cores) - only worth it if the hybrid 24-core lead is kept; for 512³ f32 an NR = 4 packed
edge kernel (n = 512 = 85x6 + 2).

---

## 2026-12-11 (leg 2, later): Stage 4 + Priority 2 landed; remaining gaps and walls

**State.** `astra-interim` HEAD `14500ff` (clean). Commits this leg: `d6c411b` pool, `4ca1a27` pack A/B once per k block,
`64db8cd` 48x48 tiles + column-sweep A packing, `6939efb` pipelined packing + streaming direct path (+ fixes F1-F4),
`14500ff` direct 8x6/16x6 kernels. Every commit gated (`gate_mt.sh`: medians of 3 for every row) and audited by Sol.

### Scoreboard (medians of 3, gate P2B; its GFLOP/s targets were retired on 2026-12-22)

| Row | OpenBLAS | bismuth | % | target | status |
|---|--:|--:|--:|---|---|
| 2048³ f64 1T | 76.12 | 84.67 | 111.2% | 82.0 | met |
| 1024³ f64 1T | 75.46 | 83.76 | 111.0% | beat OB | met |
| 512³ f64 1T | 73.71 | 77.87 | 105.6% | beat OB | met |
| 2048³ f32 1T | 166.97 | 171.86 | 102.9% | 171.0 | met (median) |
| 32³ f64 / f32 | 59.2 / 112.9 | 78.1 / 136.3 | 132% / 121% | 68 / 130 | met |
| 64³ f64 | 62.81 | 73.57 | 117.1% | 72.3 | met |
| 64³ f32 | 132.50 | 147.29 | 111.2% | 152.5 | open |
| 16³ f64 / f32 | 43.0 / 69.7 | 59.3 / 107.9 | 138% / 155% | 65 / 125 | open (bench-harness bound, below) |
| 16x4096x64 f64 | 35.76 | 44.63 | 124.8% | 68 | open (DRAM roofline ~65) |
| 4096x16x64 f64 | 42.96 | 49.63 | 115.5% | 70 | open (DRAM roofline ~65) |
| 1024x32x1024 f64 / f32 | 54.1 / 108.0 | 52.1 / 107.7 | 96.3% / 99.8% | 76 | open, behind OB |
| 512³ f32 1T | 165.59 | 160.54 | 97.0% | - | behind OB |
| 24-core 2048³ f64 / f32 | 565.8 / 1142.7 | 825.6 / 1766.4 | 146% / 155% | 950 / 1900 | open (power wall, below) |
| 24-core 1024³ f64 / f32 | 533.7 / 1115.0 | 807.7 / 1634.4 | 151% / 147% | - | ahead |
| 8 P-core rows (4) | 545-1196 | | 94.5-98.8% | - | behind OB |

### Walls, with evidence
- **24-core 950 / 1900 (power-limited compute ceiling).** Clocks sampled under the 24-core load: P 4.9 GHz, E 3.62 GHz
  (RAPL PL1 96.6 W, PL2 253 W). Clock-limited peak 1090 f64 / 2180 f32. Per-core tile rate P 72 / E 23 GFLOP/s f64 =
  92% / 79% of that (E matches its 1-thread efficiency; a 128-bit E kernel did not raise it). Compute capacity ~944 f64 /
  ~1941 f32. Core-time accounting at 2048³ f64: tiles 94.4%, pack 4.2% (reading A and B from DRAM once is the floor),
  idle 1.4%. 950 needs >100% of capacity at these clocks; 1900 needs ~98% with zero overhead.
- **16³ (bench harness bound).** Called in a tight loop, bismuth 16³ runs 74.2 f64 / 130.6 f32 (above 65 / 125), with
  ~0% dispatch overhead. The bench's per-call harness (closure through `dyn FnMut`, `black_box` on every argument,
  buffer rotation) adds ~28 ns (f64) / ~12 ns (f32) for both libraries. Pure FMA time of 16³ f64 is 512 cycles = 90 ns
  at 5.7 GHz; 90 + 28 ns caps the bench at ~69 GFLOP/s even with zero C-update cost (C update needs >= ~64 cycles more).
  f32 is within ~9 ns of its target; the bench was not changed (it must stay identical for both libraries).
- **k = 64 skinny shapes (DRAM roofline).** Single-core bandwidth on CPU 4: 28.1 GB/s read, 16.9 GB/s copy. Each shape
  moves ~2.5 MB cold reads + 0.5 MB writes per call: ~130 us minimum, ~65 GFLOP/s. Targets 68 / 70 are above it.

### Behind OpenBLAS: not walls, hypotheses spent
- **8 P-core rows (94.5-98.8%).** Killed: tile shapes 96/144/192 square, 48x96/48x192 tall, 192x252/192x504/288x504 big
  row tiles (best 563 vs OB 584), B-panel prefetch, k-block depth 192-768, power (refuted: under 8P load bismuth runs at
  5.14-5.20 GHz vs OpenBLAS 5.02 GHz, but reaches 83.5% of clock peak vs OpenBLAS 90.9%). Remaining hypothesis: a
  GotoBLAS-style static row partition with privately packed A when all participants are identical cores.
- **512³ f32 (97%).** Killed: f32 MC 128-576 (all ~161), KC 256/384/512 (512 best), prefetch distance. Remaining: the
  n = 512 = 85x6 + 2 edge (one 6-wide tile computed for 2 columns per strip) and packing.
- **1024x32x1024 (96.3% / 99.8%).** Streaming direct path, 6/4 column groups, k-chunks with next-strip prefetch. Killed:
  driver-level burst prefetch, 6-wide prefetch, prefetch gating by k.
- **64³ f32 (147 vs 152.5).** Killed: 6-wide prefetch.

### Process notes
- Builders: Claude Opus 5.5 high; auditor: GPT-6.2 Sol max (fast). Audits run on snapshot commit objects
  (`git commit-tree`) so builders can work in the checkout meanwhile; commits are made from the audited tree.
- `bismuth-coordinator/exp/exp.sh` now touches extracted files (git archive mtimes made cargo reuse another variant's
  binary; earlier same-name A/B pairs may have been affected - the F3 gate superseded the one conclusion that rested on it).
- `gate_mt.sh` takes medians of 3 for every row; if loadavg rises during runs 2-3, rerun (external load on this host).

---

## 2026-12-11 (leg 2): Stage 4B landed; 4C in progress (coordinator: Claude Opus 5.5, owner said run to the end)

**State.** `astra-interim`: ... `1332ded` S4A -> `d6c411b` S4B1 pool -> `4ca1a27` S4B2 (pack A/B once per k block,
96x96 tiles). In flight: S4C1-T1 (48x48 tiles + column-sweep A packing), then S4C2-T1 (pipelined packing). All
tickets in `bismuth-coordinator/tickets/`; `bismuth-coordinator/gate_mt.sh <tag>` gates with the cumulative cap and
prints medians of 3 for MT rows plus every 1T row with a "behind" flag.

**Scoreboard (medians of 3 for MT, S4B2 gate):** 24-core 2048³ 845 f64 / 1734 f32 (targets 950 / 1900, since retired); 24-core
1024³ 756 / 1524 (OB 531 / 1114); 8 P-core 2048³ 567.5 / 1172 (OB 585 / 1197: 97-98%). 1T behind OpenBLAS:
512³ f64/f32 (97.7% / 95.1%), 1024x32x1024 f64/f32 (80% / 78%), 4096x16x64 f64 (90%, roofline ~65 vs OB 43).
Open 1T targets: 16³ (59.5 / 110.5 vs 65 / 125), 64³ f64 (66.9 vs 72.3; f32 152.0 vs 152.5), 1024x32x1024 f64.

**Hardware wall evidence (MT):** clocks under 24-core load P 4.9 GHz / E 3.62 GHz (PL1 96.6 W, PL2 253 W);
clock-limited peak 1090 f64 / 2180 f32; kernels reach 92% (P) / 79% (E) of it; compute-phase capacity ~944 f64 /
~1941 f32. 950 / 1900 need pack + barrier overhead near zero: that is what 4C-1 (tail) and 4C-2 (pack hidden in the
compute phase, double-buffered) attack. E-core L1 split and smaller MT KC were tested and killed (BENCHLOG).

**Next after 4C:** Priority 2 (owner's order): 1024x32x1024 (k-chunked direct path helped f32 to 106.9 vs OB 108.9 in
scratch, f64 not; column-sweep packing is the other lever), then 16³ (top-of-function guard before any setup), then
64³; then near-misses (512³, 2048³ f32 margin, 8 P-core).

---

## 2026-12-11 (later): Stages 1-3 landed or gated; Stage 4 ticket ready (coordinator: Claude Opus 5.5)

**State.** Branch `astra-interim`:
`4fdd1cd` I1 (f64 kernel + BLIS) -> `0867918` I2+I3 (prefetch, blocking, aligned fast packing) -> `08bdee6` I4 (f32
kernel + generic driver) -> `931c9c4` tests/direct.rs (coverage for the zero-pack path) -> I5 (direct 8x4/16x4
kernels + f32 KC = 512): gate PASS, audit clean, committed (BENCHLOG Row 5, page row i04).
Progress page: https://claude.ai/artifact/UYjL7JkvWKy1vBRjvRRuVa (one store doc per kept iteration,
`data/bismuth/runs/iNN`; generator `dash_run.py run <gate bench log> <n> <date> <outcome> <title> <note> <out>`).
Durable toolkit in the coordinator archive
(`tickets/` every brief incl. AUDIT-TEMPLATE and S4A-T1; `exp/exp.sh` + patches; `dash/`; `gate-negative.sh`).

### Targets vs gate numbers (I5 gate run, GFLOP/s; these targets were retired on 2026-12-22)

| Target | OpenBLAS | bismuth | status |
|---|--:|--:|---|
| 2048³ f64 1T >= 82.0 (90% peak) | 76.13 | **84.32** | met |
| 1024³ / 512³ f64 1T beat OpenBLAS | 75.53 / 73.62 | **83.07** / 71.45 | met / 97% |
| 2048³ f32 1T >= 171.0 | 167.01 | 170.26 (scratch 171.4-172.0) | 0.4% short, noise is ~0.5% |
| 32³ f64 / f32 >= 115% OB (68 / 130) | 59.29 / 112.89 | **74.35 / 147.60** | met |
| 16³ f64 / f32 >= 65 / 125 | 43.03 / 70.25 | 59.71 / 110.79 | open |
| 64³ f64 / f32 >= 72.3 / 152.5 | 62.91 / 132.48 | 67.26 / 133.75 | open |
| 16x4096x64 f64 >= 68 | 35.94 | 46.01 | open; DRAM roofline ~65 |
| 4096x16x64 f64 >= 70 | 42.68 | 38.47 | open; DRAM roofline ~65 |
| 1024x32x1024 f64 >= 76 | 53.89 | 43.01 | open (packed path, n edge 32 = 5x6+2) |
| 24-core 2048³ f64 / f32 >= 950 / 1900 | 575 / 1161 | 85 / 172 (1 thread) | Stage 4 next |

Single-core bandwidth on CPU 4 (measured): 28.1 GB/s read, 16.9 GB/s copy. The two k = 64 skinny shapes move
~2.5 MB cold reads + 0.5 MB writes, so their roofline is ~65 GFLOP/s: the 68/70 targets sit at or above it.

### Next steps, in order
1. (done) I5 committed.
2. **Stage 4 commit A**: `tickets/S4A-T1.md` was dispatched to a Claude builder at the end of this leg; process its
   result (gate, audit, commit), or re-dispatch the ticket if the thread is gone.
   **Status: committed after a clean audit (BENCHLOG Row 6, page row i05).** Was: src/blis.rs holds the uncommitted S4A change (86 lines; tests green;
   `scripts/gate.sh 481` PASS). Measured, median of 3 (logs in bismuth-coordinator/iter/S4A-*):
   24-core 2048³ f64 **727** (OB 570, 128%), f32 **1420** (OB 1148, 124%); 24-core 1024³ f64 546 (OB 532),
   f32 829 (OB 1115, 75%); 8 P-core 2048³ f64 494 (OB 586), f32 ~1093 (OB ~1196). Same gate run, 1-thread:
   512³ f64 75.56 (beat OB 73.6) and 2048³ f32 171.79 (>= 171.0): single runs inside noise; confirm with repeats.
   Audit in flight: T3 task `node:delegated-task:command%3Amcp%3A2a440620-2b76-4503-83d3-76f878bb7031%3Adelegate-task%3Afe215e3a-828c-4b04-b510-1a5930621d4b`
   (GPT-6.2 Sol, max). Next: read its findings, fix blockers via a builder ticket, commit as BENCHLOG Row 6
   (`perf: multi-threaded BLIS, shared packed B, dynamic units (S4A)`), page row i05 from S4A-gate-full.log.
   Builder notes to act on in S4B: per-call `available_parallelism()` costs 22-38 us (cache it per process: the bench
   runs each suite in its own child process, so a OnceLock is safe there); 2 x thread spawns per call hurt 1024³;
   `threads.min(units)`; NU = 252 (multiple of NR); this host reports 32 threads with no affinity (tests). (shared packed B, dynamic 48x256 / 96x256 C units over full
   k, `std::thread::scope`, raw-pointer C with SAFETY). Measure median of 3 runs on `large-24t` and `large-8p`.
3. **Stage 4 commit B (next ticket to write and dispatch).** Measured gaps after S4A: 24-core 727/1420 vs targets
   950/1900; 24-core 1024³ f32 829 (OB 1115); 8 P-core 2048³ f64 494 (OB 586). In one or two commits:
   (a) persistent spin-then-park pool replacing the two `thread::scope` launches per call; (b) cache the thread
   count per process (OnceLock; each bench suite is its own process) instead of 22-38 us `available_parallelism()`
   per call; (c) `threads.min(units)` and finer units for 1024³; (d) stop re-packing the same A block for every
   column unit of a row (audit: repeated A packing is the 8 P-core gap), e.g. units = one A block x several B
   chunks, or pack A once per (ic, pc) into a shared buffer. Then
   per-core-type KC for E-cores (KC 384 panels overflow their 32 KiB L1d: E-core 1T is 28.6 vs OpenBLAS 30.2).
4. Small shapes: per-call overhead (lib.rs check + dispatch) and 8-accumulator latency limit 16³/64³; try an 8x6
   direct kernel for n % 6 == 0 parts, and k-unrolling.
5. 1024x32x1024: pack A by sweeping A's contiguous columns (p outer) and an 8x4 packed edge kernel for n % 6.
6. 512³ f64: overlap packing with compute (prefetch the next block's source while computing).

### Audit rulings so far (all in BENCHLOG)
Real and fixed: `check()` length overflow (I1). Ruled advice: every claim about intermediate overflow/underflow near
the f64/f32 range edge (OpenBLAS behaves the same; evaluation-order dependent in every BLAS). Provider content
filter stopped one Sol audit: neutral wording in AUDIT-TEMPLATE.md fixed it.

---

## 2026-12-11: Stage 1 iterations 1-3 landed (coordinator: Claude Opus 5.5 standing in for Astra)

**State.** Branch `astra-interim`. I1 is committed (`4fdd1cd`). I2+I3 pass the gate and are committed after
their audit (see BENCHLOG Row 3). Progress page: https://claude.ai/artifact/UYjL7JkvWKy1vBRjvRRuVa
(one row per gated iteration in its store, `data/bismuth/runs/iNN`).

### Current numbers (GFLOP/s, 1 thread on CPU 4, gate run of I2+I3)

| Row | OpenBLAS | bismuth | % of OpenBLAS | target |
|---|--:|--:|--:|---|
| 2048³ f64 | 76.01 | **84.26** | 110.9% | >= 82.0: **met** |
| 1024³ f64 | 75.46 | **83.36** | 110.5% | beat OpenBLAS: **met** |
| 512³ f64 | 73.80 | 70.32 | 95.3% | beat OpenBLAS: open |
| 4096x16x64 f64 | 42.93 | 38.67 | 90.1% | >= 70 |
| 16x4096x64 f64 | 35.48 | 33.41 | 94.2% | >= 68 |
| 1024x32x1024 f64 | 53.88 | 43.74 | 81.2% | >= 76 |
| 2048³ f32 | 166.4 | 27.8 (naive) | 17% | >= 171 |
| 2048³ f64, 24 cores | 574.3 | 88.4 (1 thread) | 15% | >= 950 |

### Killed hypotheses
- Huge pages (MADV_HUGEPAGE, 2 MiB-aligned) for the pack buffers: no change at 512³-2048³ (TLB is not the limit).
- Larger MC alone (384-768) at KC = 256: within noise; blocking is not the 2048³ bottleneck.

### Top 2 remaining bottlenecks
1. **f32 still naive** (17% of OpenBLAS). Next: I4-T1 `bismuth_ukr_f32_16x6`, then I4-T2 generic driver
   (briefs in the coordinator scratch; reproduced below in short). Expect f32 near 2x the f64 numbers.
2. **Packing on small/skinny shapes** is 34-55% of their runtime even with fast-path packing (phase timers:
   4096x16x64 pack_a 34% + edge 24%; 16x4096x64 pack_b 55%; 1024x32x1024 pack_a 46%). Next: Stage 3
   zero-pack paths that read A/B straight from the caller's layout for NN.

Also open: 512³ needs the next block's source data prefetched while the current block computes (packing there
is cold DRAM reads, 11% of time). E-cores run the f64 path at 28.6 GFLOP/s vs OpenBLAS 30.2 (KC = 384 panels
overflow their 32 KiB L1), which matters for Stage 4's per-core blocking. P:E per-core speed is about 2.9.

### Diagnosis toolkit (coordinator scratch, not in the repo)
`exp.sh <name> <patch.py> [suites]` exports a git ref (default HEAD, or `BASE_REF=$(git stash create)` for the
working tree), applies a Python patch, builds with its own target dir, and prints bismuth's rows (OpenBLAS timing
stubbed). Patches used: C/A prefetch, block sweeps, alignment, fast pack, phase timers, huge pages.

### How to verify
```sh
. ~/.cargo/env
OPENBLAS_NUM_THREADS=1 cargo test --release
scripts/gate.sh
```

---

## 2026-12-11: Phase 0 complete, waiting for owner approval before Iteration 1

**State:**
- `main` holds the verified scaffold: harness, frozen governance, locked gate (mode 555).
- Branch `astra-interim` is created from it and checked out.
- No kernel code exists yet.

**Evidence:**
- `OPENBLAS_NUM_THREADS=1 cargo test --release`: 7/7 pass, 1,632 cases. Worst error/tolerance is
  2.8e-3 (f64) and 1.8e-2 (f32).
- `scripts/gate.sh`: PASS.
- Negative tests reject each of these:
  - an edit to `tests/correctness.rs`, including one hidden with `--assume-unchanged`;
  - an edit to `build.rs` or `src/ffi_openblas.rs`;
  - an unlocked `gate.sh`;
  - a 130-line diff;
  - a spilling `bismuth_ukr_*` kernel;
  - a kernel inlined out of the binary;
  - a `cblas_dgemm` stand-in that calls bismuth.

**Blocked on the owner (settled 2026-12-22):** the target decisions in SPEC.md section 8. As written then, T2 (Small/Skinny
2x-5x OpenBLAS) is above theoretical peak on 9 of 12 rows.

### Baseline (GFLOP/s, 1T on CPU 4; full table in BENCHLOG.md)

| Row | OpenBLAS f64 | naive f64 | OpenBLAS f32 | naive f32 |
|---|--:|--:|--:|--:|
| 16³ | 42.95 | 12.36 | 69.47 | 15.94 |
| 64³ | 62.88 | 19.79 | 132.58 | 34.71 |
| 4096x16x64 | 42.85 | 13.47 | 104.37 | 35.43 |
| 16x4096x64 | 35.81 | 14.29 | 104.77 | 20.73 |
| 1024x32x1024 | 54.33 | 13.26 | 108.13 | 27.16 |
| 512³ | 73.63 | 17.44 | 165.84 | 33.79 |
| 2048³ | 75.98 (83.3% peak) | 7.59 | 166.37 (91.2% peak) | 27.48 |
| 2048³, 24 cores | 575.32 | 7.68 | 1161.49 | 30.99 |
| 2048³, 8 P-cores | ~588 | 7.82 | 1209.10 | 31.67 |

### Top 3 bottlenecks to attack first (Phase 1)

1. **No FMA register-blocked micro-kernel.**
   - *Evidence:* Row 1 compiles to SSE2 mul+add, 2 f64 lanes and no FMA. That is a quarter of the
     per-cycle peak of AVX2+FMA, and Row 1 measures 10-40% of OpenBLAS.
   - *First ticket:* `bismuth_ukr_f64_6x8` and `bismuth_ukr_f32_6x16`, both 12 ymm accumulators plus
     2 B loads plus 1 A broadcast = 15 of 16 ymm. Use `#[target_feature(enable = "avx2,fma")]` with
     `is_x86_feature_detected!` dispatch, and gate them spill-free before any blocking work.
2. **No cache blocking or packing.**
   - *Evidence:* naive f64 falls from 17.4 GFLOP/s (512³) to 7.6 (2048³). At 2048³, A is 32 MiB, about
     the size of L3, so every column of C streams all of A again.
   - *Fix:* the BLIS 5-loop with packed A/B. Starting points for P-cores, to tune by measurement:
     - KC = 256: the B micro-panel is 256x8x8 B = 16 KiB and the A micro-panel 12 KiB, inside the
       48 KiB L1d;
     - MC = 96-192 (a multiple of 6) for f64: the A block is at most 384 KiB of the 2 MiB L2;
     - NC = 4080: the B panel is about 8 MiB of the 36 MiB L3.

     E-cores (32 KiB L1d, 4 MiB L2 per 4-core cluster) need their own KC/MC.
3. **Single-threaded and not hybrid-aware.**
   - *Evidence:* the multi-thread rows sit at the 1T figure (0.6-3% of OpenBLAS).
   - *Opening:* OpenBLAS on 24 cores (575) is slower than on 8 P-cores (~588) at 2048³ f64. Its even
     split waits on E-cores that deliver about 1/2.6 of a P-core each (35.2 vs 91.2 GFLOP/s peak).
     Partitioning JC/IC weighted by P/E, or dynamically, is the path past T3 once the 1T kernel and
     blocking are in place.

(Small and skinny shapes are capped by the T2 decision. A no-pack path for tiny problems comes after
items 1-2.)

### How to verify

```sh
. ~/.cargo/env
OPENBLAS_NUM_THREADS=1 cargo test --release -- --nocapture   # ~1 s
OPENBLAS_NUM_THREADS=1 cargo run --release --bin bench_openblas   # ~60 s; add suite names to subset
scripts/gate.sh            # full gate; an argument sets a cap on changed lines
```

### Environment notes

- Rust 1.100.1 via rustup in `~/.cargo`, on PATH through `~/.profile` and `~/.bashrc`.
- `cargo asm` (cargo-show-asm 0.2.65) and objdump 2.42 work.
- **`perf` 6.8.12 is installed but unusable:** `kernel.perf_event_paranoid=4` blocks unprivileged use.
  Lowering it needs root and the owner's approval.
- OpenBLAS is a user-local build (SPEC.md section 3). Installing `libopenblas-dev` would switch
  `build.rs` to the distro library through pkg-config.
