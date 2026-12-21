# Bismuth at Em1 scale: generated charmonium workload

Historical proxy, not the group's QCDlib run. See the [workload-specific evidence and comparison rules](comparisons/BASELINES.md) before citing these timings.

Run on 14 December 2026 against Bismuth commit `4c86b70` (library code identical to `astra-interim` HEAD `e7d156f`).
One machine: Intel Core i9-14900KF (24 cores used), 62 GiB RAM, one NVIDIA RTX 5080 (16 GiB).

**In one paragraph.** On a 48 × 24³ lattice (the size of the Em1 ensemble in Professor Knechtli's 2026 study) we solved
full sets of 800 equations per source time on the GPU. We built the real 800 × 800 propagation matrices
("perambulators") from them and fed those into the 441-entry charmonium table. The GPU is the clear winner for the
expensive step, the Dirac solves: one configuration's 38,400 charm solves plus projection would take about **36 minutes**
on one RTX 5080. Upstream openQCD needs about **7.9 hours** for the solves alone on 24 CPU cores. That comparison mixes
hardware and software, so it is not a like-for-like software result. On the same 24 CPU cores, **Bismuth's CPU solver is
slower than openQCD**: 1.9× slower for charm, and between 1.5× slower and 2% faster for light quarks depending on which openQCD
solver is used. For the 441-entry tables, the Bismuth GPU and Intel oneMKL **tie** (91.7 against 95.6 ms, inside this
harness's roughly 5% margin). On the real perambulators, **Bismuth's CPU table code is 46–47× slower than oneMKL**. The
most likely cause is the exactness safeguard added in commit `2934ee7` (D07b). It re-sums, on one thread, every entry
component that has cancelled to almost nothing. The run did not count how many of the 441 entries trigger it
(section 5). Building the tables is about 1% of a fresh run, so the solves decide the total.

---

## 1. The bottom line (per gauge configuration)

`M` = measured directly. `X` = extrapolated from a measured rate (formula in the cell).
One configuration = 48 source times × 800 equations = **38,400 Dirac solves**, then the 441-entry tables.

### Step A: 38,400 Dirac solves + projection into 800 × 800 perambulators (periodic time boundary)

| Quark | openQCD 2.4.3, 24 CPU cores | Bismuth, 24 CPU cores | Bismuth, 1 × RTX 5080 |
|---|---:|---:|---:|
| **Charm** (m0 = +0.15) | **7.85 h** X = 38,400 × 0.736 s, solves only | **18.5 h** X = 38,400 × (1.392 s solve + 0.342 s projection) | **35.9 min** X = 48 × 44.8 s (one full 800-equation slice M) |
| **Light** (m0 = −0.33) | **33.8 h** X = 38,400 × 3.17 s, deflated solver (50.9 h with SAP+GCR) | **53.6 h** X = 38,400 × (4.689 s + 0.340 s) | **111 min** X = 48 × 138.8 s (one full slice M) |

The openQCD figures cover the solves only. Its `ms4` program does not project onto distillation vectors, so a real
openQCD pipeline would cost more than shown. The Bismuth CPU figures include the projection. The GPU figures include
everything on the list in section 3.

With open time boundaries the picture is the same: charm 7.97 h / 18.2 h / 36.0 min, light 41.7 h (SAP+GCR) / 46.7 h / 92.4 min.
The open-boundary GPU lines multiply one interior source slice (t = 16) by 48. Slices next to an open boundary may
converge differently.

### Step B: the 441-entry connected charmonium tables (800 × 800, from the real Stage 1 perambulators)

| Number of time pairs | OpenBLAS 0.3.34 (24 cores) | Intel oneMKL 2025.3 (24 cores) | Bismuth CPU (24 cores) | Bismuth RTX 5080 |
|---|---:|---:|---:|---:|
| 1 pair (M) | 104.5 ms | 95.6 ms | 4,525 ms | **91.7 ms** |
| 48 pairs (X = 48 × batch rate) | 5.1 s | 4.7 s | 3.6 min | **4.4 s** |
| 288 pairs (X = 288 × batch rate) | 30.4 s | 28.0 s | 21.7 min | **26.5 s** |

The batch rate is the measured 6-table batch time divided by 6 (OpenBLAS 105.4, oneMKL 97.2, Bismuth CPU 4,514,
GPU 92.0 ms per table). Treat the GPU and oneMKL as a tie. The 4–6% gap is GPU against CPU. It is also about the size of
this harness's own overhead: the vendor runs start their 24 worker threads twice per table inside the timed interval,
and they measured about 5% slower than the earlier harness recorded in HANDOFF (91.2 / 98.2 ms). The combined CPU+GPU
run uses the cost rule of `gpu/meson_sched.h`, reimplemented in the harness. It gave all 6 tables to the GPU every
time, which is the right call given those rates, so it measured the same as the GPU alone (552.5 vs 552.2 ms for 6 tables).

For the other table size in the Wuppertal papers, **1,300 × 1,300 (325 modes, generated inputs)**, the order changes:
Bismuth CPU 251.1 ms, Bismuth GPU 271.7 ms, oneMKL 338.4 ms, OpenBLAS 363.8 ms per table (all M). We do not expect random
inputs to produce cancelling components, so the safeguard should seldom re-sum anything here (not counted; section 5). These 1,300 timings reproduce the earlier
HANDOFF record (Bismuth 251.14 ms against oneMKL 337.34 ms), which confirms the harness on random data.

### Combined end-to-end share (charm, periodic, 288 time pairs)

| Pipeline | Step A (scope) | Step B | Total | Share in Step A |
|---|---:|---:|---:|---:|
| openQCD + oneMKL (all CPU) | 7.85 h (solves only) | 28.0 s | **7.86 h** | 99.9% |
| Bismuth CPU only, solves only (same scope as openQCD) | 14.85 h | 21.7 min | **15.2 h** | 97.6% |
| Bismuth CPU only, with projection | 18.5 h | 21.7 min | **18.9 h** | 98.1% |
| Bismuth GPU only | 35.9 min (solves **and** projection) | 26.5 s | **36.3 min** | 98.8% |

- **Fresh run (solves + tables).** The RTX 5080 pipeline saves about **7.25 h per configuration** (92%, 13× faster) against
  openQCD + oneMKL on 24 CPU cores. That is a GPU-against-CPU result: it combines the hardware difference with the software
  difference. It also understates the GPU, because its 36 minutes include projection and openQCD's 7.85 h do not. For light
  quarks the saving is about 32 h per configuration (18×).
- **Same hardware (CPU against CPU).** On equal scope (solves only), Bismuth CPU is **1.9× slower** than openQCD
  (15.2 h against 7.86 h with tables). Counting Bismuth's projection as well gives 18.9 h, but openQCD's line has no
  projection to compare it with.
- **Re-analysis of saved perambulators (tables only).** The Bismuth GPU and oneMKL tie: 26.5 s against 28.0 s for 288
  pairs, a gap inside the harness margin. Re-analysis gains nothing measurable from Bismuth today. Bismuth CPU costs
  21.7 min instead of 28 s. Reading the saved perambulators from disk was not measured (writing one
  slice's 491.5 MB of perambulators took 0.13 s).

---

## 2. How it was measured

- **Code under test.** `git archive 4c86b70`, built with the repository's own `build.rs`, `Cargo.toml`, release profile and
  `.cargo/config.toml`. The GPU libraries `libdirac_gpu.so` and `libmeson_gpu.so` were rebuilt from that export with the
  recorded flags (`nvcc -O3 -arch=compute_90 -code=sm_90,compute_90`). No library, kernel or frozen file was changed.
- **Where the benchmark lives.** The harness (`bench_knechtli_em1`, 895 lines, one binary with `gpu`, `cpu`, `prep` and
  `tables` subcommands), the runner, the logs and the data are in the `bismuth-knechtli-em1` directory, **outside this
  repository**. The frozen `scripts/gate.sh` counts every changed or untracked non-Markdown line against a 120-line cap,
  so committing the harness would fail the gate. This report is the only file added to the repository. Note: AGENTS.md §7
  asks that benchmarks run only through `bench_openblas`; the owner asked for this separate binary, so that rule was
  set aside for this run. Checksums of every binary and library are in `results/artifacts.sha256` there.
- **One fresh process per measured unit.** Peak memory (VmHWM) and timings never mix between stages or vendors.
- **Quiet host, checked per unit, not by load average.** The task asked for a low load average. On this shared server
  that was not a usable test: the 1-minute load average at the start of the kept Stage 2/3 units ranged from 1.5 to 22.4,
  mostly from our own previous unit's 24 threads. We therefore used two direct measurements:
  - Before each unit the runner waited until at most 2 CPUs were busy and the CPU package was at or below 55 °C. It
    held the coordinator's `cpu.lock` throughout.
  - During each unit it measured the CPU time used by everything else on the machine. A unit with more than 1.0 core
    of outside load was re-run, up to 3 attempts.

  **A first Stage 2 attempt was thrown away.** Another user's CI test campaign (8 shards of `tests.ci_sharding`, plus
  browsers and API servers, started between 11:15 and 11:26) ran during it, and openQCD ran 2.7× slow (1.99 s per charm
  equation instead of 0.74 s). Those logs are kept in `results/stage2_contaminated/`. Stage 1 had finished at 11:12,
  before that campaign started.
- **Rounds.** Stage 3 used 3 rounds, with the engine order rotated each round. Each process timed 5 calls after one untimed
  warm-up. Reported numbers are the median of the three per-process medians.
- **Configurations.** The existing Bismuth-exported Em1 files in openQCD 2.4.3 "exported" binary format: `Em1Per_n1`
  (periodic, bc = 3) and `Em1Opn_n1` (open, bc = 0), each 382,205,976 bytes. Every stage, and openQCD, read these
  same two files (sha256 `1a0286f2…` and `7711efeb…`). Average plaquette 0.554589 per colour (periodic) and 0.548816 (open).
  Clover coefficient c_sw = 1.769, tolerance 1e-10, source time 16, sink time 24 for the pair.
- **Vendor libraries for the tables.** Intel oneMKL 2025.3 (`libmkl_rt.so.2`, GNU threading layer, since this host has no
  Intel OpenMP runtime) and OpenBLAS 0.3.34 (Haswell kernels), both loaded at run time. Each vendor ran the same
  42-product reuse algorithm as Bismuth's generic path, with only the matrix multiplications swapped. Each was run two ways,
  and the faster way is reported: 24 worker threads each calling the single-threaded library (fastest for both vendors), or
  the library's own 24 threads (oneMKL 141.9 ms, OpenBLAS 146.8 ms per single table). A read-back confirmed each library
  ran the requested number of threads.

---

## 3. Stage 1: full 800-equation slices on the RTX 5080

Each slice is one source time × 200 vectors × 4 spins = 800 equations, all solved to a true 64-bit residual ≤ 1e-10.
The wall time includes: building the 800 sources on the GPU, solving (mixed precision, polynomial preconditioner, 16
equations at a time), rebuilding the odd sites, checking every residual with the full 64-bit operator, projecting every
solution onto the 200 vectors of **all 48** sink times (`Vᴴ X`), and copying the compact perambulators back to the host.

| Run | Slice | Wall time (M) | Per equation | Worst 64-bit residual |
|---|---|---:|---:|---:|
| Charm, periodic | t = 16 (cold, first in process) | 44.92 s | 56.1 ms | 2.93e-11 |
| Charm, periodic | t = 24 (warm) | **44.78 s** | **56.0 ms** | 2.92e-11 |
| Light, periodic | t = 16 (cold) | 138.48 s | 173.1 ms | 1.96e-11 |
| Light, periodic | t = 24 (warm) | **138.79 s** | **173.5 ms** | 1.98e-11 |
| Charm, open | t = 16 (cold, only slice) | 44.93 s | 56.2 ms | 2.90e-11 |
| Light, open | t = 16 (cold, only slice) | 115.51 s | 144.4 ms | 1.90e-11 |

- **Cold set-up is small.** Loading the 382 MB gauge file takes 0.6 s, building the operator 1.9 s, and uploading it
  to the GPU 0.24 s (M). The first slice in a process was only 0.13 s slower than the second (charm). The open-boundary
  slices are first-in-process, so they include that small cold cost.
  - **First batch on its own (M):** the 16-equation GPU solve in Stage 2 took 1.33 s cold against 0.78 s warm. GPU
    compute was the same (0.445 s); the difference is one-time workspace allocation and first host transfers.
  - **One exception:** in the very first run on this machine after the GPU library was rebuilt (the smoke test), the
    upload took 3.25 s instead of 0.24 s. The likely cause is one-time compilation of the shipped GPU code for this card's
    architecture, which is then cached; that was not verified.
- **The 200-vector basis probably costs about as much as the solves (estimate).** On the GPU, the inner solver
  alone takes 27.8 ms per equation for the same charm solves (Stage 2, M). The other half of the 56 ms slice is
  source building, odd-site reconstruction, the residual check, projection and data movement. Two causes
  (estimates, not measured separately):
  - The basis for all 48 times is 5.93 GiB, above the library's 512 MiB caching limit, so each 127 MiB time slice of
    vectors is re-sent to the GPU for every batch of 16 equations: about 318 GB per slice.
  - The projection is about 10 TFLOP of 64-bit complex matrix multiply per slice, on a consumer card whose 64-bit
    throughput is a small fraction of its 32-bit throughput.

  We used page-locked host memory for the basis (via the library's own `dirac_gpu_alloc_pinned`), which is the faster
  of the two legitimate choices.
- **Resources.** Peak GPU memory **12,548 MiB** (of 16,303 MiB). Peak RAM **9,885 MiB** (including the 5.93 GiB basis).
  Output: 491.5 MB of perambulators per slice.

## 4. Stage 2: same file, same cores, 16-equation samples

All CPU runs were pinned to the same 24 physical cores (one thread on each of the 8 performance cores plus the 16
efficiency cores). openQCD 2.4.3 ran as shipped: its `ms4` program on 24 MPI ranks (6 × 2 × 2 × 1), built with the
recommended AVX/FMA3 flags. Bismuth CPU used its 24-core multi-equation solver on the first 16 distillation columns.
Outside load during these units: 0.18–0.58 cores.

**CPU against CPU (same 24 cores, solve only, milliseconds per equation, M):**

| Case | openQCD 2.4.3 | Bismuth CPU | Faster |
|---|---:|---:|---|
| Charm, periodic | **736** (SAP+GCR) | 1,392 | openQCD, 1.89× |
| Charm, open | **747** (SAP+GCR) | 1,382 | openQCD, 1.85× |
| Light, periodic | 4,770 (SAP+GCR) / **3,170** (deflated, plus about 70 s one-time set-up) | 4,689 | openQCD (deflated), 1.48× |
| Light, open | **3,910** (SAP+GCR) | 4,051 | openQCD, 1.04× |

Bismuth CPU also spends 327–342 ms per equation projecting onto the 48 × 200 vectors (M).

**GPU against CPU (different hardware, M):** the RTX 5080 solved the same 16 sources at 27.8 ms (charm) and 143.6 ms
(light, periodic) per equation of GPU time. Counting the host copies of full solution vectors, that is 48.6 ms and
164.2 ms. Against openQCD on 24 cores (deflated solver for light), the whole GPU call including those copies is 15×
(charm) and 19× (light) faster. The GPU-time figures alone would give 26× and 22×, but they time only the GPU's inner
solver: preparing the right-hand side, rebuilding the odd sites, the residual check and the transfers are outside
that timer, while openQCD's time covers its whole solve. With the
full Stage 1 pipeline including projection it is 13× and 18×.

**Checks:**

- **Plaquette.** Bismuth recomputed exactly the plaquette stored in both files (difference 0). openQCD's `import_cnfg`
  accepted both files in all five runs. Its built-in check stops the program unless the recomputed average plaquette is
  within 4.7e-14 of the stored value (1.6e-14 per colour) on this lattice, so the files agree to better than 1e-13.
  openQCD does not print the difference itself.
- **GPU against CPU, perambulator entries** (16 columns × 48 sink times × 800 rows = 614,400 entries, same sources): the
  largest difference is 6.1e-14 (charm), 5.8e-14 (charm, open), 5.4e-13 (light) and 1.9e-13 (light, open). Every one is
  below 1e-12 in absolute terms. **Relative to the largest entry (0.25–0.27)** the differences are 2.5e-13, 2.4e-13,
  **2.0e-12** and 6.8e-13. **Periodic light misses a 1e-12 relative target.**
- **GPU against CPU, full solution vectors** (16 vectors × 7,962,624 numbers): relative agreement of 1.3e-10 to 4.0e-10.
  **This misses 1e-12, as expected.** Each solver only guarantees a residual of 1e-10, so two correct solutions may
  differ at about that level. Perambulator entries agree better because projection averages over many sites.
- **γ₅-Hermiticity of the 800 × 800 perambulators.** This compares a block with the conjugate transpose, sign-flipped
  by γ₅, of an independently computed block.
  - Same-slice blocks (t = 16 → 16 and 24 → 24): 1.1e-12 (charm) and 4.5–4.6e-12 (light), relative.
  - The independently solved forward/reverse pair (24 ← 16 against 16 ← 24): 1.0e-8 (charm) and 2.3e-9 (light) relative
    to that block. Relative to the source-slice block they are 5.5e-13 and 4.5e-12. The pair is 8 time steps apart, so
    the charm block is 20,000 times smaller than the source block; a residual of 1e-10 on the whole solution leaves
    larger relative errors in such small far-away parts.

## 5. Stage 3: the 441-entry tables, fed from Stage 1

- **Inputs.** Forward F = perambulator(24 ← 16) and reverse R = perambulator(16 ← 24), both taken directly from the
  Stage 1 charm slices. The 21 sink operators (at t = 24) and 21 source operators (at t = 16, in γ₄-adjoint form) are
  7 γ₅ × profile, 7 Σγᵢ∇ᵢ × profile and 7 Σσ × ∇ × profile matrices. They are built from the gauge links and the
  same 200 vectors, with seven profile widths. The 6-table batch uses sink times 19–24 from the t = 16 slice, with
  R = γ₅F†γ₅.
- **Accuracy (every entry checked against oneMKL, M).**
  - Single real table: all 441 entries within 1e-12 relative for every engine. Largest differences: Bismuth CPU 6.5e-14,
    Bismuth GPU 1.2e-13, OpenBLAS 7.2e-14.
  - An independent dense evaluation of 6 entries matched oneMKL to 4.4e-13.
  - 6-table batch (2,646 entries): 2 entries exceed 1e-12 relative for Bismuth CPU and for the GPU. oneMKL's own other
    threading mode has 3, OpenBLAS 3–5; the largest is 4.1e-12. The harness did not log how large these entries are.
    Its pass test allows a difference of 1e-12 of the entry plus 1e-15 of the largest entry in the whole 6-table batch
    (3.98e-4, an absolute allowance of about 4e-19). Under that combined test there are **0 failures for every
    engine**.
- **Peak RAM per process (VmHWM, M).**
  - Single 800 table: Bismuth CPU 408 MiB, Bismuth GPU 379 MiB (host side), OpenBLAS 592 MiB, oneMKL 659 MiB.
  - 6-table batch: 851 / 818 / 1,035 / 1,121 MiB.
  - 1,300 table: Bismuth CPU 1,060 MiB, GPU 587 MiB, OpenBLAS 1,495 MiB, oneMKL 1,589 MiB.
- **Why Bismuth CPU is slow on these tables (cause inferred, not profiled).** Profiling was not possible here: `perf` is
  locked by the host's `perf_event_paranoid = 4` and `gdb` is not installed. Three facts and one untested expectation point to Bismuth's exactness
  safeguard, `verify_cancelled` in `src/complex.rs`, which recomputes any entry component that cancelled below 1e-11 of
  its bound with an exact sum over all 640,000 products:
  1. We expect symmetry to make one component (real or imaginary) of these entries cancel, which is the case the
     safeguard re-sums. That was not checked: the run logged neither those components nor how many entries met
     the safeguard's trigger (a component at most 1e-11 of that entry's own product bound).
  2. The slow runs are mostly single-threaded: 27 s of wall time used only about 38 s of CPU time, an average of
     1.4 busy cores out of 24.
  3. With the random 1,300 inputs, where we expect no such cancellation, Bismuth CPU is the fastest engine.
  4. The safeguard arrived in commit `2934ee7` (D07b, 13 Dec 20:38), after the measurement HANDOFF quotes as
     62.5 ms per 800 table (`dcd4b7e`, 13 Dec 16:07, on reconstructed lattice data of the same kind).

  The likely conclusion: on real-structured tables, that safeguard turned a table that used to beat oneMKL into one
  that is 46× slower. The precision it buys looks small here: on the single table Bismuth CPU and oneMKL agree to
  1e-12 of each entry's size (largest difference 6.5e-14), and in the 6-table batch 2 of 2,646 entries differ by
  more, up to 3.4e-12. The cancelled components themselves were not logged. Confirming this needs a profile or an A/B build without the
  safeguard. That is a library change and outside this measurement-only run.

## 6. Resource and accuracy ledger

| Item | Value |
|---|---|
| Peak system RAM, Stage 1 GPU run | 9,885 MiB (includes 5.93 GiB pinned basis) |
| Peak RAM, Stage 2 CPU sample | 21,065 MiB (16 full-lattice sources and solutions, the 48-slice basis, and GPU-layout copies for the cross-check) |
| Peak GPU memory | 12,548 MiB per process (device total 12,585 MiB of 16,303) |
| Largest true 64-bit residual | 2.93e-11 (GPU), 2.34e-11 (Bismuth CPU); target 1e-10 |
| γ₅-Hermiticity, same-slice blocks | 1.1e-12 (charm) to 4.6e-12 (light) |
| γ₅-Hermiticity, independent forward/reverse pair | 1.0e-8 / 2.3e-9 relative to the block; 5.5e-13 / 4.5e-12 relative to the source block |
| GPU against CPU perambulator entries | ≤ 5.4e-13 absolute; 2.4e-13 to 2.0e-12 relative to the largest entry |
| Largest 441-table difference from oneMKL | 1.2e-13 on the single real table; 4.1e-12 on 2 to 5 entries of the 6-table batch (0 failures under the harness's combined test, section 5) |
| GPU temperature / power | up to 70 °C, 355 W; SM clock up to 2,865 MHz |
| CPU temperature | Up to 100 °C during CPU-heavy phases. The package recorded thermal-throttle events in every CPU leg: 350–923 per Bismuth CPU unit and 758–5,138 per openQCD unit. Both codes therefore ran on a thermally limited CPU; openQCD more so. |
| Outside load from other tenants | ≤ 0.58 cores in every kept Stage 2 unit and ≤ 0.97 in every kept Stage 3 unit, with one exception. oneMKL's own-thread 6-table batch showed 0.85–1.53 cores in all 11 attempts across its 4 runs (10 over the limit), and no other unit did. That consistency points to an accounting artifact of that run (for example kernel memory work it triggers) rather than other tenants, but it is unresolved. That run is not the reported oneMKL figure. Stage 1 ran before the accounting existed; it finished at 11:12, before the other tenant's CI started (11:15–11:26). |

## 7. What this does NOT prove yet

> **Read this before quoting any number above.**
>
> - **(a) No GPU-against-GPU race.** We did not run NVIDIA's QUDA library, the standard GPU code for these solves.
>   Building it needs `cmake`, which this machine does not have, and installing software here is not allowed. Our GPU
>   numbers are compared only with CPU codes. That shows what one graphics card does against 24 processor cores; it
>   does not show whether Bismuth's GPU code beats the best existing GPU code.
> - **(b) One machine only.** No multi-node MPI run. The real study splits each lattice across many connected nodes.
> - **(c) No Arm CPU or Hopper GPU test.** JUPITER Booster uses NVIDIA GH200 (Arm Grace CPUs, Hopper GPUs). We ran on an
>   x86 Intel desktop CPU and a consumer RTX 5080. Bismuth's fast CPU kernels are x86-only today. Its GPU code is
>   compiled for Hopper but was not run on one.
> - **(d) Parts of the workflow are left out.** No eigenvector generation (we did not compute Laplacian eigenvectors). No
>   disconnected diagrams, no glueball operators, no averaging over configurations and no mass fits.
> - **(e) Synthetic fields, not Knechtli's ensemble.** The gauge field is a rough, thermalized Em1-sized field from
>   Bismuth's own generator (plaquette 0.5546 per colour), not one of the group's 4,080 saved Em1 configurations, and it
>   has no physical meaning. The 200 vectors per time slice are **random orthonormal vectors, not Laplacian
>   eigenvectors**. The operators follow the γ × derivative × profile pattern but are not the paper's exact basis. The
>   1,300 × 1,300 row uses random matrices. Solver speed on real ensembles can differ.
> - **(f) The CPU and openQCD Step A lines are extrapolated** from 16 equations per case (solve only for openQCD). The
>   GPU lines are extrapolated from one full measured 800-equation slice per case, including projection.
> - **(g) openQCD was run, not tuned.** Standard SAP+GCR settings and the example deflation settings from its own
>   input file. An openQCD expert would probably make it faster. Its sources were 16 Gaussian random fields on the same
>   time slice, while Bismuth's were the first 16 distillation columns. The samples are matched in kind (single time
>   slice, same mass, tolerance and field), not bit for bit.
> - **(h) Shared, live server.** Other tenants' work ran on the same machine. Each kept unit's outside load is recorded
>   above; one discarded attempt shows how large the effect can be (openQCD 2.7× slower).

## 8. Words used in this report

| Word | Plain meaning |
|---|---|
| Equation | One solve of the Dirac equation `D x = b` for one source `b`. Each source is one "right-hand side" (RHS). |
| Time slice | All 24³ = 13,824 lattice sites at one time coordinate. The lattice has 48. |
| Distillation vectors | 200 orthonormal vectors per time slice that compress the quark source: 200 × 4 spins = 800 sources per slice. |
| Perambulator | The 800 × 800 matrix obtained by projecting the 800 solutions back onto the vectors at a sink time (`Vᴴ X`). |
| Forward / reverse | Perambulator from the source time to the sink time, and back again. A table needs both. |
| 441-entry table | Connected charmonium correlators for 21 sink × 21 source operators, each entry `−Tr(A·F·B·R)`. |
| Residual | `‖b − D x‖ / ‖b‖` with the full operator in 64-bit arithmetic. It measures how well an equation is solved. |
| γ₅-Hermiticity | An exact symmetry relating the forward and reverse perambulators; checking it tests both solves. |
| VmHWM / VRAM | Peak RAM held by a process / memory on the graphics card. |
| SAP+GCR | openQCD's standard solver: an iterative method (GCR) sped up by solving many small lattice blocks at once (SAP). |
| Deflated solver | openQCD's DFL_SAP_GCR: first builds a small set of approximate low modes (here about 70 s per configuration), then uses them to speed up every solve. |
| MPI rank | One of the 24 separate openQCD processes, each holding one piece of the lattice. |
| TFLOP | 10¹² floating-point operations. |
| SM clock | The clock speed of the GPU's compute units. |
| Cold / warm | First run in a fresh process (includes set-up) / a repeat with set-up already done. |

## 9. Reproduce

Set `KNECHTLI_BENCH_DIR` to the path to your copy of the `bismuth-knechtli-em1` benchmark directory.

```bash
cd "$KNECHTLI_BENCH_DIR" || exit 1
./run.sh stage1      # GPU slices (about 11 min)
./run.sh stage2      # Bismuth CPU + openQCD 2.4.3 samples (about 15 min on a quiet host)
./run.sh stage3      # tables: 3 rotated rounds, fresh process per engine (about 40 min)
python3 -I summarize.py results 200 && python3 -I project.py results
```

The raw logs (`results/*.log`, `results/runlog.txt`), discarded attempts (`results/stage2_contaminated/`,
`results/contaminated/`), inputs (`results/inputs.sha256`) and checksums (`results/artifacts.sha256`) are in the same folder.
The 3.4 GB `data/` folder holds the perambulators and table inputs.
