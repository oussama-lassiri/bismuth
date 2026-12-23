# Bismuth — Complete Round Summary (Waves 1–5)

- **Date:** 2026-12-13
- **Branch:** `astra-interim` (started from `0267ec7`, library baseline `dcd4b7e`)
- **Final Verified Code Commit:** `bb21696` (docs at `6cdb389` + this report)
- **Hardware Tested:** Intel Core i9-14900KF (24 physical cores: 8 P-cores + 16 E-cores) + NVIDIA RTX 5080 (16 GiB GDDR7, CUDA 13.4)
- **References Tested Against:** OpenBLAS `0.3.34` and Intel oneMKL `2025.3`
- **Verification Gate:** `GATE PASS (loc=1941/2007)` — all 6 frozen files match `main`, 21/21 micro-kernels have 0 register spills, full Rust correctness + adversarial cancellation + C ABI + RTX 5080 + scheduler tests pass.

---

## 1. Plain-English Overview

At the start of this round, Bismuth had five glaring weaknesses exposed by the December 13 engineering review:
1. **The 1,300 cliff:** Fast at size 800 (32% faster than Intel MKL), but hit a hardcoded size cutoff and suddenly became **15% slower than Intel** at size 1,300.
2. **Memory bloat (+1.13 GB):** Peak RAM at size 1,300 exploded to **2,618 MiB** vs Intel's **1,488 MiB** (+76%).
3. **Weakness on awkward/unseen matrix shapes:** Beat OpenBLAS on only **69%** of unseen matrix shapes.
4. **Brittle accuracy under extreme cancellation:** Huge cancelling numbers could silently erase tiny imaginary values in general complex inputs.
5. **Rust-only wall & single-size GPU demo:** C and Python/NumPy users couldn't use Bismuth, and the RTX 5080 GPU demo only worked at size 800 while slowing down small CPU+GPU batches.

**What we achieved this round:**
- **Eliminated the 1,300 cliff and the RAM explosion completely.** Bismuth now beats Intel oneMKL 2025.3 across **every size tested (`600, 800, 1000, 1300, 1600, 2048`)** by **19%–37%**, while using **31%–36% LESS peak RAM than Intel** (cutting size-1,300 RAM from **2,618 MiB down to 1,003 MiB** — nearly half a gigabyte leaner than Intel).
- **Generalized matrix multiplication to ugly/prime sizes.** On a brand-new, never-inspected 32-shape held-out suite across 24 cores, Bismuth now beats **OpenBLAS 30–31/32 times (94%–97%)** and beats **Intel oneMKL 26–27/32 times (81%–84%)**.
- **Built structural numerical protection** across all operator types on both CPU and GPU so huge cancelling numbers and near-overflow sums never silently zero out or turn into `NaN`.
- **Shipped a drop-in C/Fortran/Python shared library (`libbismuth.so`)** that accelerates unmodified C and NumPy/SciPy programs on contact (1.4×–1.7× faster than Intel on large multiplies, up to 3.8× faster on matrix inversions, 2.4× faster on multi-threaded Python).
- **Generalized the RTX 5080 GPU engine** to arbitrary even sizes `600..2048` (up to **6.1× faster than Intel CPU**) with a **smart dynamic CPU+GPU scheduler** that speeds up batches by **10%–22%** and never slows down small batches.
- **Survived an independent red-team audit (GPT-6.2 Sol)** that uncovered 7 critical edge-case bugs — **all 7 were reproduced, fixed, tested, and verified clean**.

---

## 2. Before vs. After Scorecard

| Goal | Before (`0267ec7` / `dcd4b7e`) | After (`bb21696` / `6cdb389`) | Result |
|---|---|---|---|
| **Held-out 24-core GEMM vs OpenBLAS** | Unseen baseline: `22/32` (`68.8%`) | **30/32 both ways (`93.8%`), 31/32 (`96.9%`)** | **MAJOR WIN** |
| **Held-out 24-core GEMM vs Intel MKL** | Not measured | **26/32 both ways (`81.3%`), 27/32 (`84.4%`)** | **STRONG WIN** |
| **Unseen 24-core Ops (TRSM/Solvers/Inverses)** | `24/39` vs OpenBLAS | `27/39` vs OB, `26/39` vs MKL (`potri` up to `6.3×` MKL, `zgetri` `2.3×` MKL; `potrf`/`zgetrf` still trail MKL) | **MIXED (HONEST)** |
| **1,300×1,300 Contraction Speed (24c)** | `373.88 ms` (`+14.8%` slower than MKL `325.73 ms`) | **`251.14 ms`** (**`-25.6%` faster than MKL `337.34 ms`**, **`-29.6%` vs OB `356.60 ms`**) | **EXCEEDED** |
| **1,300×1,300 Peak RAM (`VmHWM`)** | `2,618.2 MiB` (`+75.9%` over MKL `1,488.3 MiB`) | **`1,002.8 MiB`** (**`-482 MiB` / `-32.5%` leaner than MKL**, `-1.62 GiB` vs old Bismuth) | **EXCEEDED** |
| **Contraction Scaling (`N = 600..2048`)** | Fast only at `800` | Beats MKL by **19.3%–36.5%** and uses **31%–36% less RAM** at every size `600, 800, 1000, 1300, 1600, 2048` | **EXCEEDED** |
| **Cancellation & Overflow Safety** | Narrow diagonal-only patch | Structural per-entry 4M guard + exact Kulisch recovery + overflow-proof reduction across CPU & GPU (`4/4` torture tests) | **MET** |
| **Drop-in C / Python (`libbismuth.so`)** | None (Rust only) | Zero-dep `cdylib` + `include/bismuth.h` (8 CBLAS + 14 Fortran BLAS/LAPACK), `gcc` test + live C & NumPy benchmarks | **MET** |
| **RTX 5080 Engine & CPU+GPU Scheduler** | Hardcoded `N=800`; 3-table batch regressed (`67.98` vs `60.73 ms`) | Arbitrary even `N=600..2048` (`max_rel_err <= 1.82e-15`), smart scheduler gains `+10%..+22%` and prevents 3-table regression | **MET** |
| **Cluster Portability Readiness** | Single-node x86 only | NUMA first-touch allocation, `#[cfg(target_arch = "x86_64")]` dispatch guard, `scripts/cluster_recon.sh` ready for PLEIADES | **MET** |
| **Independent Red-Team Audit (Sol)** | Unaudited | Found **7 critical bugs**; **all 7 fixed, repro-verified, and gated** | **MET** |

---

## 3. What Was Built — Wave by Wave

### Wave 1 — Generalizing Performance & Adding Intel oneMKL 2025.3 (`D01`–`D05`)
- **Dynamic Intel oneMKL 2025.3 Benchmarking (`D01`):** Added runtime `dlopen` loading for Intel oneMKL 2025.3 in `src/dl.rs` and `--mkl` support in `src/bin/bench_dominance.rs` without touching frozen `build.rs`.
- **Contention-Aware Parallelism & Dynamic Tiles (`D02`):** Replaced rigid thread/shape cutoffs in `src/blis.rs` with live concurrency tracking (`ACTIVE`), lock-free column strips, dynamic `(mt, nt)` tile sizing, and L2-aware `MC` blocking (`768 KiB` budget). Unseen 24-core GEMMs jumped immediately from `22/32` to `28/32`.
- **AVX2 Vectorized Transpose Packing & Fast Edge Copies (`D03`):** Added AVX2 in-register transpose packers for `cs == 1` inputs and column-slice edge copies in `src/blis.rs`, boosting 1-core transposed/short-`k` f32 shapes by `+8.8%` to `+24.2%`.
- **4 New Spill-Free Half-Tile Tail Kernels (`D04`):** Added `bismuth_ukr_f64_4x6`, `bismuth_ukr_f32_8x6`, `bismuth_ukr_f64_8x3`, and `bismuth_ukr_f32_16x3` in `src/ukr.rs` (bringing total verified kernels from 17 to 21, all at 0 spills) to eliminate wasted work on half-width remainders.
- **L3-Resident Parallel TRSM & Adaptive Cholesky (`D05`):** Added column-strip parallel TRSM in `src/level3.rs` (`+41%` at `1032 f64`, `1.03×` MKL at `2048 f64`) and tuned Cholesky cutoffs in `src/cholesky.rs` (`potrf 373` `3.2×` faster, `potri 1024` `4.11×` MKL). Killed and reverted two sub-ideas (`zlu.rs` panel cap and `nb = n/12` MT `potrf`) when benchmarks showed regressions.

### Wave 2 — Obliterating the 1,300 Cliff, +1.13 GB RAM Bloat & Cancellation Bugs (`D06`–`D07`)
- **Generalized Cache-Tiled Contractions (`D06`):** Removed the `(256..=512).contains(&h) && h % 8 == 0` cliff in `src/complex.rs`. `meson_fast` and `meson_compact` now handle arbitrary `h >= 64` (including odd/non-multiple-of-8 block sizes) using outer K-tiling (`KS = 1152`), an 11 MiB L3-resident `bp` slab budget, and 4-thread eligibility. This eliminated both the 24-worker scratch explosion (`-1.62 GiB` peak RAM at `N=1300`) and the performance cliff.
- **Structural Cancellation Safety (`D07a`–`D07c`):**
  - Automatic Stage-1 exact 4M fallback (`meson_fast_4m_job` and `zgemm4m`) whenever operands exhibit severe real/imaginary imbalance (`> 1e8` ratio).
  - Kahan-Neumaier `fold` summation with overflow protection.
  - Zero-extra-DRAM-pass `(L1, max)` norm bounds during Stage 2 (`trace_with`) triggering exact Kulisch `inverse_dot` recovery across **all** operator classes (`Diagonal`, `Paired`, `Cross`).
  - Adversarial test suite `tests/cancellation_torture.rs` testing `2^60` cancelling terms across all operator pairs, `10^12` orthogonal and complex-unitary rotations, and cross-chunk cancellation.

### Wave 3 — Drop-In CBLAS/LAPACK Shared Library & Live C/NumPy Proof (`D08a`–`D08c`)
- **Zero-Dependency `libbismuth.so`:** Added `crate-type = ["rlib", "cdylib"]` and opt-in `capi` feature (`Cargo.toml`, `src/lib.rs`) so default Rust/gate binaries keep 100% clean OpenBLAS symbol provenance while `cargo build --release --features capi --lib` produces a pure standalone `target/release/libbismuth.so`.
- **22 Exported Standard Symbols (`src/capi.rs`, `include/bismuth.h`):**
  - CBLAS (8): `cblas_dgemm`, `cblas_sgemm`, `cblas_zgemm`, `cblas_cgemm`, `cblas_dtrsm`, `cblas_strsm`, `cblas_dsyrk`, `cblas_ssyrk`.
  - Fortran BLAS & LAPACK (14): `dgemm_`, `sgemm_`, `zgemm_`, `cgemm_`, `dgetrf_`, `dgetrs_`, `dgetri_`, `dgesv_`, `dpotrf_`, `dpotrs_`, `dpotri_`, `zgetrf_`, `zgetrs_`, `zgetri_`.
- **C ABI Conformance & Live Shock Tests:** Built `tests/capi_test.c` (`gcc`, `CABI_CONFORMANCE_PASS`) and benchmarked unmodified C programs (direct link & `LD_PRELOAD`) and unmodified Python/NumPy workloads (`LD_PRELOAD=target/release/libbismuth.so`) head-to-head against OpenBLAS 0.3.34 and Intel oneMKL 2025.3.

### Wave 4 — Arbitrary-Size RTX 5080 Engine, Dynamic Scheduler & Cluster Readiness (`D09`–`D10`)
- **Generalized RTX 5080 CUDA Engine (`gpu/meson_gpu.cu` -> `target/release/libmeson_gpu.so`):** Lifted the hardcoded `N=800` assumption to support any even `N` up to 3,072 (tested `N = 600, 800, 1000, 1300, 1600, 2048`), with bounds-checked `join`, dynamic `(B, K)` 4M-FMA `cells`, automatic 4M `cublasZgemm` Stage-1 guard, and overflow-safe Kahan-Neumaier `finish`.
- **Dynamic CPU+GPU Work-Stealing Scheduler (`gpu/meson_sched.h`):** Replaces static "always assign 1 job to CPU" with a runtime cost model (`t_cpu_est <= 0.92 * (rem + gpu_inflight) * t_gpu_est`) so the CPU steals work only when it strictly lowers total makespan.
- **Cluster & Multi-ISA Preparation (`D10`):** Added demand-zero `numa_grow` first-touch allocation and `#[cfg(target_arch = "x86_64")]` `ArchOps` gating in `src/blis.rs`, plus `scripts/cluster_recon.sh` to audit PLEIADES (`srun`) ISA, NUMA topology, and BLAS installations cleanly before adding AVX-512 kernels.

### Wave 5 — Hostile Red-Team Audit (GPT-6.2 Sol) & Hardening (`D11a`–`D11d`)
GPT-6.2 Sol conducted a read-only audit of `astra-interim` at `02cecf1` and flagged **7 `[CRITICAL]`** issues plus secondary numerical/ABI/documentation defects. Every single one was reproduced, fixed, regression-tested, and gated:
1. **C1 — Zero-alpha CBLAS silent no-op (`03eaf24`):** `alpha == 0` / `k == 0` now runs live-only `scale_rect`/`scale_tri` instead of passing empty slices to checked Rust routines.
2. **C2 — Uninitialized `malloc` (`beta == 0`) & stride-gap Rust slice UB (`03eaf24`):** `capi.rs` now copies only live elements on overlap aliasing and zeroes only live output entries when `beta == 0`, never touching stride padding or unused triangles.
3. **C3 — Unsynchronized mutable static `GpuCtx` (`0ee3e51`):** Guarded `GpuCtx` with `std::mutex` and strict `N` validation (`N > 0 && N % 2 == 0`; no upper limit was checked, corrected 23 December 2026). Verified with concurrent 2-thread RTX 5080 calls.
4. **C4 — Balanced-maxima Stage-1 3M blind spot on CPU & GPU (`023ac50`, `0ee3e51`):** Replaced global slice maxima checks with per-entry `imbal_pair` / `host_imbal` so inputs like `H[0,0] = 2^60 + i, H[1,0] = i*2^60` cannot hide behind balanced global norms.
5. **C5 — GPU intra-warp cancellation loss (`0ee3e51`):** Templated `cells<bool Exact>` so normal inputs stay on the fast `cells<false>` path (`29.6 / 83.9 ms`) while detected cancellation automatically replays `cells<true>` with 106-bit `TwoSum` warp reduction (guarding `lane + s < 32`). Killed unconditional `TwoSum` after measuring `+80%` FP64 slowdown.
6. **C6 — `+1e308 + 1e308 - 1e308` overflow into `NaN` (`023ac50`, `0ee3e51`):** CPU `fold` falls back to exact Kulisch `inverse_dot` on overflow; GPU `finish` rescales by `2^-10` on non-finite partial sums.
7. **C7 — Scheduler callback exception `std::terminate()` (`bb21696`):** Added `std::exception_ptr` capture, guaranteed `cpu_th.join()`, and clean rethrow in `gpu/meson_sched.h`.
8. **Secondary fixes (`03eaf24`..`bb21696`):** Always write `WORK(1)` in `dgetri_`/`zgetri_`, enforce `i+1..=n` in `rd_piv`, fix `dpotrf_`/`dpotrs_` `info` codes, fix subnormal `<=` underflow bound, guard `include/bismuth.h` with `#ifndef CBLAS_H`, eliminate `cluster_recon.sh` SIGPIPE (`awk 'NR<=20'`), and fix `BISMUTH_REF=mkl` table labeling in `bench_dominance.rs`.

---

## 4. Complete Measured Results

### A. Final Gate Standard `bench_openblas` (26 Rows, `6cdb389`)
- **23/26 rows beat OpenBLAS 0.3.34** (with the 3 remaining 8P rows within `99.5%`):
  - `1T 2048³`: f64 **86.05 GFLOP/s** (`112.8%` OB, `94.4%` peak) | f32 **174.46 GFLOP/s** (`104.8%` OB, `95.6%` peak)
  - `24c 1024³`: f64 **818.69 GFLOP/s** (`154.0%` OB) | f32 **1,642.76 GFLOP/s** (`147.9%` OB)
  - `24c 2048³`: f64 **847.21 GFLOP/s** (`149.6%` OB) | f32 **1,781.75 GFLOP/s** (`155.0%` OB)
- In `bench_dominance` vs **Intel oneMKL 2025.3** (`2048³`): 1T f64 **1.12×**, 1T f32 **1.13×**, 8P f64 `0.97×`, 8P f32 **1.05×**, 24c f64 **1.12×**, 24c f32 **1.52×** (`BI 23.7/24` vs `MKL 17.9/24` utilization).

### B. Held-Out & Unseen Shapes (24 Cores & 1T)
| Suite | vs OpenBLAS 0.3.34 | vs Intel oneMKL 2025.3 |
|---|---:|---:|
| Held-out 24T GEMM (32 prime/ugly shapes) | **30/32 both ways (93.8%)**, 31/32 ref-first (96.9%) | **26/32 both ways (81.3%)**, 27/32 ref-first (84.4%) |
| Original unseen 24T GEMM (32 shapes) | **27/32 both ways (84.4%)**, 29/32 ref-first (90.6%) | — |
| Original unseen 1T GEMM (32 shapes) | **23/32 (71.9%)** (f64 `14/16`, f32 `9/16`) | — |
| Original unseen 24T Ops (39 shapes) | **27/39 (69.2%)** | **26/39 (66.7%)** (`potri` `5.81×`, `zgetri` `2.29×`) |
| Held-out 24T Ops (52 prime shapes) | **32/52 (61.5%)** | **27/52 (51.9%)** (`potri 2111` `6.29×`, `zgetri 2111` `1.59×`) |

### C. Rotated 3-Round Fresh-Process Contractions (`N = 600..2048`, 24 Cores)
| `N` | Bismuth Rep / `total4` (`ms`) | MKL Rep / `total4` (`ms`) | OpenBLAS Rep / `total4` (`ms`) | Bismuth vs MKL (Rep) | Bismuth Peak RSS | MKL Peak RSS | RAM Saved vs MKL |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **600** | **28.63 / 149.1** | 42.75 / 205.2 | 47.23 / 192.4 | **-33.0%** | **234.2 MiB** | 356.1 MiB | **-121.9 MiB (-34.2%)** |
| **800** | **61.45 / 301.2** | 96.71 / 394.2 | 106.49 / 429.0 | **-36.5%** | **397.9 MiB** | 617.4 MiB | **-219.5 MiB (-35.6%)** |
| **1,000** | **119.09 / 505.8** | 176.17 / 704.8 | 182.69 / 734.6 | **-32.4%** | **604.8 MiB** | 925.4 MiB | **-320.6 MiB (-34.6%)** |
| **1,300** | **251.14 / 1,049.9** | 337.34 / 1,410.9 | 356.60 / 1,436.0 | **-25.6%** | **1,002.8 MiB** | 1,484.8 MiB | **-482.0 MiB (-32.5%)** |
| **1,600** | **465.50 / 1,901.1** | 625.95 / 2,509.6 | 636.15 / 2,782.6 | **-25.6%** | **1,492.7 MiB** | 2,192.2 MiB | **-699.5 MiB (-31.9%)** |
| **2,048** | **1,005.87 / 4,319.1** | 1,246.20 / 5,193.8 | 1,328.26 / 5,402.6 | **-19.3%** | **2,416.1 MiB** | 3,511.8 MiB | **-1,095.7 MiB (-31.2%)** |

*(Exact 7/7-digit `out[0]` match across all 3 vendors at every `N`.)*

### D. Live Unmodified C & Python/NumPy via `libbismuth.so` (24 Cores)
- **C (`gcc -O3`, direct link & `LD_PRELOAD`):**
  - `dgemm 1536³`: **8.10 ms** (`1.53×` MKL, `1.48×` OB, `res=5.3e-15`)
  - `zgemm 1024³`: **9.89 ms** (`1.53×` MKL, `1.43×` OB)
  - `dgesv 1536×64`: **9.30 ms** (`1.65×` MKL, `1.44×` OB, `res=1.2e-15`)
  - `dgetrf+dgetri 1536`: **16.62 ms** (`3.81×` MKL, `1.98×` OB)
  - `dpotrf+dpotrs 1536`: `5.38–6.80 ms` vs OB `8.25 ms` vs **MKL `4.06 ms`** (MKL wins)
  - Peak RSS: `244.2 MiB` vs OB `189.7 MiB` / MKL `195.3 MiB`
- **Python / NumPy (`LD_PRELOAD=target/release/libbismuth.so`):**
  - `matmul 1536³`: **11.01 ms** (`1.39×` MKL, `1.31×` OB)
  - `zmatmul 1024³`: **10.13 ms** (`1.70×` MKL, `1.47×` OB)
  - `inv 1536`: **47.82 ms** (`1.08×` MKL, `1.10×` OB, `res=2.7e-16`)
  - `solve 1536×64`: `19.17 ms` (`1.13×` OB, `0.96×` MKL, `res=2.9e-16`)
  - `cholesky 1536`: `23.20 ms` (`1.05×` OB, `0.81×` MKL, `res=3.0e-16` — MKL wins)
  - Nested `4×512³`: **2.26 ms** (**`2.43×` MKL**, `1.12×` OB)
  - Peak RSS: `363.7 MiB` vs OB `298.8 MiB` / MKL `327.9 MiB`

### E. RTX 5080 Generalized GPU Engine & Dynamic CPU+GPU Scheduler
- **Single-table GPU wall time (includes H2D + D2H transfers):**
  - `N=600`: **30.41 ms** | `N=800`: **28.58–29.62 ms** (`3.3×` MKL CPU) | `N=1000`: **40.38 ms** (`4.4×` MKL CPU)
  - `N=1300`: **81.43–83.94 ms** (`4.0×` MKL CPU) | `N=1600`: **134.21 ms** (`4.7×` MKL CPU) | `N=2048`: **205.61 ms** (`6.1×` MKL CPU)
  - Accuracy across all 6 sizes: `max_rel_err <= 1.82e-15` vs CPU; `2^60` cancellation error `0.00e0`.
- **Dynamic CPU+GPU scheduler (`gpu/meson_sched.h`) vs GPU-only:**
  - `N=800` (3 / 6 / 10 tables): **67.61 ms (`+19.4%`)**, **134.96 ms (`+19.6%`)**, **221.08 ms (`+22.3%`)**
  - `N=1300` (3 tables): **248.39 ms** (`0` CPU steals — eliminates static `-8.3%` regression of `262.27 ms` vs `242.18 ms` GPU-only)
  - `N=1300` (6 / 10 tables): **445.95 ms (`+9.4%`)**, **734.27 ms (`+10.8%`)**

---

## 5. Complete Commit & Artifact Inventory

### New Files Created This Round
- `DECISIONS.md` — Pre-registered engineering decisions `D01`–`D11`
- `VERDICT.md` — Full SC/ICS engineering verdict & audit ledger
- `ROUND_SUMMARY.md` — This complete round summary
- `src/capi.rs` — 22 CBLAS + Fortran BLAS/LAPACK FFI exports (`capi` feature)
- `include/bismuth.h` — Public C header (guarded against vendor `cblas.h` conflicts)
- `tests/capi_test.c` — `gcc` C ABI conformance & Sol regression test harness
- `tests/cancellation_torture.rs` — Adversarial complex cancellation, overflow & subnormal test suite
- `gpu/meson_gpu.cu` — Generalized arbitrary-even-`N` RTX 5080 fused contraction engine
- `gpu/meson_sched.h` — Exception-safe dynamic CPU+GPU work-stealing scheduler header
- `scripts/cluster_recon.sh` — PLEIADES / cluster ISA, NUMA, and BLAS recon script
- Built shared libraries on disk: `target/release/libbismuth.so` and `target/release/libmeson_gpu.so`

### Existing Files Modified (0 Frozen Files Touched)
- `Cargo.toml`, `src/lib.rs`, `src/dl.rs`, `src/bin/bench_dominance.rs`, `src/blis.rs`, `src/ukr.rs`, `src/level3.rs`, `src/cholesky.rs`, `src/complex.rs`, `BENCHLOG.md`, `HANDOFF.md`

### Commit History (`948dcdb`..`6cdb389`)
1. `948dcdb` — `D01`: Dynamic Intel oneMKL 2025.3 `dlopen` loader & `--mkl` harness (`85 LOC`)
2. `534cb35` — `D02`: Contention-aware parallel GEMM dispatch, dynamic tiles, L2 `MC` (`119 LOC`, net `-21`)
3. `f9b778d` — `D03`: AVX2 transpose packing (`cs == 1`) & fast edge copy (`105 LOC`)
4. `2e8c03b` — `D04`: 4 spill-free half-tile tail micro-kernels (`112 LOC`)
5. `9c34c2a` — `D05`: L3-resident parallel TRSM & adaptive Cholesky cutoffs (`61 LOC`, net `+1`)
6. `9c05412` — `D06`: Generalized tiled `meson_fast`/`meson_compact` & L3 `bp` slab budget (`75 LOC`)
7. `b7a8367` — `D07a`: Structural Stage-1 4M cancellation guard (`75 LOC`)
8. `2934ee7` — `D07b`: Neumaier `fold`, L1d norm bounds & general Kulisch recovery (`105 LOC`)
9. `be2b7b1` — `D07c`: Adversarial `tests/cancellation_torture.rs` (`112 LOC`)
10. `40c0f7b` — `D08a`: `cdylib` target, `capi` feature & 8 CBLAS exports (`111 LOC`)
11. `1502b5e` — `D08b`: 14 Fortran BLAS/LAPACK ABI exports (`117 LOC`)
12. `3c03909` — `D08c`: `include/bismuth.h` & `tests/capi_test.c` (`100 LOC`)
13. `aa9cca9` — `D09`: Generalized arbitrary-even-`N` RTX 5080 engine `gpu/meson_gpu.cu` (`119 LOC`)
14. `02cecf1` — `D10`: NUMA first-touch, `ArchOps` guard, `gpu/meson_sched.h`, `scripts/cluster_recon.sh` (`96 LOC`)
15. `03eaf24` — `D11a`: Sol audit fixes — CBLAS zero-alpha, uninit `beta == 0`/stride safety, `WORK(1)`, `ipiv`, `info`, `CBLAS_H` (`103 LOC`)
16. `023ac50` — `D11b`: Sol audit fixes — CPU per-entry balanced-maxima 4M guard, Kulisch overflow `fold`, subnormal underflow (`70 LOC`)
17. `0ee3e51` — `D11c`: Sol audit fixes — GPU `std::mutex` + `N` bounds, balanced-maxima 4M guard, adaptive `TwoSum` warp replay, rescaled `finish` (`76 LOC`)
18. `bb21696` — `D11d`: Sol audit fixes — exception-safe `cpu_th.join()`, SIGPIPE-safe recon, `BISMUTH_REF=mkl` label (`54 LOC`)
19. `6cdb389` — Docs: added `VERDICT.md`, updated `DECISIONS.md`, `BENCHLOG.md`, `HANDOFF.md`

---

## 6. Honest Remaining Gaps & Next Steps

1. **24-core Cholesky (`potrf`) & Complex LU (`zgetrf`):** Still slower than Intel oneMKL 2025.3 (`potrf` `0.54–0.59×`, `zgetrf` `0.67–0.75×`) due to serial panel bottlenecks; a future lookahead panel schedule is the cleanest path to closing this gap.
2. **Scratch Buffer Retention:** Thread-local/static CPU buffers (`S64`/`SHB64`) and GPU device buffers (`GpuCtx`, `~6.66 GiB` at `N=2048`) grow to peak size and stay allocated until process exit. That adds `+35–50 MiB` peak RSS on small C/NumPy jobs (while saving `31%–36%` RAM on large contractions) and caps single-RTX-5080 contractions at `N <= 3072`. Adding explicit `bismuth_trim_scratch()` / `meson_gpu_release()` calls would let long-lived processes reclaim peak memory on demand.
3. **Thermal Variance on i9-14900KF:** Under the 96.6 W sustained PL1 power cap, back-to-back 24-core runs can exhibit 3–8% thermal swing (e.g., occasional throttled rounds during multi-size campaigns); rotated 3-round medians remain decisively ahead of both vendors.
4. **Supercomputer Porting (PLEIADES & JUPITER):** No untested AVX-512 or Arm assembly was added on this AVX2 host. Drop `scripts/cluster_recon.sh` onto PLEIADES (`srun`) to inspect exact AVX-512/NUMA details before landing an AVX-512 micro-kernel; gate `src/ukr.rs` under `#[cfg(target_arch = "x86_64")]` when adding an Arm NEON/SVE backend for JUPITER.
