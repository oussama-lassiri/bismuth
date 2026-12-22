# SPEC.md: bismuth (FROZEN)

Frozen at Phase 0 on 2026-12-11. Only the owner edits this file, on `main`; `scripts/gate.sh` rejects
any branch that changes it. All numbers below were measured on this host on 2026-12-11.

## 1. Host silicon (measured)

| Item | Value |
|---|---|
| CPU | Intel Core i9-14900KF (Raptor Lake-S Refresh), family 6, model 183, stepping 1 |
| Cores | 24 physical / 32 logical: **8 P-cores** (Raptor Cove, HT, CPUs 0-15, siblings 2c/2c+1) + **16 E-cores** (Gracemont, CPUs 16-31, no HT) |
| Clocks (`cpuinfo_max_freq`) | P: **5.7 GHz** on CPUs 0-11, **6.0 GHz** on CPUs 12-15 (Thermal Velocity Boost), base 3.2. E: **4.4 GHz**, base 2.4. Governor `powersave` (intel_pstate HWP), turbo on |
| Clock under load (sysfs, 100 ms samples during OpenBLAS 1T DGEMM) | CPU 4: 5.70 GHz · CPU 12: 6.00 GHz · CPU 16: 4.40 GHz |
| P-core caches | L1d **48 KiB** 12-way · L1i 32 KiB · L2 **2 MiB** 16-way (per core) |
| E-core caches | L1d **32 KiB** · L1i 64 KiB · L2 **4 MiB** shared by each 4-core cluster (16-19, 20-23, 24-27, 28-31) |
| L3 | **36 MiB** 12-way, shared by all cores |
| Cache line | 64 B |
| Vector ISA | sse4_2, **avx, avx2, fma**, f16c, avx_vnni, bmi2. **No avx512f, no avx512fp16** (fused off on Raptor Lake); no NEON (x86_64) |
| Registers for kernels | 16 ymm (256-bit) |
| OS / toolchain | Ubuntu 24.04.5, kernel 6.8; rustc/cargo 1.100.1; objdump 2.42; cargo-show-asm 0.2.65 |

## 2. Theoretical peak

`peak = sum over cores (clock_GHz x FMA_units x lanes x 2)`

| Core | FMA units x width | f64 FLOP/cycle | f32 FLOP/cycle |
|---|---|--:|--:|
| P (Raptor Cove) | 2 x 256-bit (ports 0, 1) | 2 x 4 x 2 = **16** | 2 x 8 x 2 = **32** |
| E (Gracemont) | 2 x 128-bit (a 256-bit op issues as two halves) | 2 x 2 x 2 = **8** | 2 x 4 x 2 = **16** |

| Configuration | f64 GFLOP/s | f32 GFLOP/s |
|---|--:|--:|
| **1 P-core, CPU 4 @ 5.7 GHz** (1T bench default) | **91.2** | **182.4** |
| 1 P-core, CPU 12-15 @ 6.0 GHz | 96.0 | 192.0 |
| 1 E-core @ 4.4 GHz | 35.2 | 70.4 |
| 8 P-cores (6 x 5.7 + 2 x 6.0 GHz) | 739.2 | 1478.4 |
| **All 24 physical cores** (8P + 16E) | **1302.4** | **2604.8** |

Assumptions:
- an FMA counts as 2 FLOP;
- each CPU runs at its own `cpuinfo_max_freq`; the bench reads it from sysfs;
- no AVX-512.

Multi-core peaks are upper bounds, because under all-core AVX2 load the package power limit pulls
clocks below single-core turbo.

Check of the model: OpenBLAS 1T DGEMM 2048³ reaches 83.3% of peak on CPU 4, 83.5% on CPU 12 at
6.0 GHz, and 86.0% on E-core CPU 16. All three sit inside the healthy 75-92% band, so the FLOP/cycle
figures above hold for both core types.

## 3. OpenBLAS runtime identity (the reference)

| Item | Value |
|---|---|
| `openblas_get_corename()` | `HASWELL` |
| `openblas_get_config()` | `OpenBLAS 0.3.34 NO_LAPACK NO_LAPACKE NO_AFFINITY HASWELL MAX_THREADS=32` |
| Library | `~/.local/opt/openblas-0.3.34/lib/libopenblas_haswellp-r0.3.34.so` (linked with rpath; `~/.local/lib/libopenblas.so` symlinks to it) |
| Provenance | Upstream release v0.3.34 (2026-07-16), built from source on this host: `make NOFORTRAN=1 NO_LAPACK=1 USE_OPENMP=0 NUM_THREADS=32` (pthreads, target auto-detected as HASWELL). **Not the Ubuntu package**: that package is 0.3.26, needs sudo, and would flip the system-wide `libblas.so.3` alternative on a live server. |
| Discovery | `build.rs`: `OPENBLAS_LIB_DIR`, then `pkg-config openblas`, then standard paths (distro, `/opt/OpenBLAS/lib`, `~/.local/lib`). Linked into test and bin targets only. |

## 4. Benchmark protocol (`src/bin/bench_openblas.rs`)

- Shapes are `m x n x k`, column-major, NoTrans/NoTrans, alpha = beta = 1, f64 and f32.
  GFLOP/s = 2mnk / median time.
- Each suite runs in a fresh child process. `OPENBLAS_NUM_THREADS=n` and `openblas_set_num_threads(n)`
  are both set, and the run panics unless `openblas_get_num_threads() == n`. Every thread is pinned
  with `sched_setaffinity`.
- 1T suites run on CPU 4 (override: `BISMUTH_PIN_1T`). Multi-thread suites use one logical CPU per
  physical core: CPUs `0,2,..,14` (P), plus `16-31` (E) for the 24-core suite.
- Warmup is at least 100 ms. Fast calls are batched to at least 200 µs per sample; the median comes
  from at least 7 samples or 0.4 s, or from 3 samples when a call takes over 0.2 s.
- Buffer sets larger than L2 rotate across enough copies to exceed 2 x L3 (72 MiB), so every call
  starts cold. Small shapes stay hot.
- Suites:
  - small: 16³, 32³, 64³;
  - skinny: 4096x16x64, 16x4096x64, 1024x32x1024;
  - large 1T: 512³, 1024³, 2048³;
  - large on 24 cores: 1024³, 2048³;
  - large on 8 P-cores (extra hybrid reference): 1024³, 2048³.
- Noise: 1T rows repeat within 1%. On this live server one in four multi-thread runs dipped 17%
  (8P 2048³ f64: 488 vs 588 GFLOP/s), so a multi-thread verdict needs the median of 3 runs.

## 5. Frozen targets

| Target | Rows | Requirement |
|---|---|---|
| T1 | Large 1T (512³-2048³) | >= **105% of OpenBLAS** and >= **85% of theoretical peak** |
| T2 | Small and Skinny (1T) | **2x-5x OpenBLAS** |
| T3 | Large multi-thread (all physical cores) | >= **110% of OpenBLAS** |

### Feasibility against measured peak (1T peak: 91.2 f64 / 182.4 f32 GFLOP/s)

| Row | OpenBLAS f64 | needed f64 (% of peak) | OpenBLAS f32 | needed f32 (% of peak) |
|---|--:|--:|--:|--:|
| T1 2048³ (105%) | 75.98 | 79.8 (**87.5%**) | 166.37 | 174.7 (**95.8%**) |
| T1 512³ (105%) | 73.63 | 77.3 (84.8%; the 85% floor rules) | 165.84 | 174.1 (95.5%) |
| T2 16³ (2x) | 42.95 | 85.9 (94%) | 69.47 | 138.9 (76%) |
| T2 32³ (2x) | 59.13 | 118.3 (**130%, impossible**) | 113.07 | 226.1 (**124%, impossible**) |
| T2 64³ (2x) | 62.88 | 125.8 (**138%, impossible**) | 132.58 | 265.2 (**145%, impossible**) |
| T2 4096x16x64 (2x) | 42.85 | 85.7 (94%) | 104.37 | 208.7 (**114%, impossible**) |
| T2 16x4096x64 (2x) | 35.81 | 71.6 (79%) | 104.77 | 209.5 (**115%, impossible**) |
| T2 1024x32x1024 (2x) | 54.33 | 108.7 (**119%, impossible**) | 108.13 | 216.3 (**119%, impossible**) |
| T3 24-core 2048³ (110%) | 575.3 | 632.9 (48.6%) | 1161.5 | 1277.6 (49.0%) |

OpenBLAS 0.3.34 single-threaded already runs small and skinny shapes at 38-73% of peak. T2 at 2x is
therefore above theoretical peak on 9 of the 12 rows. T1 for f32 needs 95.8% of peak, and T3 is
easy against the 24-core figure because OpenBLAS loses throughput on the hybrid split: 8 P-cores alone
reach 588 GFLOP/s. Section 8 lists these as owner decisions. Until the owner amends this section,
the targets stand as written and no agent may reinterpret them.

## 6. Architecture rules

1. **BLIS 5-loop in clean Rust:** `JC (NC) -> PC (KC) -> pack B -> IC (MC) -> pack A -> JR (NR) -> IR (MR)`.
   In this driver `unsafe` is confined to the micro-kernels, the SIMD packing routines, calls that need a
   checked CPU feature, and the pointer arithmetic around them: packed buffers, edge tiles, and the
   separate tiles of C that workers write. The rest is safe Rust. Code outside the driver follows the
   `// SAFETY:` rule in `AGENTS.md` section 7.
2. **Micro-kernel:** a tiny, spill-free `unsafe` function. The tuned kernels use `core::arch` intrinsics
   under `#[target_feature(enable = "avx2,fma")]`; `src/blis/wide/` adds AVX-512F (with the `avx512` or
   `capi` feature), NEON, VSX and RVV kernels. The backend is selected at runtime by CPU feature
   detection, and the portable scalar driver built on `reference.rs` stays the fallback. The VSX and RVV
   kernels are written in inline `asm!`; the others escalate to it only after the first spill that
   intrinsics cannot remove.
3. **Kernel naming, required by the gate:** every micro-kernel has a name starting with `bismuth_ukr_`
   (for example `bismuth_ukr_f64_8x6`) and is `#[inline(never)]`. The gate disassembles each
   `bismuth_ukr_*` symbol and fails it on any vector register next to an `[rsp]`/`[rbp]` operand. A
   kernel defined in `src/` but missing from the bench binary also fails.
4. **Locked public API:** `gemm_f64` / `gemm_f32(layout, transa, transb, m, n, k, alpha, a, lda, b,
   ldb, beta, c, ldc)` with `Layout::{ColMajor, RowMajor}` and `Transpose::{NoTrans, Trans}`, using
   CBLAS semantics (`beta == 0` never reads C; `alpha == 0` never reads A or B; minimal BLAS slice
   lengths).
5. **No dependencies** (std/core only). `src/reference.rs` is never deleted.

## 7. Correctness contract (`tests/correctness.rs`, frozen)

bismuth is compared with OpenBLAS on:
- every edge dimension (1 … 513) in every position;
- all 4 transposes x 2 layouts;
- all 16 alpha x beta pairs from {0, 1, -1, 2.37};
- distinct non-minimal lda/ldb/ldc;
- shapes up to 513³.

The tolerance is `eps * sqrt(k) * (|A|max |B|max |alpha| + |C0|max |beta|)`, with eps 1e-12 (f64) and
1e-4 (f32), where `|X|max` is the largest absolute entry. Every `beta == 0` case starts from an
all-NaN C and must end with no NaN. C's padding must stay bit-identical, and A/B padding is NaN.
Phase 0 worst observed error/tolerance: 2.8e-3 (f64), 1.8e-2 (f32).

## 8. Open owner decisions (raised at Phase 0)

1. **T2 is above peak** on 9/12 rows (section 5). Options:
   - restate T2 relative to peak;
   - compare against OpenBLAS's default multi-threaded small-shape path (where "2-5x" usually comes from);
   - lower the multiplier.
2. **T1 f32** needs 95.8% of peak. Keep it, or make the f32 bar 100% of OpenBLAS.
3. **T3 reference:** the 24-core OpenBLAS (575 GFLOP/s, hybrid-crippled), the 8 P-core OpenBLAS
   (588), or the best of the two.
4. **Row 1** is the naive `reference.rs` compiled for baseline x86-64. LLVM auto-vectorizes its NN
   inner loop to SSE2, so Row 1 is naive code, not strictly scalar instructions.
