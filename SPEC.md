# SPEC.md: bismuth (FROZEN)

Frozen at Phase 0 on 2026-12-11. Only the owner edits this file, on `main`; `scripts/gate.sh` rejects
any branch that changes it. All numbers below were measured on this host, on 2026-12-11 unless another
date or BENCHLOG row is given.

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

Set by the owner on 2026-12-22 for the GEMM suites of section 4 on this host. They are minimums that
protect the current lead, not goals.

| Target | Rows | Requirement |
|---|---|---|
| T1 | Large 1T (512³-2048³) | f64 >= **105% of OpenBLAS**, f32 >= **100%**; both >= **85% of theoretical peak** |
| T2 | Small and Skinny (1T) | every row >= **105% of OpenBLAS**; geometric mean of the 12 rows >= **120%** |
| T3 | Large on 24 cores | 2048³ >= **130%** of the better OpenBLAS result on 24 cores or 8 P-cores; 1024³ >= **110%** of OpenBLAS on 24 cores |

- A verdict uses the medians of three complete runs on a quiet host. `scripts/targets.py` computes it.
- T3 at 2048³ takes the better OpenBLAS result because OpenBLAS loses throughput on the hybrid split:
  575 GFLOP/s on 24 cores against about 588 on 8 P-cores (f64, 2026-12-11).
- The 8 P-core rows have no target. Bismuth reached 94.5-98.8% of OpenBLAS there in the three-run medians
  of 2026-12-11, and the attempts since then have not closed the gap reliably.

These targets replace those of Phase 0. That T2 asked for 2x-5x OpenBLAS, but OpenBLAS already runs these
shapes at 38-73% of peak, so 2x is above theoretical peak on 9 of the 12 rows.

| Medians of the gate runs in BENCHLOG rows 267-269 (busy host) | Lowest | Highest |
|---|--:|--:|
| T1 f64, % of OpenBLAS | 108.4% | 111.4% |
| T1 f32, % of OpenBLAS | 102.1% | 106.5% |
| T2, % of OpenBLAS (geometric mean 125.0%) | 106.8% | 143.9% |
| T3 2048³, % of the better OpenBLAS result | 146.9% | 168.1% |
| T3 1024³, % of OpenBLAS on 24 cores | 115.7% | 192.8% |

The busy host also slowed OpenBLAS. Against its quiet results of 2026-12-11 the same Bismuth medians meet
every target except one: 512³ f32 on one core reaches 98.8% of the 100% it needs. The closest others are
1024³ and 2048³ f32 on one core (100.7% and 101.0%), 1024x32x1024 (105.6% f64, 105.7% f32) and, on
24 cores, 1024³ f32 (112.6%) and 2048³ (137% f64, 134% f32). Three runs on a quiet host have to settle
these rows.

Only the owner amends this section, and no agent may reinterpret the targets.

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

## 8. Owner decisions (raised at Phase 0)

1. **T2, T1 f32 and the T3 reference** were settled on 2026-12-22 (section 5).
2. **Row 1**, still open, is the naive `reference.rs` compiled for baseline x86-64. LLVM auto-vectorizes
   its NN inner loop to SSE2, so Row 1 is naive code, not strictly scalar instructions.
