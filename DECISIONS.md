# DECISIONS.md: Pre-Registered Engineering Decisions

Every self-chosen optimization, pivot, or architectural change is pre-registered here before editing code.

### D01: Dynamic Intel oneMKL 2025.3 Loader & Unseen/Held-Out Triage Harness
- Trigger: Need head-to-head rotated measurements against BOTH OpenBLAS 0.3.34 and Intel oneMKL 2025.3 across standard, unseen (64 GEMM + 78 ops), and held-out suites without touching frozen `build.rs`.
- Choice: Add `Lib::mkl()` via `dlopen` (`RTLD_LOCAL`) in bench-only `src/dl.rs` (with `MKL_THREADING_LAYER=GNU`, `MKL_Set_Dynamic(0)`, `MKL_Set_Num_Threads`) and wire `--mkl` / `unseen` / `heldout` into `bench_dominance`, rather than linking MKL statically or editing `build.rs`.
- Roofline math: Benchmark/measurement infrastructure only; zero runtime overhead in `bismuth` library code.
- Scope & Risk: `src/dl.rs`, `src/bin/bench_dominance.rs` (separate `<= 120 LOC` commits); zero frozen files touched, zero changes to `Lib::blas()`/`Lib::lapack()` defaults when `BISMUTH_REF` is unset.
- Kill criterion: Any failure in `scripts/gate.sh` or mismatch in MKL thread count / numerical reference checks forces immediate revert.
- Outcome: KEPT (gate PASS loc=685/720, diff 85 LOC; MKL 2025.3 baseline captured across 1T/8P/24c)

### D02: Contention-Aware Parallel Dispatch, Dynamic Tile Sizing & L2-Aware MC in `src/blis.rs`
- Trigger: Unseen 24T GEMM losses (`53x176x202` 0.42x, `393x137x339` 0.60x, `843x712x31` 0.87x, `194x213x76` 0.88x) caused by `work >> 21` + 1T `probe` throttling solo callers, fixed 48x48 tiles starving 24 cores, and fixed `MC=288` causing extra B passes on f32 `318x1135x1121`.
- Choice: Track live concurrency via `ACTIVE: AtomicUsize` (full threads + parallel pack when solo; throttle only under true concurrency), choose `(mt, nt)` and pack chunk size dynamically to feed all threads, replace the allocating 4-band copy path with zero-alloc direct column-strip / shared-pack dispatch, and compute `MC` cap from an L2-resident budget (`768 KiB / (kb * sizeof(T))`, clamped to `288..512`). Rejected adding more shape-specific `if` cutoffs.
- Roofline math: Eliminating 1T `s=0` packing + 8-thread cap on 16M-64M shapes restores 3x core utilization (+50-100%); L2-sized `MC` halves B L2-misses on `288 < m <= 512` f32 (+4-8%).
- Scope & Risk: `src/blis.rs` only, <= 100 changed LOC; preserves exact K-blocking and `nested`/`nested1` contention behavior.
- Kill criterion: Any gate failure, regression > 2% on `bench_openblas` 1T/8P/24c or `nested`/`nested1`, or failure to improve unseen 24T GEMM win rate forces immediate revert.
- Outcome: KEPT (gate PASS loc=790/805, commit 119 LOC net -21; 24T unseen GEMMs jumped 22/32 -> 28/32, +31% to +133% on rectangular/medium shapes, zero bench_openblas regression)

### D03: AVX2 Vectorized Transpose Packing (`cs == 1`) & Fast Edge Copy in `src/blis.rs`
- Trigger: 1T unseen GEMM losses on transposed/NoTrans-B/short-k shapes (`53x176x202` f32 0.77x, `273x221x21` f32 0.76x / f64 0.91x, `194x213x76` f32 0.87x, `393x137x339` f32 0.94x, `804x519x30` f32 0.91x) where `stream_pack` with `cs == 1` executes scalar W-way strided gathers per k-step and `serial` copies edge C tiles element-by-element.
- Choice: Add AVX2 in-register 8x8 f32 / 4x4 f64 / 4x6 f32 / 4x6 f64 transpose packers inside `stream_pack` (under `cs == 1`) and column-slice edge copy for `!TRI` in `serial()`, rather than adding specialized direct kernels for every transpose combo.
- Roofline math: Packing `cs == 1` accounts for 15-35% of wall time at `k = 21..202`; 4-8x wider SIMD loads and sequential vector stores cut packing cycles by ~3-5x (+5-20% net GFLOP/s on short-k and transposed GEMMs).
- Scope & Risk: `src/blis.rs` only, <= 95 changed LOC; zero API/numerical changes (bit-identical packing layout).
- Kill criterion: Any test/gate failure or < +3% gain on target 1T transposed/short-k unseen GEMMs forces immediate revert.
- Outcome: KEPT (gate PASS loc=895/910, commit 105 LOC; 24T unseen GEMMs 28/32 both ways / 30/32 ref-first, 1T transposed/short-k f32 +8.8% to +24.2%, 16x4096x64 f32 167 GFLOP/s)

### D04: Spill-Free Half-Tile Packed Tail Kernels (`4x6`/`8x6`, `8x3`/`16x3`) in `src/ukr.rs` + `src/blis.rs`
- Trigger: Remaining 1T unseen GEMM losses (`53x176x202` f32 0.84x, `194x213x76` f32 0.91x, `183x183x183` f32 0.94x, `393x137x339` f32 0.91x, `804x519x30` f32 0.93x) waste 5-24% FLOPs running full 16x6 / 8x6 micro-kernels on `mr <= MR/2` or `nr <= 3` edge panels plus stack-tile copies.
- Choice: Add 4 compact, 0-spill half-tile kernels (`bismuth_ukr_f64_4x6`, `bismuth_ukr_f32_8x6`, `bismuth_ukr_f64_8x3`, `bismuth_ukr_f32_16x3`) that read the existing packed A/B panels directly (zero packing format changes) and write directly to C when `mr == MR/2` or `nr == 3`. Rejected adding a separate packing layout for tails.
- Roofline math: Halves FMA count on `mr <= MR/2` (50% of arbitrary `m`) and `nr <= 3` (50% of arbitrary `n`); cuts `53x176x202` f32 compute by ~12% and `183^3`/`194x213x76`/`804x519x30` by ~5-10% with <= 11 ymm live (0 spills).
- Scope & Risk: `src/ukr.rs` (~45 LOC) + `src/blis.rs` (~30 LOC), <= 85 changed LOC total; exact fused epilogue matches `8x6`/`16x6` bit-for-bit.
- Kill criterion: Any register spill in gate step 6, correctness failure, or < +3% gain on target 1T edge-heavy unseen GEMMs forces immediate revert.
- Outcome: KEPT (gate PASS loc=987/1015, commit 112 LOC, 21/21 kernels 0 spills; 1T unseen GEMMs 20/32 -> 23/32 [f64 14/16], 24T 28/32 both ways; 24c 2048^3 f32 1814 GFLOP/s)

### D05: Adaptive Blocked Cholesky/ZLU Panels, L3-Resident Parallel TRSM & Packed SYRK Threshold
- Trigger: Unseen ops losses at `n=373` (1T potrf 0.46x, 24T potrf 0.13x, potri 0.80x, zgetrf 0.71x), `n=1838` (24T zgetrf 0.66x), `n=1032/1838` TRSM, and Intel oneMKL losses on 24T `potrf` (1024: 0.52x, 2048: 0.75x) and `trsm` (1024 f32: 0.90x, 2048 f64: 0.95x).
- Choice: Use adaptive panel widths in `potrf` (`single = 96` 1T down to `n>=128`, `nb = 128` MT), lower `potri` parallel cutoff to `n>=256`, and enable L3-resident column-strip parallel `trsm` (`A <= 20 MiB` triangle) + `MR`-aligned recursion split. (Two companion ideas — `zgetrf` panel cap and `potrf` `nb = n/12` + `syrk_ok` `n>=96` — were killed during measurement and kept at `n>=256, n^2k>=2^24`.)
- Roofline math: Eliminates 192x192 serial panel bottlenecks in 24T Cholesky (+40-100% at 373-2048), removes multi-level TRSM barriers for 24/24 core utilization (+15-30%), and converts 912-wide recursive `zgetrf` into 112-wide panel LU (+35-50% at 1838).
- Scope & Risk: `src/cholesky.rs`, `src/level3.rs`, `src/zlu.rs`, `src/blis.rs` (~35 changed LOC total); no API or kernel changes.
- Kill criterion: Any correctness test/gate failure or regression on `bench_dominance` standard ops forces immediate revert.
- Outcome: KEPT (gate PASS loc=1048/1080, commit 61 LOC net +1, 21/21 kernels 0 spills; 24T trsm 1032 f64 +41% [1.29x OB], 24T trsm 2048 f64 1.03x MKL, 24T potrf 373 3.2x faster, 24T potri 1024 4.11x MKL; zlu.rs panel cap & nb=n/12 killed and reverted)

### D06: Generalized Tiled `meson_fast` + `meson_compact` & L3-Budget Slab Sizing (`src/complex.rs`)
- Trigger: Hard gate `(256..=512).contains(&h) && h % 8 == 0` causes N=600, 1000, 1300, 1600, 2048 to fall off `meson_compact`/`meson_fast` onto 24-worker `zgemm`, exploding peak RSS at N=1300 to 2,602 MiB (+1.10 GiB over Intel oneMKL's 1,497 MiB) and regressing speed to 425 ms vs MKL's 340 ms (-25%).
- Choice: Generalize `meson_fast` to arbitrary `h >= 64` (including `h % 8 != 0` via zero-padded tail panels and `mr`-bounded stores), tile outer `k` in `KS = 1152` slabs, choose balanced `nc` from an 11 MiB L3 `bp` budget, lift `nn % CHUNK` in `meson_compact` (`min_len = 1` in `trace_with` when `lead.is_some()`), and lower `FAST_THREADS` to 4. Rejected widening the fixed gate to specific sizes.
- Roofline math: Restoring shared-B `meson_fast` + on-the-fly diagonal `meson_compact` eliminates 24x51 MiB thread-local `S64` bloat (-1,200 MiB) and 14x `n^2` diagonal storage (-378 MiB), cutting N=1300 peak RSS to ~900 MiB (<= 60% of MKL) and wall time to ~210 ms (~38% faster than MKL).
- Scope & Risk: `src/complex.rs` only, <= 90 changed LOC; preserves bitwise `meson_fast` and `meson_trace` unit tests.
- Kill criterion: Any gate/correctness failure, N=1300 peak RSS > 1,450 MiB, or < 25% speedup over MKL at N=800/1000/1300/1600 forces immediate revert.
- Outcome: KEPT (75 changed LOC, +13 net; N=600 28.0ms [-41% MKL], N=800 60.1ms [-37.5% MKL], N=1000 116.7ms [-35.0% MKL], N=1300 244.8ms [-28.1% MKL, 1003 MiB vs MKL 1497 MiB, -1.60 GiB vs old Bismuth], N=1600 444.8ms [-29.8% MKL, 1493 vs 2117 MiB], N=2048 972.7ms [-24.0% MKL, 2416 vs 3421 MiB])

### D07: Structural 4M Cancellation Guard, Neumaier Fold & General Kulisch Recovery (`src/complex.rs`)
- Trigger: `restore_cancelled_imag` (MC11) only repairs `Diagonal x Diagonal` entries whose imaginary part hit exact `0.0`; non-diagonal `Paired`/`Cross`, unitary/basis-rotated, and `10^12`-scale cancelling operators can still silently lose imaginary/real terms under 3M or trace cancellation.
- Choice: (1) In `meson_fast` Stage 1, detect component imbalance (`> 1e8` ratio across slice/entry pairs) and execute exact 4M directly (`meson_fast_4m_job`) on imbalanced matrices; add 4M Stage 1 fallback on general path (`zgemm4m`) when inputs are imbalanced. (2) Upgrade `fold` to Kahan-Neumaier summation (with Kulisch fallback on overflow, see D11). (3) Track overflow-free `(l1, max)` bounds per operator during Stage 2 (`trace_with` zero extra DRAM pass) and invoke exact Kulisch `inverse_dot` on ANY operator pair (`Diagonal`, `Paired`, `Cross`) whose `Re` or `Im` cancels below `1e-11 * bound`. Rejected switching Stage 1 unconditionally to 4M (-25% compute throughput on normal inputs).
- Roofline math: Zero extra DRAM reads and < 0.5% overhead on normal well-conditioned inputs (keeps full 3M speed ~245ms at N=1300), while structurally eliminating silent imaginary/real loss across all operator types and scales.
- Scope & Risk: `src/complex.rs` (<= 115 changed LOC), followed by adversarial `tests/cancellation_torture.rs`.
- Kill criterion: Any gate/test failure, > 2% slowdown at N=800/1300, or any silent cancellation failure in `tests/cancellation_torture.rs` forces immediate revert.
- Outcome: KEPT (D07a 75 LOC + D07b 105 LOC + tests/cancellation_torture.rs 112 LOC; N=800 61.2ms [-36.3% MKL], N=1300 248.6ms [-27.0% MKL, 1003 vs 1497 MiB]; all 3 adversarial torture tests pass across 2^60, 10^12 orthogonal & complex unitary rotations, Diagonal/Paired/Cross, and cross-chunk cancellation)

### D08: Feature-Gated Zero-Dependency CBLAS/LAPACK Shared Library (`libbismuth.so`) & `include/bismuth.h`
- Trigger: C, C++, Fortran, MPI, and Python/NumPy/SciPy users cannot link or `LD_PRELOAD` `bismuth` without rewriting in Rust.
- Choice: Add `crate-type = ["rlib", "cdylib"]` and opt-in `capi` feature in `Cargo.toml`, exporting CBLAS (`cblas_{d,s,z,c}gemm`, `cblas_{d,s}trsm`, `cblas_{d,s}syrk`) and Fortran BLAS/LAPACK (`{d,s,z,c}gemm_`, `dgetrf_`, `dgetrs_`, `dgetri_`, `dgesv_`, `dpotrf_`, `dpotrs_`, `dpotri_`, `zgetrf_`, `zgetrs_`, `zgetri_`) in `src/capi.rs` + `include/bismuth.h`, with overlap-copy aliasing safety, zero-dim quick returns, 1-based `ipiv`/`info`, `lwork == -1` query, and `catch_unwind` FFI barrier. Feature-gating keeps default `bench_openblas`/`correctness` binaries 100% free of `cblas_*` definitions (gate step 5).
- Roofline math: Zero-overhead thin pointer-to-slice FFI wrapper (copy only on illegal output aliasing) delivers full Bismuth AVX2+24-core throughput to unmodified C and NumPy/SciPy programs.
- Scope & Risk: `Cargo.toml`, `src/lib.rs`, `src/capi.rs`, `include/bismuth.h` (split into two <= 120 LOC commits); zero changes to Rust kernels or frozen files.
- Kill criterion: Any `gate.sh` failure (especially step 5 symbol provenance), C ABI conformance failure, or NumPy/SciPy crash/residual > 1e-11 forces immediate fix/revert.
- Outcome: KEPT (D08a 111 LOC + D08b 117 LOC + D08c 100 LOC; pure zero-dep libbismuth.so passes gcc CABI_CONFORMANCE_PASS; unmodified C beats OpenBLAS 0.3.34 and MKL 2025.3 on dgemm 1.53x, zgemm 1.53x, dgesv 1.65x, inv 3.81x; LD_PRELOAD on NumPy beats MKL on matmul 1.39x, zmatmul 1.70x, inv 1.08x, nested 2.43x with <=3e-16 residuals)

### D09: Generalized Arbitrary-Size RTX 5080 Fused Engine (`gpu/meson_gpu.cu`) & Dynamic CPU+GPU Scheduler
- Trigger: Existing `stronger.cu` hardcodes `N=800`, assumes `N%32==0` and `L%B==0`, lacks Stage-1 cancellation guard, and static "1 job on CPU" assignment regresses 3-table batches (67.98 ms vs 60.73 ms GPU-only).
- Choice: Implement runtime-sized `gpu/meson_gpu.cu` supporting arbitrary even `N` (bounds-checked `join`, dynamic `(B,K)` 4M-FMA `cells`, Kahan-Neumaier `finish`, automatic 4M `cublasZgemm` Stage-1 fallback on Re/Im imbalance) + dynamic cost-estimated work-stealing CPU+GPU dispatcher (`t_cpu_est <= 0.92 * (rem + gpu_inflight) * t_gpu_est`) in `gpu/meson_sched.h` driving `libbismuth.so` + `libmeson_gpu.so`.
- Roofline math: Eliminating static CPU assignment on small batches matches GPU-only on 1-3 tables (fixing 67.98 -> ~60 ms), while stealing 1-2 tables onto 24-core Bismuth on >= 6 tables cuts total makespan by ~15-20% across all N = 800..2048.
- Scope & Risk: `gpu/meson_gpu.cu` (<= 115 LOC); zero Rust library or frozen file edits.
- Kill criterion: Any numerical error > 1e-10 vs Bismuth CPU across N=800..2048, cancellation failure, or 3-table regression vs GPU-only forces fix/revert.
- Outcome: KEPT (gpu/meson_gpu.cu 119 LOC; RTX 5080 arbitrary-even-N verified across N=600..2048: 30.4/28.6/40.4/81.4/134.2/205.6 ms, max_rel_err <= 1.82e-15 vs CPU, 2^60 cancellation <= 1.11e-16; dynamic scheduler achieves +19.4%/+19.6%/+22.3% vs GPU-only at N=800 [3/6/10 tables], refuses bad CPU steal on 3 tables at N=1300 [fixing -8.3% static regression], and wins +9.4%/+10.8% on 6/10 tables at N=1300)

### D10: Dynamic CPU+GPU Scheduler Header, NUMA First-Touch Policy, Multi-ISA `ArchOps` & PLEIADES Recon
- Trigger: `va.resize`/`vb.resize` in `src/blis.rs` faults shared packed panels onto thread 0 (NUMA node 0) on multi-socket clusters, `ops()` lacks `#[cfg(target_arch = "x86_64")]` guards for Arm portability, and PLEIADES deployment needs a drop-in ISA/NUMA/BLAS audit script plus reusable dynamic CPU+GPU scheduler header.
- Choice: Add `numa_grow` (demand-zero `calloc` so parallel workers first-touch local NUMA pages) and clean `#[cfg(target_arch = "x86_64")]` `ArchOps` dispatch in `src/blis.rs`; add `gpu/meson_sched.h` (optimal `t_cpu <= 0.92 * (rem + gpu_inflight) * t_gpu` dynamic work-stealing scheduler); add `scripts/cluster_recon.sh` for PLEIADES `srun` auditing. Rejected adding untested AVX-512/Arm assembly on an AVX2 host.
- Roofline math: First-touch NUMA allocation eliminates remote-socket DRAM bandwidth halving on dual/quad-socket nodes with zero overhead on single-socket hosts.
- Scope & Risk: `src/blis.rs` (~12 LOC), `gpu/meson_sched.h` (~45 LOC), `scripts/cluster_recon.sh` (~48 LOC); total <= 110 LOC, zero frozen files touched.
- Kill criterion: Any `gate.sh` failure, `shellcheck`/`bash -n` error, or C++ compile error on `gpu/meson_sched.h` forces fix/revert.
- Outcome: KEPT (96 changed LOC: src/blis.rs 16 LOC NUMA first-touch + cfg(x86_64) ArchOps, gpu/meson_sched.h 51 LOC zero-warning C++17 dynamic scheduler, scripts/cluster_recon.sh 29 LOC verified on host)

### D11: Wave 5 GPT-6.2 Sol Audit Hardening (All 7 Criticals Fixed & Repro-Verified)
- Trigger: Read-only audit by GPT-6.2 Sol (`02cecf1`) identified 7 `[CRITICAL]` bugs: (1) zero-alpha CBLAS silent no-op; (2) uninit `malloc`/stride-gap Rust slice UB in `capi.rs`; (3) unsynchronized static `GpuCtx`; (4) balanced-maxima `[2^60, 1]` + `[0, 2^60]` Stage-1 3M blind spot on CPU & GPU; (5) GPU intra-warp cancellation loss; (6) `+1e308 + 1e308 - 1e308` fold/finish overflow -> NaN; (7) scheduler exception `std::terminate`. Plus `WORK(1)`/`ipiv`/`info` divergences, subnormal underflow, `bismuth.h` redeclarations, recon SIGPIPE, and `BISMUTH_REF=mkl` table mislabel.
- Choice: Fix all 7 criticals and secondary findings across 4 gated commits (`03eaf24` D11a, `023ac50` D11b, `0ee3e51` D11c, `bb21696` D11d): live-only `scale_rect`/`scale_tri` & `safe_in` aliasing copies in `capi.rs`; per-entry `imbal_pair` + Kulisch overflow fold + `<=` subnormal threshold in `complex.rs`; `std::mutex` + `N` bounds + per-entry `host_imbal` + adaptive `cells<bool Exact>` (fast path + 106-bit `TwoSum` warp replay on cancellation) + `2^-10` rescaled `finish` in `gpu/meson_gpu.cu`; exception-safe `cpu_th.join()` in `gpu/meson_sched.h`; `awk 'NR<=20'` in `cluster_recon.sh`; `BISMUTH_REF=mkl` label fix in `bench_dominance.rs`. Rejected unconditional GPU `TwoSum` (killed: +80% runtime on RTX 5080 FP64).
- Roofline math: Zero runtime overhead on well-conditioned CPU (`61.45 / 251.14 ms`) and GPU (`29.62 / 83.94 ms`) paths while eliminating all 7 soundness/numerical/concurrency defects.
- Scope & Risk: `src/capi.rs`, `include/bismuth.h`, `tests/capi_test.c`, `src/complex.rs`, `tests/cancellation_torture.rs`, `gpu/meson_gpu.cu`, `gpu/meson_sched.h`, `scripts/cluster_recon.sh`, `src/bin/bench_dominance.rs` (4 commits, each <= 103 LOC).
- Kill criterion: Any failure on Sol's exact reproducers, `gate.sh`, or > 2% slowdown on `N=800/1300` CPU or GPU forces immediate fix/revert.
- Outcome: KEPT (gate PASS loc=1941/2007, 21/21 kernels 0 spills; all 7 Sol critical repros pass on CPU, C ABI, GPU, and C++ scheduler; zero throughput regression)
