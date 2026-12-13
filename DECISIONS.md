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
- Choice: Track live concurrency via `ACTIVE: AtomicUsize` (full threads + parallel pack when solo; throttle only under true concurrency), choose `(mt, nt)` and pack chunk size dynamically to feed all threads, replace the allocating 4-band copy path with zero-alloc direct column-strip / shared-pack dispatch, and compute `MC` cap from half-L2 (`1 MiB / (kb * sizeof(T))`). Rejected adding more shape-specific `if` cutoffs.
- Roofline math: Eliminating 1T `s=0` packing + 8-thread cap on 16M-64M shapes restores 3x core utilization (+50-100%); L2-sized `MC` halves B L2-misses on `288 < m <= 512` f32 (+4-8%).
- Scope & Risk: `src/blis.rs` only, <= 100 changed LOC; preserves exact K-blocking and `nested`/`nested1` contention behavior.
- Kill criterion: Any gate failure, regression > 2% on `bench_openblas` 1T/8P/24c or `nested`/`nested1`, or failure to improve unseen 24T GEMM win rate forces immediate revert.
- Outcome: KEPT (gate PASS loc=790/805, commit 119 LOC net -21; 24T unseen GEMMs jumped 22/32 -> 28/32, +31% to +133% on rectangular/medium shapes, zero bench_openblas regression)
