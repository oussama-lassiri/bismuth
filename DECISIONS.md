# DECISIONS.md: Pre-Registered Engineering Decisions

Every self-chosen optimization, pivot, or architectural change is pre-registered here before editing code.

### D01: Dynamic Intel oneMKL 2025.3 Loader & Unseen/Held-Out Triage Harness
- Trigger: Need head-to-head rotated measurements against BOTH OpenBLAS 0.3.34 and Intel oneMKL 2025.3 across standard, unseen (64 GEMM + 78 ops), and held-out suites without touching frozen `build.rs`.
- Choice: Add `Lib::mkl()` via `dlopen` (`RTLD_LOCAL`) in bench-only `src/dl.rs` (with `MKL_THREADING_LAYER=GNU`, `MKL_Set_Dynamic(0)`, `MKL_Set_Num_Threads`) and wire `--mkl` / `unseen` / `heldout` into `bench_dominance`, rather than linking MKL statically or editing `build.rs`.
- Roofline math: Benchmark/measurement infrastructure only; zero runtime overhead in `bismuth` library code.
- Scope & Risk: `src/dl.rs`, `src/bin/bench_dominance.rs` (separate `<= 120 LOC` commits); zero frozen files touched, zero changes to `Lib::blas()`/`Lib::lapack()` defaults when `BISMUTH_REF` is unset.
- Kill criterion: Any failure in `scripts/gate.sh` or mismatch in MKL thread count / numerical reference checks forces immediate revert.
- Outcome: KEPT (gate PASS loc=685/720, diff 85 LOC; MKL 2025.3 baseline captured across 1T/8P/24c)
