# HANDOFF.md: live coordination ledger

The coordinator (Astra now, Neon on resume) updates this file at every stop: state, evidence, next
step. Newest entry first.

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

**Blocked on the owner:** the target decisions in SPEC.md section 8. As written, T2 (Small/Skinny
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
scripts/gate.sh            # full gate, default LOC cap 120
```

### Environment notes

- Rust 1.100.1 via rustup in `~/.cargo`, on PATH through `~/.profile` and `~/.bashrc`.
- `cargo asm` (cargo-show-asm 0.2.65) and objdump 2.42 work.
- **`perf` 6.8.12 is installed but unusable:** `kernel.perf_event_paranoid=4` blocks unprivileged use.
  Lowering it needs root and the owner's approval.
- OpenBLAS is a user-local build (SPEC.md section 3). Installing `libopenblas-dev` would switch
  `build.rs` to the distro library through pkg-config.
