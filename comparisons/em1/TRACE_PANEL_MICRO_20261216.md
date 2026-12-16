# AVX-512 adjacent trace-panel micro-control — 2026-12-16

Status: **instruction-level evidence for draft PR #29; not an integrated or
Em1 benchmark**.

## Question

PR #29 replaces two consecutive calls to the existing AVX-512 8x6 packed f64
kernel with the already-existing 16x6 kernel, sharing the six B broadcasts for
two independent eight-row A panels. Does the exact instruction schedule keep
both outputs bitwise identical and reduce hot-kernel time before the change is
sent to a full Rust build?

## Exact identities

- PR #29 base: #19 head
  `e416608f8ae7bfa5ddbfbaac39d604818f96b088`
- PR #29 head: `8381c412e1b1447ac1219da1b59039451a71fe85`
- pushed `src/complex.rs` blob:
  `1997539a654fc1b14383202513e5a00d8da8bc16`
- pushed source SHA-256:
  `267f2c3a9e2e99058b39c312e4d281f44609a6ad05bbb39d0d1c18b03c59c4ba`
- standalone source SHA-256:
  `b6437fe6408490881248c0fbdf5dd9c5bc10d50d2cb987729caba67237d335af`
- standalone executable SHA-256:
  `3bcaa53040dd6e56d2461c939c1922888f89f9d10288ba7caaa70e620800138c`
- compiler: `gcc (Debian 14.2.0-19) 14.2.0`
- compile command:
  `gcc -O3 -march=native -std=c17 -Wall -Wextra -Werror -o trace_panel_micro trace_panel_micro.c`
- host: Intel Xeon Platinum 8573C, AVX-512F/FMA

The standalone fused function is a direct intrinsic translation of PR #29's
`meson_ukr_f64_16x6`. The baseline is deliberately conservative: it calls the
8x6 instruction schedule twice with the same B panel but omits the Rust
kernel's runtime alpha-equals-one epilogue arithmetic. This makes the baseline
slightly easier, not harder, to beat.

## Correctness

Each of three fresh pinned processes checked K = 1, 383, 384 and 385 for beta
zero and beta one. All 96 output doubles from two 8x6 tiles were compared by
raw IEEE-754 bits after one baseline pair and one fused call.

- unique cases per process: 8
- fresh-process cases: 24
- mismatches: 0

This establishes bitwise equivalence for the extracted kernels at the tested
boundaries. It does not replace the existing Rust table, range-fallback,
cancellation or output-capture tests.

## Timing method

- K = 384, hot packed panels
- 20,000 pair calls per timing cell
- 12 alternating baseline/fused timing pairs per beta value
- beta = 0 and beta = 1
- three fresh processes pinned separately to logical CPUs 0, 1 and 2
- 72 paired cells total
- `CLOCK_MONOTONIC_RAW`

Physical-core topology and thermal/throttle counters were unavailable. Results
are therefore development evidence only.

| Logical CPU | Beta | Pairs won | Baseline median ns | Fused median ns | Median paired reduction | Pair range |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 12/12 | 6481.822 | 2899.020 | 59.870% | 40.787%–76.180% |
| 0 | 1 | 12/12 | 6621.836 | 2361.822 | 59.925% | 51.129%–73.437% |
| 1 | 0 | 12/12 | 4002.771 | 1584.253 | 59.247% | 48.211%–68.898% |
| 1 | 1 | 12/12 | 3935.788 | 1620.387 | 61.434% | 47.106%–75.822% |
| 2 | 0 | 12/12 | 4343.616 | 1560.176 | 62.771% | 42.007%–75.750% |
| 2 | 1 | 12/12 | 3959.145 | 1527.957 | 61.401% | 52.067%–77.513% |

Raw log SHA-256 values:

- CPU 0: `265241749fe5a42518179f868d0a22e77a5eb0f806ab74e925c131be37dac68b`
- CPU 1: `e7f3ee07b291eb7dbe61c3b7430f015e1c21fba0d6dcf4e165d817887e5c8f10`
- CPU 2: `77a3cf249957f3f88e659d5d7b1265255d4a0369c83a7719a7ee33ce5a0ab931`

## Decision

Keep PR #29 as a focused draft. The extracted fused schedule is bitwise exact
on the tested boundaries and its hot-kernel hypothesis survived every paired
micro-control, including the beta-one accumulation path. Do not claim a
59%–63% table speedup: projection, packing, other trace panels, folding,
verification, exact repair, scheduling and memory traffic remain outside this
micro-control.

The next acceptance gate is unchanged: build exact PR #29 with Rust 1.100.1,
run all #19 tests, require byte-identical n=800/batch6/n=1216/n=1300 captures
and strict independent reference replay, then alternate full `bench_openblas`
processes against an exact source-attested #19 build. Reject any accepted-cell
regression or output-byte change.

The original seven scientific matrices, matched oneMKL replay, thermal data,
genuine ensemble, openQCD/deflation, QUDA, native Arm/Hopper, distributed and
full-configuration evidence remain open. No Em1 result is claimed.

