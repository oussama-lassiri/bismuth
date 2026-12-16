# Adjacent-B projection width gate, 16 December 2026

## Decision

Draft PR #30 now enables the AVX-512 adjacent-B 16x12 kernel only when the
current slab contains at least 24 six-column B panels.  Narrower slabs retain
the established 16x6 route.  This is a general panel-count break-even gate,
not an Em1 dimension special case.

Exact draft head after the change:
`30ca9adba99ec7c896a7926ab8dc06fd60e5c6f2`; `src/complex.rs` blob:
`17199e0187cc6c396e99c9d8e632bc10d221885e`.

## Why the gate changed

The earlier Em1-shaped controls used large slabs.  PR #30 initially fused any
pair of adjacent panels, leaving narrow workloads under-tested.  A fresh
width sweep at the production K shape (`h=400`, split `200+200`) covered
2, 3, 4, 5, 6, 8, 12, 24, 50 and 67 B panels on logical CPUs 0, 1 and 2.
Every width was first checked against the baseline and matched bit for bit.

The short screen was too noisy to set a boundary, so three cells were repeated
with longer processes and alternating order:

| Panels | CPU | Wins | Paired median | Worst pair | Decision |
|---:|---:|---:|---:|---:|---|
| 2 | 0 | 8/8 | +10.480% | +2.904% | positive here |
| 2 | 1 | 5/8 | +4.696% | -6.498% | unstable |
| 2 | 2 | 6/8 | +18.187% | -24.890% | unstable |
| 12 | 0 | 6/6 | +17.149% | +6.045% | positive here |
| 12 | 1 | 3/6 | +2.904% | -12.152% | unstable |
| 12 | 2 | 4/6 | +5.742% | -60.062% | unstable |
| 24 | 0 | 6/6 | +15.045% | +7.082% | accept gate |
| 24 | 1 | 6/6 | +22.820% | +7.544% | accept gate |
| 24 | 2 | 6/6 | +26.829% | +14.953% | accept gate |

The 24-panel holdout won 18/18 long fresh-process pairs.  The threshold keeps
the adjacent-B path active for all currently tested production-shaped slabs:
n=800 uses 67 panels, n=1216 uses 50/51, and n=1300 uses 52/55.  It removes
the unproven dispatch from smaller widths without changing arithmetic in
either kernel.

## Reproducibility

- host: Intel Xeon Platinum 8573C, Linux x86-64, AVX-512F/FMA
- build: `gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror`
- source SHA-256:
  `479cf15ade5141d2dd5d29c96fa085f345af71360e6152253588b8ba7cf3b298`
- binary SHA-256:
  `9983b77da7e42c7d76bf0deef4c0ef2a9d784c9df1f76b5cab818df9930e134e`
- raw log SHA-256:
  `ddea5accc092656869c609beb54bfd798929a5525c8880bb72165770935de4dd`

The host exposes no physical-core or thermal counters, and CPU1/CPU2 showed
large shared-host outliers.  Losses are retained in the raw log.  This accepts
only the safer standalone dispatch gate.  PR #30 remains unaccepted until an
exact Rust build passes all tests, byte-identical full-table captures and
matched `bench_openblas` gates.  No original Em1, oneMKL or hardware claim is
made.
