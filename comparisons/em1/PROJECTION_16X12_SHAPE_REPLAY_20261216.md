# Adjacent-B projection: n=1216/n=1300 shape replay

Date: 2026-12-16  
Evidence parent: `bc4f98498d2f4aaf615a3608a3ed94b9a11513d8`  
Status: promising generated control; not accepted for production

## Why this replay exists

The first production-shaped control covered n=800, whose 134 packed B panels
pair evenly. The proposed 16x12 schedule also needs to survive the larger
control shapes, their different reduction depths, and the final unpaired
six-column B panel. This replay derives its dimensions directly from
`meson_fast` at production PR #29:

| control | half depth | column-slab width | B panels | K group |
|---|---:|---:|---:|---:|
| n=1216 regular slab | 608 | 306 | 51 (odd) | 304 |
| n=1216 final slab | 608 | 298 | 50 | 304 |
| n=1300 regular slab | 650 | 330 | 55 (odd) | 325 |
| n=1300 final slab | 650 | 310 | 52 | 325 |

Odd panel counts exercise the retained 16x6 single-panel tail after all
adjacent pairs. Each schedule includes both propagator halves, all three 3M
planes, both A panels, and both K groups with the same beta-zero/beta-one
boundary as production.

## Correctness

For each of the four shapes, the baseline and adjacent-B candidate were run
once with their internal full-output comparison enabled. Every stored double
matched bit for bit:

- n=1216 regular: 29,376 doubles;
- n=1216 final: 28,800 doubles;
- n=1300 regular: 31,680 doubles;
- n=1300 final: 29,952 doubles.

The timed fresh processes produced identical checksums within each shape.

Build:

```
gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror \
  projection_16x12_shape_micro.c -o projection_16x12_shape_micro
```

| artifact | SHA-256 |
|---|---|
| source | `479cf15ade5141d2dd5d29c96fa085f345af71360e6152253588b8ba7cf3b298` |
| binary | `9983b77da7e42c7d76bf0deef4c0ef2a9d784c9df1f76b5cab818df9930e134e` |
| raw replay | `f6a0298d4f33bf0c8171283866e206018f7bb22c05367c27849c1d9e721d68a5` |

## Fresh-process timing replay

The replay used logical CPUs 0, 1 and 2, six alternating-order pairs per cell,
and 1,000 complete schedules per process. Reported speedup is
`baseline / candidate - 1`. No system settings were changed.

| shape | wins | median speedup | worst retained pair | best pair |
|---|---:|---:|---:|---:|
| n=1216, width 306, 51 panels | 16/18 | 26.167% | -14.909% | 69.188% |
| n=1216, width 298, 50 panels | 17/18 | 19.818% | -15.073% | 54.981% |
| n=1300, width 330, 55 panels | 16/18 | 27.574% | -6.180% | 69.750% |
| n=1300, width 310, 52 panels | 17/18 | 25.119% | -20.306% | 52.020% |
| **all cells** | **66/72** | — | **-20.306%** | **69.750%** |

The odd-tail cells therefore preserve exact output and usually improve the
kernel schedule. The six retained losses show that this host remains noisy and
that a kernel-only control is not sufficient for acceptance.

## Decision and next gate

Keep the adjacent-B avenue alive, but do not modify production from this C
evidence. The result still excludes packing, range scans, 3M recombination,
destination publication, task scheduling, exact cancellation repair, and the
full public API. This host has no Rust toolchain, so the required integrated
tests and `bench_openblas` comparison cannot be run here.

The next reviewable step is a focused Rust draft stacked on the current table
line:

1. add the 16x12 kernel without changing the existing 16x6 kernel;
2. pair adjacent full B panels only when `rows == 2` and AVX-512F is active;
3. retain the current 16x6 path for the final odd panel and every fallback;
4. require the full test suite plus byte-identical n=800, six-table, n=1216
   and n=1300 captures;
5. benchmark exact parent/candidate fresh processes through
   `bench_openblas`, retaining memory, error and thermal evidence;
6. reject on any changed output byte, failed cancellation check, or accepted
   cell regression.

This remains generated-control evidence, not an Em1 result. The original seven
matrix blocks and matched oneMKL/i9 data remain absent. openQCD/deflation,
QUDA/GPU, genuine ensemble, native Arm/Hopper, distributed and full
configuration gaps are unchanged.
