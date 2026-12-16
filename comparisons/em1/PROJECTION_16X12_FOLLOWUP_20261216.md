# Adjacent-B projection grouping: 16x12 follow-up

Date: 2026-12-16  
Production parent: PR #29 `ae836690be2ab4bdee3ec11f2db6b26718e6a99e` (projection kernel inherited from PR #12)  
Status: promising standalone control; not implemented in Rust production

## Avenue

The retained projection kernel groups two adjacent eight-row A panels into a
16x6 product, sharing six B broadcasts. This orthogonal experiment groups two
adjacent six-column B panels as a 16x12 product. It keeps both A vectors live
and reuses them across twelve columns. Every output accumulator still receives
K terms in the established order.

GCC 14.2.0 compiled the named-register kernel with 24 vector accumulators, two
A vectors and one broadcast temporary. The hot K loop contains no stack
reference. This is not the spill mechanism that invalidated the 32x6 GP=4
experiment.

## Correctness

`projection_16x12_micro.c` compares the retained two-call 16x6 schedule and
the 16x12 candidate with an independent, non-vectorized scalar `fma` oracle
for every K=1…512 and beta zero/one. Both schedules matched 196608 live values
bit for bit. The production-shaped control separately matched every one of
77184 output doubles bit for bit after the complete beta-zero/beta-one
schedule.

Build:

```
gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror SOURCE.c -o BINARY
```

| Control | Source SHA-256 | Binary SHA-256 |
|---|---|---|
| kernel/oracle | `be450d32e062e966472f03dbb8d9e2f6bce2f2932f6496d1c0ed6e7034aaa9d7` | `20ad9c9318c811d3d0c5472d8c6cb80fee2027cc791b7a6c50f5a9000a92a6e2` |
| full schedule | `88f7092b41a3956c32b8e8b5ca891595efb039576fc76ad742eb38eeeff50f70` | `42e2a9c4513719627c0f719e8d8a833e0d72b98ecc6edf2507bb1620a7459ed0` |

## Exact n=800 projection schedule

The full control mirrors one complete projection IC job:

- depth slab KS=400, split into K=200 then K=200;
- 134 packed B panels for n=800;
- three 3M planes and both propagator halves;
- production packed strides;
- beta zero for the first group and beta one for the second;
- separate output storage for every block, B panel, plane and A panel.

It excludes packing, range scans, complex recombination, destination
publication, scheduling and exact cancellation repair.

Short 40-schedule processes produced positive medians but one loss per CPU,
including a -337% outlier. Reversed-start 100-schedule processes won 8/8 on
CPU0, 7/8 on CPU1 and 8/8 on CPU2; a separate CPU1 200-schedule replay won
11/12. Those losses are retained.

The longer fresh-process gate used 1000 complete schedules per process, six
alternating-order pairs on each logical CPU:

| CPU | candidate wins | median improvement | worst pair |
|---:|---:|---:|---:|
| 0 | 6/6 | 27.864% | 18.952% |
| 1 | 6/6 | 17.191% | 2.620% |
| 2 | 6/6 | 17.774% | 13.974% |

All timed checksums matched. No system settings were changed. Physical-core
topology and thermal counters were unavailable.

## Decision

Do not reject the algorithm: the production-shaped long gate is bitwise exact
and won 18/18 with 17–28% cell medians. Do not put it into production from this
host either. Rust is unavailable, the short-process evidence contains retained
losses, and the control omits several costs that determine the full table.

The resumable next step is a focused draft stacked on the current table line:
add the 16x12 kernel, pair adjacent full B panels, retain the final single-panel
fallback, then run all library/cancellation tests and byte-identical n=800,
six-table, n=1216 and n=1300 captures through `bench_openblas`. Alternate exact
parent/candidate fresh processes, retain errors, memory and thermal telemetry,
and reject on any changed output byte or accepted-cell regression.

This is generated-control evidence, not an Em1 result. The original seven
matrix blocks and matched oneMKL/i9 gate remain absent; openQCD/deflation,
QUDA, GPU traffic/projection, genuine ensemble, native Arm/Hopper, distributed
and full-configuration gaps are unchanged.
