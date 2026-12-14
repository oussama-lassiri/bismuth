# Which competitors still beat Bismuth?

[Latest experiments and competitor inventory](PROGRESS.md) · [Updated one-worker SYRK measurements](syrk/README.md)

14 December 2026 · Baseline at 70c5539 · Shared Intel Xeon Platinum 8573C VM · Experimental. The project still needs its separate i9 acceptance run.

**Bismuth trails on all 19 standard products on one CPU and on 14 of 19 on four CPUs.** The other five four-CPU results are unresolved. A fast batch or a fast solver on a diagonally dominant system cannot offset those losses. [Inspect all 80 rows](evidence/gaps.csv) or [recompute them](gaps.py).

| Comparison | Rival ahead | Bismuth ahead | Unresolved |
|---|---:|---:|---:|
| Standard real, transposed, complex and symmetric products | 33 | 0 | 5 |
| Native strided batches | 3 | 1 | 2 |
| Application threads calling single-thread BLAS for batches | 2 | 2 | 2 |
| Direct solves including LU factorization | 6 | 0 | 4 |
| Alternative three-real-product complex routines | 9 | 0 | 1 |
| Bismuth automatic solver against direct vendor and Rust solvers | 7 | 2 | 1 |

The last two rows revisit existing inputs with different algorithms. Native and application-thread batches also share inputs. These are comparison counts. Averaging them would count some workloads multiple times. Factor reuse starts with a prepared matrix and is excluded from the ranking.

## What to fix first

1. **Small and medium products on one CPU.** At side 128, Bismuth's symmetric update took at least 2.40 times as long as oneMKL in every timing group. Its ordinary square product took at least 1.98 times as long as faer. Measure packing and computation separately across adjacent dimensions, strides and precisions before changing how the library selects a kernel.
2. **Automatic solves.** For the 373-row rotation system with 16 right-hand sides, Bismuth's automatic route took at least 2.78 times as long as oneMKL on one CPU. Direct Bismuth LU also trailed. Check the cost of corrections and pivoting on unseen systems. Preserve the small-column and cancellation checks. The two automatic leads came from the same diagonally dominant family.
3. **Four-CPU variability.** The transposed cases flip depending on process order. Repeat them on a quiet machine. Record CPU frequency, placement and worker utilization before making a scheduling change.
4. **Peak memory and end-to-end time.** At side 1,300 the default synthetic table used 1,565,784 KiB and took 2,103 ms. The streaming variant used 782,280 KiB and took 2,238 ms. The oneMKL control used 900,136 KiB and took 2,154 ms. No single Bismuth configuration led on both measures. [Table results and limitations](RESULTS.md).

## Why isolate worker pools?

The [original](evidence/four-cpu.csv) and [repeat](evidence/repeat-four-cpu.csv) runs alternated Bismuth and one native library **in the same process**. Their side-128 four-CPU symmetric-update medians were 1,142 and 1,062 µs for Bismuth with OpenBLAS present, but 117 and 83 µs with oneMKL present. The same executable produced both sets. [One-CPU repeat](evidence/repeat-one-cpu.csv) used the same [binary hashes](evidence/binaries.sha256).

The new mode puts the Rust suite and each native runtime in separate processes, including warmup. The same four-CPU case measured 67 and 405 µs for Bismuth against 52 and 45 µs for OpenBLAS. The earlier **20×** difference is unreliable. The new comparison still has order sensitivity. Shared host noise and worker behavior remain possible explanations.

A separate [worker-limit experiment](evidence/syrk-budget.csv) compared the default with `with_max_threads(1)` on 54 (n, k) pairs with two and four CPUs. Capping the call helped by a ratio above 1.05 on 0/54 and 2/54 respectively, and hurt on 21/54 and 12/54. A general one-thread cap was rejected. The same six-ratio rule below applies. Trial B reversed both the shape list and initial call order. Each lower-triangle f64 update used α = 1 and β = 0, with column-major A[p] = (71p + floor(p/13) + 17) mod 31 − 15. Every result was checked against scalar integer-valued dot products and the untouched upper triangle against 3. This separate `bench_openblas` driver used rustc 1.100.1, optimization level 3 and one code generation unit for Bismuth.

## How to read the scorecard

The [raw archive](evidence/separate.csv) holds 3,864 checked timings. Pass A runs Rust, OpenBLAS, oneMKL and BLIS in that order. Pass B reverses it. BLIS has no solve control here. The sequential Rust peers run only on one CPU. Each process warms up before six timings. Within a process, the odd and even rounds reverse the order of its local jobs. A single-job process simply repeats that job. For each pass, divide Bismuth's median by each peer's median over all six rounds, odd rounds and even rounds separately.

- A **gap** requires a single peer to have all six ratios above 1.05.
- A **lead** requires every ratio against every measured peer to be below 1/1.05.
- Everything else is **unresolved**. The peer shown has the largest minimum ratio. A value above one means Bismuth took longer. Ratios use unrounded timings. The 5% margin screens for noise and provides no statistical guarantee.

`gaps.py` rejects missing historical cases and competitors, mismatched passes, duplicate groups, incomplete samples and out-of-tolerance errors. The test suite also checks that a different winner in each order cannot produce a consistent gap. These tests cover the published CPU inventory. Native Arm, GPU, the hybrid i9, other libraries, f32, general layouts and strides, broader factorizations, concurrency, memory profiles, hidden shapes and real research inputs remain open. No result here establishes market-wide leadership.

## Reproduce

Follow the [build and environment instructions](README.md) and choose available CPU IDs. For the archived run the Cargo build was launched from outside the root configuration. [Build fingerprints](evidence/separate.sha256) identify the exact inputs.

```sh
cd comparisons
taskset -c 3 ./run.sh /tmp/one --separate
taskset -c 0-3 ./run.sh /tmp/four --separate
python3 gaps.py /tmp/one /tmp/four --save /tmp/measured.csv > /tmp/new-gaps.csv
python3 -I gaps.py > /tmp/archived-gaps.csv
diff -u evidence/gaps.csv /tmp/archived-gaps.csv
```

Run from fresh output directories. The two passes must use matching builds, hardware and masks. The script compares a deliberately fixed minimum inventory from the historical one- and four-CPU runs. Additional platforms and providers need their own validated coverage before any wider conclusion.
