# Narrow conjugate projections, 14 December 2026

[Workload and original loss](../README.md). Synthetic single-slice CPU calculation only.
The full-slice basis is 200 columns of 41,472 complex doubles. Four columns of X represent
the spins of one solution. Neither distribution is an ensemble sample.

## What changed

At 08a01c12170148bcbc3406f2dc625fd22306b61d, column-major complex f64 A†B can leave A in place.
One AVX2/FMA lane per output column avoids a horizontal sum. Each group of three A columns
reads a common packed panel of B. Keep the existing 2048 split, balanced blocks of at most
384 and three real product planes in the original order. Only dispatch for unit alpha, zero
beta, 32–2048 rows of C, one to four columns and K above 2048. Scratch for the packed panel
and private output totals 196608 + 64m bytes, excluding allocator and pool overhead. For
bounded inputs 4 × (1e135)² × usize::MAX fits the f64 guard. Any component outside that
range or nonfinite causes a full restart in the old driver before C is touched.
The meson table correction and exact reduction are unchanged.

[First series](scores.csv) and [repeat](repeat-scores.csv). Warm milliseconds per call.
Each entry shows first series / repeat. Compare each input and thread budget separately.

| Seed | Threads | Columns | Prior PR | Candidate | Fastest external |
|---|---:|---:|---:|---:|---|
| 624179 | 1 | 4 | 46.37 / 56.70 | 17.67 / 22.56 | OpenBLAS 17.17 / MKL 18.54 |
| 913057 | 1 | 4 | 55.55 / 54.16 | 16.79 / 21.68 | OpenBLAS 17.34 / OpenBLAS 18.89 |
| 624179 | 4 | 4 | 40.51 / 53.14 | 7.75 / 8.75 | MKL 7.96 / OpenBLAS 9.69 |
| 913057 | 4 | 4 | 39.75 / 49.21 | 8.21 / 9.85 | MKL 6.61 / MKL 12.44 |
| 624179 | 1 | 64 | 132.56 / 143.11 | 123.94 / 132.93 | MKL 108.28 / MKL 114.00 |
| 913057 | 1 | 64 | 132.63 / 144.21 | 144.92 / 148.61 | OpenBLAS 105.93 / OpenBLAS 116.10 |
| 624179 | 4 | 64 | 80.29 / 66.83 | 68.91 / 59.91 | OpenBLAS 47.07 / MKL 45.50 |
| 913057 | 4 | 64 | 58.96 / 70.50 | 59.23 / 70.17 | OpenBLAS 45.29 / OpenBLAS 55.52 |

Four-column products beat the previous PR in 32 of 32 paired processes. Peak RSS at four
threads fell from about 144,140 to 133,970 KiB including inputs. Vendor order was unstable.
For 64 columns, still on the old algorithm, all eight comparisons lost to a vendor.
Seed 913057 on one thread lost to the prior PR in 4/4 passes, then 2/4 on repeat.
Keep this warning open. The one-column 32 × 2049 holdout took 0.117 ms on one thread
vs BLIS 0.023 ms. Width five also remains slow. Test a shared panel for multiple output
groups and a dedicated vector implementation. Keep the reduction order fixed.

## Checks and limitations

[528 fresh processes](raw.csv), [192 more](repeat.csv). Rotate and reverse in pairs.
Median of three warm calls per process, then median of four processes. Cold includes
runtime startup inside the first call. Timing includes scratch allocation and packing,
excludes file I/O, loading inputs and allocating the output. Each build has its own process.
Full long-double complex einsum, no floor. Worst relative error 2.28e-13 across all builds,
5.02e-14 in the new path. Candidate output files matched the previous PR byte for byte.
Two additional held-out random shapes exercise widths 1–5 and a one-element last block.
Test cf98ea7aceb87fa556e36758e229b443eb279bb5 covers padded minimal slices, conjugation,
range fallback and depth tails. 112 release and 78 offline core tests passed, plus three
target checks. No stack operands in the new microkernel disassembly in either release binary.
Original acceptance machine, its last accepted binary and its hardware gate remain pending.

[First screen](initial.csv) on seed 624179 used a short-circuit component check before
flattening it and bounding rows. [Rejected trial](local.csv) on seed 913057 moved the range
check inside each depth block. No clear single-thread gain and unstable four-thread results.
Both are exploratory. Use the paired series for comparisons.

## Reproduce

EPYC 9V74 shared VM. CPUs 1–4 or CPU 1. Builds, tests or extended-precision reference
calculations used separate CPUs during parts of the runs. Thermal counters unavailable.
Rust 1.100.1, NumPy 2.3.5. [Binary and input hashes](binaries.sha256). Debian BLIS
2.1-1 pthread, OpenBLAS 0.3.29+ds-3 pthread, LP64 oneMKL 2026.2.2 GNU.
Use the [meson builds](../../meson/README.md#reproduction) for libproof.rlib
(c8affa09f0931c59bbf283390f4b3eb8439d6b02, unchanged production at PR 1fd54773)
and libinterim.rlib (0267ec7253af29c5de9ad895e48594595a38cc8a).
Set BLIS_DIR, OPENBLAS_LIB_DIR, MKL_DIR and LD_LIBRARY_PATH. With those rlibs under
$out, build the candidate from its production snapshot and use the current harness.

```bash
m=comparisons/projection/narrow
rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 \
  --crate-type rlib --crate-name bismuth "$candidate/src/lib.rs" -o "$out/libcandidate.rlib"
bash "$m/build.sh" "$out/narrow"
taskset -c 1-4 python3 "$m/run.py" "$out/narrow" final
taskset -c 1-4 python3 "$m/run.py" "$out/narrow" repeat --repeat
python3 "$m/score.py" "$out/narrow/final/raw.csv"
python3 "$m/score.py" "$out/narrow/repeat/raw.csv"
```

## Third series with other local jobs stopped

[Rerun](quiet-scores.csv) and [raw calls](quiet.csv). Same --repeat command with
destination quiet, after local compilation and reference jobs had finished. The VM
is still shared. All 192 processes passed. At four columns the new path beat proof
in another 16/16 paired processes. On four threads, seed 624179 lost all four pairs
to oneMKL (8.82 vs 8.13 ms), while 913057 split 2/4 (7.71 vs 8.24 ms).
At 64 columns OpenBLAS won both four-thread cells in every pair.
For 913057 with 64 columns and one thread the candidate again had a higher
median than proof, 127.15 vs 120.08 ms, with 2/4 wins. That branch bypasses
the new kernel. Check binary layout and repeat on the original gate host
before accepting the change.
