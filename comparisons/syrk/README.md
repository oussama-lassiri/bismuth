# Symmetric rank-k updates on one CPU

14 December 2026 · [PR #1](https://github.com/oussama-lassiri/bismuth/pull/1) · Review evidence for [d4a9c49](https://github.com/oussama-lassiri/bismuth/commit/d4a9c49c6f84e1dfd742dacd216493a3e785d700). The production change is confined to `src/blis.rs`.

**The revised implementation was faster than the preceding PR code in 84 of 152 eligible comparisons in the first two passes.** Requiring every available repeat to agree leaves **79 faster, 73 unresolved and zero consistently slower**. A native competitor still led in 147 of those 152 cases. The other five were unresolved. This experiment closes no market-wide performance claim.

## What changed

For an overwrite of one triangle of AAᵀ or AᵀA, partition the output into two diagonal triangles and one rectangle. Each diagonal block uses the existing masked kernel. Only the required rectangle is multiplied. The larger diagonal block is visited first so both packing buffers are large enough for the remaining work. Each dot product uses the full reduction dimension in one panel.

The new route requires AVX2 and FMA, a single available worker, nonzero α, zero β, 96 ≤ n < 256, 0 < k ≤ 384 and n²k ≥ 2²⁰. Single precision additionally requires k ≥ 128. Existing routes handle accumulation, other shapes and other machines.

| Precision | Eligible cases | Faster in A and B | Unresolved in A and B | Median time reduction A / B | Native competitor ahead |
|---|---:|---:|---:|---:|---:|
| f64 | 89 | 50 | 39 | 16.3% / 15.6% | 85 |
| f32 | 63 | 34 | 29 | 13.9% / 16.1% | 62 |

The medians describe the distribution of per-case time ratios. No throughput average determines a win. At f64 n = k = 128 with contiguous input, time dropped 23.6% and 22.3% against the previous PR code. It was still 1.79 and 1.88 times oneMKL's time.

[Every comparison](scores.csv) · [Raw A/B samples](raw.csv) · [Four additional boundary passes](recheck.csv) · [Heap measurements](heap.csv) · [Binary hashes](inputs.sha256)

## Rejected options and risks

- A single full-width packed triangle grew peak Rust allocation for the f64 128 case from 166,016 to 266,368 bytes. The two-block version used 133,248 bytes. At n = 255 and k = 384 the corresponding baseline and final peaks were 1,512,064 and 798,848 bytes. These are additional live allocation requests during a fresh call, excluding input and output buffers. They exclude allocator overhead, stack and native library memory. The counter uses the default reallocation implementation, which can count both old and new storage during growth.
- The [first two-block trial](https://github.com/oussama-lassiri/bismuth/tree/b0a0f2171c182fa361ee013d878a2ca191a2db3d/comparisons/syrk) included short f32 reductions. Boundary reruns C/D and E/F both flagged f32 (211,25) and (239,19) against the prior PR. That route was withdrawn for all short f32 reductions. The first C/D rerun overlapped separate builds. E/F ran after those builds.
- In the final A/B suite, one of the 98 unchanged controls, f32 (139,385), timed slower against the previous PR. Neither boundary repeat confirmed that result. Keep it open for a quiet host. No eligible case met the slowdown threshold in any of the three run pairs against either Bismuth baseline.
- The deterministic square and random cohorts were used during development. The boundary sweep started as a holdout and informed the f32 restriction. Treat these as regression data going forward. A fresh independent workload is still needed. The 112 additional closed-form checks cover poisoned inputs, untouched triangles, minimal lengths, padding and both precisions.

## Measurement protocol

The same shared Xeon Platinum 8573C VM, logical CPU 3, Rust 1.100.1, Linux x86-64, release optimization, one code generation unit, 64-byte function alignment. `interim` rebuilds the PR base 0267ec7253af29c5de9ad895e48594595a38cc8a. `base` rebuilds 70c5539480748942b222cc2d9131a182a5d640c7. The source trees were checked against GitHub and the same prebuilt library objects were reused between trials. Neither is an archived i9 acceptance binary. The original gate, ticket cap and complexity rules still apply.

Each suite uses fresh processes in opposite orders, one warmup, then 12 individually checked calls per cell. The 250 cells include 60 square, 80 pseudorandom and 110 boundary cases. Flags 1, 2 and 4 select row-major, upper and transpose respectively. Unset flags select column-major, lower and no transpose. α is 1 when flags are zero and −1.25 otherwise. β is zero. Integer products and scaled results fit exactly in either precision. Every call must match the independent integer oracle including the untouched storage. Preparation and verification are outside the timer. Internal packing and API costs are included. Cold allocation is measured separately.

For each pass use the full median and the medians of odd and even rounds. A faster rating requires all six candidate/reference ratios in a pair of passes below 1/1.05. Slower requires all six above 1.05. Other results remain unresolved. The native peer listed has the largest minimum ratio. A win over all peers would require passing against every one. Boundary passes C/D and E/F compare the three Rust builds again. The main and boundary sweeps contain 36,000 and 15,840 timed calls respectively, excluding warmup. The screen does not imply statistical significance.

## Reproduce

From the repository root with the three LP64 library paths from [the comparison instructions](../README.md), both Git commits available and a fresh output directory, run the following. Substitute an available CPU ID for 3.

```sh
taskset -c 3 bash comparisons/syrk/run.sh /tmp/bismuth-syrk
python3 -I comparisons/syrk/report.py | diff -u comparisons/syrk/scores.csv -
```

The native sweep uses OpenBLAS 0.3.34 Haswell, oneMKL 2026.2.2 GNU LP64 and BLIS 1.1. Dependencies are confined to comparison executables. Arm, GPUs, hybrid cores, multi-worker performance, sustained concurrency, nonzero β and application data remain outside this result.

## Floating-point cross-check and validation

The [ordinary Rust comparison](rust.csv) uses the existing non-integer f64 inputs. Pass A runs the preceding PR executable then the candidate. Pass B reverses them. Both used the locked comparison manifest in release mode, built from outside the root Cargo configuration, with native library variables unset. Each executable ran on CPU 3 with `--separate`. At side 128, the only eligible symmetric case in that suite, maximum absolute error was 1.42 × 10⁻¹⁴ for both builds, faer and OxiBLAS.

| Build or competitor | Pass A median µs | Pass B median µs |
|---|---:|---:|
| Prior Bismuth | 117.25 | 101.99 |
| Revised Bismuth | 81.23 | 78.66 |
| faer 0.24.4 in the revised run | 38.56 | 39.09 |
| OxiBLAS 0.2.4 in the revised run | 43.30 | 43.65 |

The unaffected 256-product batch at side 64 initially flagged slower. Four more fresh runs with `--separate --outer` measured only Bismuth's same batch calls, alternating executable order. The four median ratios were 1.112, 1.086, 0.988 and 1.001. Treat that control as unresolved. Do not credit the apparent improvement on the unchanged side-512 general product either.

The [previous executable](../evidence/separate.sha256) begins with hash 614b66fa. The revised comparison executable SHA-256 is `339f1195ebaba5aca64e2cb86957c1d3b126f02f2385e903946cede6a4473d24`. The two Rust competitors have only this narrower coverage. Strided f32/f64 comparisons against them remain open.

On the revised code, 105 root release tests and 71 overlapping offline core tests passed. The separate one-CPU OpenBLAS check reported 646 cases per precision without a failure. The independent consumer ran and Arm64 compilation passed. No native Arm measurements were taken.
