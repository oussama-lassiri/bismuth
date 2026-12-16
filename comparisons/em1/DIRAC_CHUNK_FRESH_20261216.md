# Fresh PR22/PR23 Dirac chunk diagnostic · 16 December 2026

Status: diagnostic only. These are fresh-process generated-lattice runs, not
openQCD, a genuine Em1 ensemble or an accepted hardware result. The host
exposed no temperature or throttle counters. PR27 was not compiled and is not
represented by any timing below.

## Exact inputs and controls

- host: Intel Xeon Platinum 8573C, Linux 6.18.64, x86-64
- per-process affinity: CPUs 0-5; no system setting was changed
- PR22 source commit: `843b78f94e4492a6d7adee351e5f0a1988d38f8b`
- PR23 source commit: `626259a07a4384c57ff924f763666791e933936e`
- PR22 `bench_dirac_scale`: `e24e8386a79f85135ded9bf2a3df082129e22107a95402d80df69a2518755e01`
- PR23 `bench_dirac_scale`: `44ff9334f234f65304c06e14203ef9dda9e61b8b7166bb7470da9ba1ebcaf5e0`
- PR22 solver source: `b9c8f04cd02d3880fd9169b6d8b5824c0c0af945b69b6db60b9d926cc7c3bdba`
- PR23 solver source: `859e7e1c5cda6c671b24503ed9c2560f547f8c19a193ebdacc19413455e7176`
- each cell used two fresh processes per build with reversed order
- every build/size pair had identical iterations, restarts, independent
  residual and solution checksum

## Raw Dirac results

Times are milliseconds. A positive paired delta means PR23 was faster.

| Half volume | Round/order | PR22 | PR23 | Paired delta | Iterations | Independent residual | Checksum |
|---:|---|---:|---:|---:|---:|---:|---|
| 512 | PR22, PR23 | 3909.588572 | 3517.066857 | +10.040% | 381 | 1.55646879308512959e-13 | f41d6808609681bf |
| 512 | PR23, PR22 | 4100.428585 | 3695.305531 | +9.880% | 381 | 1.55646879308512959e-13 | f41d6808609681bf |
| 768 | PR22, PR23 | 5612.985607 | 4802.387895 | +14.441% | 479 | 2.03050857530911209e-13 | b718bb059a70a93a |
| 768 | PR23, PR22 | 5745.170764 | 6061.961154 | -5.514% | 479 | 2.03050857530911209e-13 | b718bb059a70a93a |
| 1024 | PR22, PR23 | 4129.751844 | 3881.623523 | +6.008% | 330 | 1.21538509900829136e-13 | 9e6f6f39f3bd0560 |
| 1024 | PR23, PR22 | 5090.527741 | 4165.113402 | +18.179% | 330 | 1.21538509900829136e-13 | 9e6f6f39f3bd0560 |
| 1536 | PR22, PR23 | 5772.965214 | 6388.044697 | -10.654% | 459 | 2.01233095511106637e-13 | b6b75c24908f44ba |
| 1536 | PR23, PR22 | 6835.651669 | 6443.634976 | +5.735% | 459 | 2.01233095511106637e-13 | b6b75c24908f44ba |
| 2048 | PR22, PR23 | 5169.365916 | 5114.779096 | +1.056% | 309 | 1.97027646242028712e-13 | 244a76f1f8083711 |
| 2048 | PR23, PR22 | 6047.555646 | 5777.352319 | +4.468% | 309 | 1.97027646242028712e-13 | 244a76f1f8083711 |
| 4096 | PR22, PR23 | 14407.081365 | 11321.554465 | +21.417% | 458 | 1.72598782694970172e-13 | e7a2bf5007475380 |
| 4096 | PR23, PR22 | 12402.240571 | 13014.475868 | -4.936% | 458 | 1.72598782694970172e-13 | e7a2bf5007475380 |

Median-of-two reductions for PR23 were 9.958% at 512, 4.348% at 768,
12.728% at 1024, -1.769% at 1536, 2.896% at 2048 and 9.225% at 4096.
Only 512 and 1024 won both reversed-order pairs and cleared 3% in both.
The other sizes remain unresolved; the medians are descriptive, not an
acceptance score.

## `bench_openblas` n=1300 invariance control

Generated data were created once by the exact PR22 executable. Both builds
were then run in fresh processes in reversed order, two timed calls per
process. All four 441-entry captures were byte-identical:

`f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37`

| Round/order | PR22 median ms | PR23 median ms | PR22 samples | PR23 samples | Peak MiB |
|---|---:|---:|---|---|---:|
| PR22, PR23 | 5338.740 | 5351.474 | 5430.555, 5246.924 | 5504.024, 5198.925 | 1051.6 / 1051.5 |
| PR23, PR22 | 5344.991 | 5658.590 | 5503.358, 5186.624 | 5905.080, 5412.100 | 1051.4 / 1051.5 |

The table timing is intentionally not ranked: this old PR22/PR23 table path is
not the current contraction candidate and the host lacks thermal telemetry.
The useful result is exact output invariance across the Dirac-only change.

## Fresh parent correctness replay

The exact PR22 and PR23 binary sets were each re-executed after the timings.
Both passed 84/84 checks: 67 library tests, four cancellation-torture tests,
seven Dirac correctness tests and six solver correctness tests. This revalidates
the two measured parent binaries only; it is not a PR27 test result.

## Unresolved-cell follow-up

Two further reversed-order pairs were run at every initially unresolved size.
They reproduced the same iterations, residuals and checksums:

| Half volume | Round/order | PR22 ms | PR23 ms | Paired delta |
|---:|---|---:|---:|---:|
| 768 | PR22, PR23 | 5833.717851 | 4541.559149 | +22.150% |
| 768 | PR23, PR22 | 5221.669337 | 4989.405219 | +4.448% |
| 1536 | PR22, PR23 | 8098.496339 | 7747.389210 | +4.335% |
| 1536 | PR23, PR22 | 7032.194467 | 7429.213399 | -5.646% |
| 2048 | PR22, PR23 | 5159.236499 | 4448.160739 | +13.783% |
| 2048 | PR23, PR22 | 5222.782130 | 5072.286340 | +2.882% |
| 4096 | PR22, PR23 | 15845.533586 | 12324.987127 | +22.218% |
| 4096 | PR23, PR22 | 10938.059837 | 12604.403696 | -15.234% |

Across all four pairs the median reductions are +13.791% at 768, -0.036% at
1536, +1.973% at 2048 and +7.012% at 4096. The 768 series still contains one
loss; 1536 and 4096 each have two wins and two losses; and two of the four 2048
wins fail the 3% gate. All four remain unresolved. None of these medians may be
presented as an accepted speedup.

## Four-pair winner follow-up

The initially clean 512 and 1024 cells received the same two additional
reversed-order pairs:

| Half volume | Round/order | PR22 ms | PR23 ms | Paired delta |
|---:|---|---:|---:|---:|
| 512 | PR22, PR23 | 4114.205165 | 3881.344300 | +5.660% |
| 512 | PR23, PR22 | 4787.686999 | 3423.929106 | +28.485% |
| 1024 | PR22, PR23 | 4593.200473 | 4515.576136 | +1.690% |
| 1024 | PR23, PR22 | 4047.517554 | 4129.020136 | -2.014% |

The four-pair median reductions are +12.201% at 512 and +4.916% at 1024.
Only 512 wins all four pairs above 3%. The 1024 cell is downgraded to
unresolved because one new pair is below 3% and the other reverses.

## CPU-budget holdout at half volume 512

The remaining six-CPU winner was then checked with one, two and four pinned
CPUs, two fresh reversed-order pairs per budget:

| CPUs | Round/order | PR22 ms | PR23 ms | Paired delta |
|---:|---|---:|---:|---:|
| 1 | PR22, PR23 | 1241.813443 | 1111.571781 | +10.488% |
| 1 | PR23, PR22 | 1148.642901 | 1187.134830 | -3.351% |
| 2 | PR22, PR23 | 2172.448122 | 2281.167533 | -5.004% |
| 2 | PR23, PR22 | 1388.450791 | 1710.919453 | -23.225% |
| 4 | PR22, PR23 | 2093.742624 | 1622.470310 | +22.509% |
| 4 | PR23, PR22 | 1604.254137 | 1601.980240 | +0.142% |

Iterations, residuals and checksums stayed identical. The six-CPU 512 timing
win does not generalize across CPU budgets: one CPU changes sign, two CPUs lose
both pairs, and one four-CPU pair is below 3%. Absolute scaling on this shared
host is also non-monotonic, so these holdouts are rejection evidence rather
than a thread-scaling score.

At this same half volume, exact PR27 source blob
`77765021ec91e50d7a2b9a64813507a412e0cd67` predicts a 256-site chunk for
one and two workers and a 128-site chunk for four and six. It now also caps
site-pass workers to the available jobs: 1/2/4/4 workers for requested budgets
1/2/4/6. That policy directly targets the newly exposed budget dependence, but
it remains an uncompiled scheduler hypothesis rather than measured evidence.

## Rejected archived scheduler controls

Three older PR21 binaries differed only in worker selection around fixed
256-site chunks. Their exact `bench_dirac_scale` SHA-256 values were:

- all requested workers: `555e61b04f931bb2c54496de370b1a04726602af63c48194fdf5dd5dc49b65c0`
- serial through half volume 512: `34ba7d8c4c694f210fa90f07f5123aee777c499dd027c256703d3ab2c7f95128`
- workers capped to available jobs: `0a151822c04cdb927c563ca510f5cdebf1cfe9646292915520745061dc546ee6`

The all-worker source passed its retained 83 checks. The capped build retained
only 66 library checks, and the serial directory retained no standalone tests,
so neither can be promoted. More importantly, three cyclic fresh-process
six-CPU runs showed that their mutex reduction order changed the workload:

| Variant | Times ms | Iterations | Checksums |
|---|---|---|---|
| serial | 2262.901, 3699.271, 2633.727 | 371 / 371 / 371 | `27f077570be1d0b6` all three |
| capped jobs | 5130.474, 3168.433, 5471.792 | 375 / 377 / 396 | three different |
| all workers | 6239.828, 6107.089, 5792.545 | 381 / 394 / 389 | three different |

Every run converged and its reported residual matched an independent residual,
but capped/all-worker solution checksums also changed each run. Those timings
compare different iteration paths and are rejected. This confirms that any
worker-cap experiment must retain PR22's fixed-index reductions. PR27 commit
`b73b85c54fbe62aeb657fc0fab0313039d1b77fb` therefore caps only independent
site passes; reduction code and order remain unchanged. Its solver SHA-256 is
`9e973355c5e709857535a645f04427631d1c207e6f9cc752709b5ad0466872cb`.
An independent mirror passed 97,799 chunk-optimality, coverage and worker-bound
checks, but no Rust binary exists yet.

## Decision and next experiment

PR23 remains accepted only for its previously gated cells. The fresh data
support preserving its 128-site choice only in the existing six-worker 512
cell; they reject treating it as a general CPU-budget improvement. Compile
PR27 head
`b73b85c54fbe62aeb657fc0fab0313039d1b77fb`, run all 84 correctness checks,
then alternate PR23/PR27 at the same six sizes plus 256 and 1216. Require the
same iterations, independent residuals and checksums, unchanged n=800/batch6/
n=1300 table captures, non-increasing throttle counters and both paired wins
above 3% before accepting a cell.
