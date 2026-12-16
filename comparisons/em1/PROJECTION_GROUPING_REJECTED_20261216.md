# Rejected AVX-512 projection grouping and prefetch follow-ups

**Date:** 16 December 2026  
**Production base:** draft PR #29, `ae836690be2ab4bdee3ec11f2db6b26718e6a99e`  
**Decision:** reject all variants; production source is unchanged.

## Question

The retained n=800 compact projection has `h=400`, hence 50 eight-row A
panels.  Its established `GP=2` schedule groups them into 25 independent
16x6 calls for each packed B panel.  The 24x6 kernel in draft PR #29 made a
three-panel grouping possible; a 32x6 extension made four-panel grouping
possible.  Both preserve every output lane's increasing-K FMA order.

A separate screen tested whether explicit software prefetch could reduce the
retained 24x6 kernel's packed-panel latency without changing arithmetic.

## Environment and controls

- Intel Xeon Platinum 8573C, AVX-512F/FMA; logical CPUs 0, 1 and 2 were
  pinned separately.  Physical-core topology and usable temperature/throttle
  counters were unavailable.
- GCC 14.2.0, flags:
  `-O3 -march=skylake-avx512 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`.
- Rust and Cargo were unavailable, so no Bismuth candidate was built.
- Each timed result is a fresh process.  Pair order alternates.  The timed
  processes skip the expensive oracle after a separate full oracle process;
  their output states this explicitly.
- Source SHA-256:
  `projection_gp3_micro.c` =
  `a97a2adaf630ee9b4c1eea2e282779593c6b86021501d2de50b91d477900f11d`.
- Binary SHA-256:
  `c0925a4df6f70007acda19ca465919f5740b4d7ef67e980850a7abd26bee8ef5`.
- Disassembly SHA-256:
  `72897d99e6d4ff7bb61285c51d3f4b4221a43e1f6f2c722b7853fab8d1077d31`.

## Correctness

For every K from 1 through 512 and both beta-zero and beta-one boundaries,
the 50-panel GP=2, GP=3, GP=4 and named-register GP=4 schedules matched a
separate non-vectorized scalar `fma` oracle bit for bit.  That is 2,457,600
live outputs per schedule and 9,830,400 equality comparisons in the full run.
Untouched output bytes were initialized independently.  Both GP=4 kernels
emitted 24 vector FMAs per K step and no stack reference inside the hot K
loop.  The named-register form also removed the original GP=4 kernel's
1.4 KiB accumulator spill before the output epilogue.

The prefetch control likewise matched its scalar-FMA oracle for K=1...512,
both beta paths and all four modes (baseline and distances 2, 4 and 8):
589,824 live outputs.  Prefetch source SHA-256 is
`b119fb9ec694f148335e6879378057f43cdb691c049cc17524b52db1a156dacb`;
binary SHA-256 is
`9c56e471db3193edfeff118a5819487a14e414fef4224f4c501d7d2587ba65e3`.

This establishes arithmetic equivalence for the standalone schedules, not
integrated Rust equivalence.

## GP=3 result: reject

At K=384, 10,000 complete 50-panel plane schedules per fresh process and six
reversed-order pairs per CPU/beta cell produced:

| Cell | wins | median GP=3 reduction |
|---|---:|---:|
| CPU0 beta0 | 3/6 | -2.462% |
| CPU0 beta1 | 3/6 | +0.850% |
| CPU1 beta0 | 2/6 | -1.502% |
| CPU1 beta1 | 6/6 | +11.844% |
| CPU2 beta0 | 4/6 | +6.375% |
| CPU2 beta1 | 3/6 | +3.909% |

Only one cell won every pair.  Three medians were flat or negative and
individual order-sensitive deltas reached roughly +/-50%.  Do not implement
GP=3 from a selected favorable cell.

Raw log SHA-256:
`792517afc3c0798cea241db18c225a9424926da061966c5227cc8000e08bb53c`.

## GP=4 result: reject

At K=384 the wider schedule was more promising: 30/36 pairs won and all six
cell medians were positive (3.670%, 7.021%, 8.206%, 8.147%, 12.450% and
9.913%).  It still failed the gate because CPU0/beta0 won only 3/6,
CPU2/beta1 won 4/6, and several wins were below 3%.

More importantly, K=384 is not the reported n=800 projection depth.  For
`h=400`, production splits the work into two K=200 passes.  At K=200, 20,000
complete schedules per fresh process gave:

| Cell | wins | wins above 3% | median GP=4 reduction |
|---|---:|---:|---:|
| CPU0 beta0 | 4/6 | 4/6 | +11.247% |
| CPU0 beta1 | 3/6 | 1/6 | +0.594% |
| CPU1 beta0 | 5/6 | 5/6 | +15.601% |
| CPU1 beta1 | 4/6 | 4/6 | +6.974% |
| CPU2 beta0 | 1/6 | 1/6 | -8.160% |
| CPU2 beta1 | 3/6 | 2/6 | -0.153% |

The exact report-shaped depth regressed on CPU2 and was not stable at the
beta-one boundary.  This overrides the favorable K=384 subset.

Raw log SHA-256: K=384
`a789d7698c7b6d96e0630b726cc439da15236bb976b1e079de06f70c911a5d0e`;
K=200
`4b8b2bcb4cf77911abddd08e205302f6be8bb69c6773e3a5afe9c0b53f68110c`.

### Spill-free GP=4 follow-up: reject

The original 32x6 control kept all accumulators in registers inside K but
stored them to a 1.4 KiB stack frame before its generic output loop.  A second
kernel named all 24 accumulators and fully unrolled the output epilogue.  Its
disassembly has no accumulator stack spill at all.  At K=200 it still won only
21/36 pairs; cell medians were +4.603%, -9.070%, +2.485%, +2.173%, -2.599%
and +1.644%.  Only 16/36 pairs exceeded the 3% gate.  Removing the compiler
artifact therefore did not make four-panel grouping repeatable.

Raw log SHA-256:
`ee4b1bf1bf1b1cf5a713ec0cb59a92a74ae8f486e2b2266dea10db8f3ebbf27e`.

## Software-prefetch result: reject

The initial CPU0 screen at K=384, beta one, four reversed-order pairs and
both one-bank and 12-bank working sets changed sign with order and working-set
size for every tested distance.  Distance two won 2/4 hot pairs and 3/4 bank
pairs; distances four and eight also retained losses and large outliers.
Because the screen already failed repeatability, it was not expanded into a
production patch.

## Decision and next gate

Keep draft PR #29 exactly at `ae836690...`; do not change `GP`, add either
32x6 kernel, or add explicit prefetch.  The next valid gate remains an exact Rust
1.100.1 build of PR #29, all #19 tests, byte-identical n=800/batch6/n=1216/
n=1300 captures and strict reference replay, followed by alternating
`bench_openblas` against a source-attested #19 build.  The original seven
scientific blocks, reported oneMKL cell, physical thermal evidence, genuine
ensemble, openQCD/deflation, QUDA, GPU basis/projection, Arm/Hopper,
distributed and full-configuration gaps remain open.

No Em1 speedup, competitor closure or merge is claimed.
