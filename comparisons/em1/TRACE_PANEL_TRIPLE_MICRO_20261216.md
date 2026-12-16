# AVX-512 final-three-panel micro-control — 2026-12-16

## Question

For a trace bank with an odd three-panel remainder, does one 24x6 kernel that
shares each packed B scalar across three 8-row A panels improve on the current
PR #29 schedule (one 16x6 fused pair followed by one 8x6 tail) without changing
any output bit?

This is an instruction-level control. It does **not** build Bismuth, time a
complete table, use the seven missing Em1 matrix blocks, reproduce the reported
4525 ms versus 95.6 ms result, or establish an Em1 speedup.

## Exact candidate

- PR: <https://github.com/oussama-lassiri/bismuth/pull/29>
- base: PR #29 commit `8381c412e1b1447ac1219da1b59039451a71fe85`
- candidate: `bfef6ce527567a36dd606536ee23f2476add43e4`
- pushed `src/complex.rs` blob: `7b231f04012286f483286033ca4c0e34a61a1be7`
- local source SHA-256: `addc1713a23f2af0a42794c21f510a34d50e9799cf771f90928d0a7e4fcac469`

The production change uses the 24x6 route only when exactly three U panels
remain. Wider banks consume pairs until the final three; one-panel tails and
all non-AVX-512 systems retain the established 8x6 route. The regression matrix
now includes `(s,t,len) = (21,21,2048)`, which exercises three U panels, four W
panels, both beta boundaries, two-part cancellation, dirty scratch, and late
range rejection when the Rust test is run.

## Control and method

- host CPU: Intel Xeon Platinum 8573C; AVX-512F and FMA present
- compiler: GCC 14.2.0
- build: `gcc -O3 -march=native -std=c17 -Wall -Wextra -Werror -o trace_panel_micro24 trace_panel_micro.c`
- control: the exact PR #29 16x6 intrinsic schedule plus the existing 8x6
  schedule, using one shared packed B panel
- candidate: the exact proposed 24x6 intrinsic schedule
- exactness: K = 1, 383, 384, 385; beta = 0, 1; all 144 output doubles compared
  by bit pattern
- timing: K = 384, 20,000 calls per cell, 12 alternating-order pairs per beta,
  two fresh-process rounds pinned separately to logical CPUs 0, 1, and 2
- retained executable SHA-256:
  `80094e92d7bafcc32954b69e3f188efee38634928698c680a0068e550f638831`

Physical-core topology and thermal/throttle counters were unavailable. Logical
CPU pinning is therefore process isolation evidence, not proof of distinct
physical cores or thermal equivalence.

## Exactness

All 48 fresh-process K/beta checks passed. Every one of the 144 output doubles
matched bit for bit in every check. The three lanes retain the same increasing-K
FMA sequence and the same beta-zero/beta-one epilogue as the independent calls.

## Timings

Positive percentages favor the 24x6 candidate. Medians are computed per raw
timing series; paired medians are the median of the twelve within-pair changes.

| Round | CPU | beta | wins | current median ns | 24x6 median ns | paired median | individual range |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 11/12 | 5210.578 | 3364.738 | 35.508% | -28.769%..51.990% |
| 1 | 0 | 1 | 12/12 | 5105.664 | 3053.287 | 36.925% | 12.571%..50.614% |
| 1 | 1 | 0 | 12/12 | 3989.122 | 2664.252 | 33.886% | 27.445%..46.380% |
| 1 | 1 | 1 | 12/12 | 4002.159 | 2422.602 | 39.430% | 29.550%..54.513% |
| 1 | 2 | 0 | 12/12 | 3911.833 | 2640.895 | 32.503% | 22.906%..49.515% |
| 1 | 2 | 1 | 12/12 | 5233.091 | 3161.626 | 39.682% | 14.868%..54.569% |
| 2 | 0 | 0 | 11/12 | 5581.970 | 3761.057 | 32.765% | -26.569%..49.535% |
| 2 | 0 | 1 | 12/12 | 5946.247 | 3650.707 | 39.522% | 17.896%..55.103% |
| 2 | 1 | 0 | 12/12 | 3977.034 | 2494.649 | 36.610% | 25.075%..45.278% |
| 2 | 1 | 1 | 11/12 | 4384.851 | 2735.702 | 33.681% | -14.604%..56.291% |
| 2 | 2 | 0 | 12/12 | 4332.235 | 2496.188 | 39.449% | 28.570%..49.601% |
| 2 | 2 | 1 | 12/12 | 4263.519 | 2685.962 | 36.161% | 23.964%..48.121% |

The candidate won 142/144 pairs. The two round-one/round-two losses occurred in
different CPU/beta cells, both when the candidate ran second, and were retained
rather than discarded. They prevent an all-pairs-win claim. Every cell median
favored the candidate by 32.503% to 39.682%.

## Static routing check

A separate mapping check covered every panel count from 1 through 512. Each
panel was selected exactly once; the only group widths were one, two, and a
final three. This checks dispatch coverage, not Rust compilation or arithmetic.

## Decision and remaining gate

The result is strong enough to keep the general three-panel implementation in
the draft PR, but it is **not performance-accepted**. This environment has no
Rust compiler, so no candidate binary, Rust-test result, full-table identity, or
`bench_openblas` timing is claimed.

Acceptance still requires an exact Rust 1.100.1 release build, the complete #19
correctness suite including the new 21x21 case, byte-identical n=800/six-table/
n=1216/n=1300 outputs, strict independent error replay, and alternating fresh-
process `bench_openblas` comparisons against an exact source-attested #19 build.
Reject on any output-byte change or accepted-cell regression.

## Raw artifact hashes

- source: `73cd9717b0e135734eefb94dbf204162f63f5ed587e66de076c51fddc0b536de`
- round 1 CPU0: `162cb731a72ef6109d2ea4f36ad336208f6442ad92bcc2e8d10214e308047751`
- round 1 CPU1: `70af5b352a63ff2f5ffea2f127a10a5851851a4afdb4dff9d37dd37c1963466b`
- round 1 CPU2: `39957dcf8b391219c83578f8c49a112439a553052511716f4b513ac75c0d1401`
- round 2 CPU0: `400a9f544e58b2d59f78342faa42097fdec62ba3eea9fd1991ab0b24dd03ed19`
- round 2 CPU1: `e8cdfd81f838e32737582b47557e5a79c2582c6ca8a182ba99c25b0e8cd21d77`
- round 2 CPU2: `b3c76d8efedb850bbf7f7be63e50733cf062118eaaa13cbc592a868071da52a1`
