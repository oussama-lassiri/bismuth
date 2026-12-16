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

## 21x21 prepacked trace-bank holdout

A separate control then exercised the complete kernel bank for the report's
21-operator shape: three U panels, four six-column W panels (including the
three-column live tail), three real planes and K=384. It still excludes packing,
complex folding, cancellation repair and publication, but it tests all twelve
kernel groups that feed one prepacked 21x21 trace bank instead of one isolated
group.

All 12 fresh-process exactness cells (two rounds x three logical CPUs x two beta
values) matched all 1,728 stored doubles bit for bit: 20,736 bit-pattern
comparisons. Timing again used 12 alternating pairs per cell, now with 2,000
complete banks per measurement.

| Round | CPU | beta | wins | current median ns/bank | 24x6 median ns/bank | paired median | individual range |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 12/12 | 60870.326 | 39620.798 | 36.286% | 21.187%..53.327% |
| 1 | 0 | 1 | 11/12 | 66059.700 | 46163.973 | 39.304% | -3.758%..54.087% |
| 1 | 1 | 0 | 12/12 | 49148.849 | 29296.227 | 38.530% | 32.012%..45.696% |
| 1 | 1 | 1 | 12/12 | 48437.126 | 30295.207 | 35.654% | 19.653%..49.664% |
| 1 | 2 | 0 | 12/12 | 49370.346 | 31113.142 | 34.408% | 21.542%..66.006% |
| 1 | 2 | 1 | 12/12 | 47396.179 | 30080.194 | 39.693% | 12.340%..45.399% |
| 2 | 0 | 0 | 12/12 | 73462.244 | 45277.001 | 38.173% | 20.038%..55.440% |
| 2 | 0 | 1 | 12/12 | 65845.615 | 37990.884 | 40.999% | 30.272%..56.821% |
| 2 | 1 | 0 | 12/12 | 45799.052 | 30021.096 | 35.538% | 30.526%..53.733% |
| 2 | 1 | 1 | 12/12 | 46875.307 | 28721.347 | 39.950% | 31.466%..45.463% |
| 2 | 2 | 0 | 12/12 | 48053.596 | 29322.413 | 39.063% | 19.049%..51.245% |
| 2 | 2 | 1 | 12/12 | 51456.405 | 29780.213 | 44.911% | 32.385%..56.837% |

The bank candidate won 143/144 pairs. Its one retained loss was -3.758% in the
first CPU0/beta1 round; the independent repeat won all 72 pairs. Every cell
median favored 24x6 by 34.408% to 44.911%.

GCC 14.2 disassembly provides one additional guard against a misleading result:
the 24x6 hot K loop uses 18 vector FMAs and six B broadcasts with no stack
reference inside the loop. Its accumulator stores/loads occur only in the
post-loop epilogue/alias dispatch. This is GCC control-code evidence, not proof
of Rust/LLVM code generation.

## Five-panel generalization holdout

The production dispatcher can encounter a final group of three after earlier
pairs. A five-panel control therefore compared the old pair+pair+tail schedule
with the candidate pair+triple schedule across the same four W panels, three
real planes and K=384. This exercises the triple at panel offset two rather
than only at the start of a row.

All 12 exactness cells matched all 2,880 stored doubles bit for bit: 34,560
bit-pattern comparisons. Across 144 alternating pairs the candidate won 141.
All three losses were retained in round one; the independent repeat won all
72 pairs. Every CPU/beta cell median favored pair+triple by 19.242% to 34.218%
in round one and 22.672% to 30.255% in round two. The smaller gain than the
three-panel bank is expected because the first pair is identical in both
schedules.

| Round | CPU | beta | wins | old median ns/bank | candidate median ns/bank | paired median | individual range |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 12/12 | 90875.440 | 59373.319 | 34.218% | 12.514%..46.859% |
| 1 | 0 | 1 | 11/12 | 85726.545 | 63474.780 | 21.929% | -27.835%..38.482% |
| 1 | 1 | 0 | 12/12 | 69324.098 | 53312.456 | 23.624% | 2.842%..35.054% |
| 1 | 1 | 1 | 12/12 | 75435.970 | 60152.723 | 19.242% | 1.464%..30.930% |
| 1 | 2 | 0 | 11/12 | 71590.885 | 51486.205 | 27.710% | -14.334%..38.303% |
| 1 | 2 | 1 | 11/12 | 68864.697 | 50975.162 | 25.537% | -30.363%..47.746% |
| 2 | 0 | 0 | 12/12 | 86234.567 | 65469.027 | 22.672% | 8.898%..41.769% |
| 2 | 0 | 1 | 12/12 | 91108.926 | 66081.208 | 24.420% | 9.400%..45.895% |
| 2 | 1 | 0 | 12/12 | 70111.238 | 50274.528 | 30.255% | 12.854%..57.071% |
| 2 | 1 | 1 | 12/12 | 66750.133 | 49651.558 | 26.535% | 17.790%..59.307% |
| 2 | 2 | 0 | 12/12 | 68401.131 | 50499.221 | 25.335% | 13.795%..40.510% |
| 2 | 2 | 1 | 12/12 | 78296.507 | 56890.350 | 29.474% | 9.729%..49.605% |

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
- 21x21 control source: `b6ca42d7b81438330aa3d26e1be7bbc2cd4bbd1e873638a20a12ff78e7a457f7`
- 21x21 executable: `bd4368bdd0d42ef0af0f8cb844327c65ce1d5c7813de52a6a3ec4b19530505d5`
- 21x21 round 1 CPU0/1/2: `2dc079b4e7c853e460405601a4524fe52f2b02df137c0360daac03018058af15`, `b3ab13e07fc99903d95dd9cac571380c58278c2df61919924f6e089785f4328b`, `89e1e0a50c325883bf6e79c120af558cdf3e80ed8c1700047624ad2ce2bdd817`
- 21x21 round 2 CPU0/1/2: `37dba109f9823666e633480728fc1e54dbc362d20d48f116f9543448f46538f0`, `3d27956a48a836bcef9ea963d5eaa8db684f8a6e657aeaf85589247e513f5395`, `f6297690b912fb111cb225fe99a08004df7662c58f64853a736e4a2a5abe041b`
- five-panel source: `5fecf2cdbfde12e1dbafbcda1f72ec92600f1fc697fe1ff12f81e7a7dd4ed289`
- five-panel executable: `1de5a9f98f3c9a551ac153ba0971a6ff270729f58cfad143783aa8762192a6ba`
- five-panel round 1 CPU0/1/2: `fcd2c8a593d8b1b3e6710b93c24f6bcd8d9d91e9c65c797a48bdd14234345774`, `5176a16046184558306bbb218cc13acaf9b69fd866980148105595f36adbe0d1`, `35652a8e019cb3ee5be65cdc6a8817f91acda524ea88247e6cc9997e30fbc97a`
- five-panel round 2 CPU0/1/2: `b8044a015509f290e186e91a85ecbbcf1ac763248aa5b17d8ea1f19dbda1c6f9`, `3989579c632a26045b09301057d602281f6f25390a5927642360698c3484d142`, `6b5b9300ccf3bd0306668439463727a78ae64b9026da26945bb2a6c92023b5aa`
