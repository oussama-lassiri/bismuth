# AVX-512 final-three-panel micro-control — 2026-12-16

## Question

For a trace bank with an odd three-panel remainder, does one 24x6 kernel that
shares each packed B scalar across three 8-row A panels improve on exact #19's
three independent 8x6 calls without changing any output bit?

This is an instruction-level control. It does **not** build Bismuth, time a
complete table, use the seven missing Em1 matrix blocks, reproduce the reported
4525 ms versus 95.6 ms result, or establish an Em1 speedup.

## Exact candidate

- PR: <https://github.com/oussama-lassiri/bismuth/pull/29>
- base: PR #19 `e416608f8ae7bfa5ddbfbaac39d604818f96b088`
- rejected adjacent-pair checkpoint: `8381c412e1b1447ac1219da1b59039451a71fe85`
- retained candidate: `ae836690be2ab4bdee3ec11f2db6b26718e6a99e`
- pushed `src/complex.rs` blob: `42461137f523d60e18d8f52615df23df315dbbd9`
- local source SHA-256: `df5c928ef1a76e7c217dfa0f47083ef5af4732caa1bce6ff932c3b13653e0b11`

The production change uses the 24x6 route only when exactly three U panels
remain. Every other panel, including panels before the final three, retains
#19's established 8x6 route. This deliberately excludes the historical 16x6
trace schedule, which lost three of four full n=1216 pairs and was rejected on
15 December. The regression matrix
now includes `(s,t,len) = (21,21,2048)`, which exercises three U panels, four W
panels, both beta boundaries, two-part cancellation, dirty scratch, and late
range rejection when the Rust test is run.

## Control and method

- host CPU: Intel Xeon Platinum 8573C; AVX-512F and FMA present
- compiler: GCC 14.2.0
- build: `gcc -O3 -march=native -std=c17 -Wall -Wextra -Werror -o trace_panel_micro24 trace_panel_micro.c`
- retained control: exact #19, three independent 8x6 calls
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

## Superseded pair-plus-tail localization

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

These first captures compared 24x6 with the subsequently removed 16x6-plus-8x6
staging route. They localize the kernel but are not the retained production
comparison. The candidate won 142/144 pairs. The two round-one/round-two losses occurred in
different CPU/beta cells, both when the candidate ran second, and were retained
rather than discarded. They prevent an all-pairs-win claim. Every cell median
favored the candidate by 32.503% to 39.682%.

## Static routing check

A separate mapping check covered every panel count from 1 through 512. Each
panel was selected exactly once; the only group widths were one and a final
three. This checks dispatch coverage, not Rust compilation or arithmetic.

## Superseded 21x21 pair-plus-tail holdout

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

## Superseded five-panel pair-plus-tail holdout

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

## Retained final-three route against exact #19

After the historical full-table rejection was rediscovered, the adjacent-pair
dispatch was removed. The controls were rerun against the true #19 trace
baseline: three independent 8x6 calls for the 21x21 bank, and five independent
8x6 calls for the five-panel bank. The candidate uses only one final 24x6 group;
earlier panels remain independent 8x6 calls.

All 12 three-panel cells matched all 1,728 outputs, and all 12 five-panel cells
matched all 2,880 outputs: 55,296 bit-pattern comparisons. The three-panel bank
won all 144 alternating pairs. The five-panel bank won 143/144; the retained
round-one loss was -6.297%, and the repeat won all 72 pairs.

| Shape | Round | CPU | beta | wins | #19 median ns/bank | candidate median ns/bank | paired median | individual range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 panels | 1 | 0 | 0 | 12/12 | 119981.342 | 48094.095 | 57.928% | 48.520%..74.718% |
| 3 panels | 1 | 0 | 1 | 12/12 | 118172.269 | 46046.552 | 62.965% | 51.517%..71.226% |
| 3 panels | 1 | 1 | 0 | 12/12 | 77031.923 | 28781.742 | 62.500% | 54.149%..67.489% |
| 3 panels | 1 | 1 | 1 | 12/12 | 73982.807 | 28159.669 | 62.182% | 58.524%..65.951% |
| 3 panels | 1 | 2 | 0 | 12/12 | 74715.185 | 28888.524 | 59.682% | 47.059%..67.850% |
| 3 panels | 1 | 2 | 1 | 12/12 | 74529.905 | 27521.609 | 62.391% | 60.423%..70.555% |
| 3 panels | 2 | 0 | 0 | 12/12 | 119056.973 | 46746.859 | 63.816% | 49.407%..71.901% |
| 3 panels | 2 | 0 | 1 | 12/12 | 114044.517 | 46082.078 | 60.672% | 53.298%..63.795% |
| 3 panels | 2 | 1 | 0 | 12/12 | 75890.963 | 28579.852 | 61.291% | 53.648%..67.837% |
| 3 panels | 2 | 1 | 1 | 12/12 | 74468.538 | 29009.609 | 61.393% | 54.968%..67.589% |
| 3 panels | 2 | 2 | 0 | 12/12 | 82087.121 | 30488.984 | 63.235% | 56.534%..71.118% |
| 3 panels | 2 | 2 | 1 | 12/12 | 76828.011 | 28910.745 | 63.238% | 55.704%..74.585% |
| 5 panels | 1 | 0 | 0 | 12/12 | 194361.194 | 120232.653 | 36.813% | 25.396%..48.082% |
| 5 panels | 1 | 0 | 1 | 12/12 | 191223.622 | 121434.992 | 31.769% | 0.885%..44.794% |
| 5 panels | 1 | 1 | 0 | 11/12 | 124435.365 | 77563.375 | 37.834% | -6.297%..43.972% |
| 5 panels | 1 | 1 | 1 | 12/12 | 123985.183 | 79208.572 | 35.316% | 1.470%..43.179% |
| 5 panels | 1 | 2 | 0 | 12/12 | 128619.651 | 77716.835 | 37.574% | 16.907%..59.403% |
| 5 panels | 1 | 2 | 1 | 12/12 | 128589.131 | 78572.152 | 39.120% | 11.393%..59.734% |
| 5 panels | 2 | 0 | 0 | 12/12 | 189544.197 | 118911.516 | 39.141% | 30.682%..50.690% |
| 5 panels | 2 | 0 | 1 | 12/12 | 203699.692 | 125078.018 | 42.595% | 24.633%..59.484% |
| 5 panels | 2 | 1 | 0 | 12/12 | 126872.484 | 77657.215 | 39.596% | 33.988%..52.769% |
| 5 panels | 2 | 1 | 1 | 12/12 | 137267.386 | 83634.395 | 38.025% | 12.114%..47.435% |
| 5 panels | 2 | 2 | 0 | 12/12 | 129381.687 | 79017.243 | 40.338% | 33.270%..46.609% |
| 5 panels | 2 | 2 | 1 | 12/12 | 138666.003 | 85840.843 | 37.700% | 30.613%..46.902% |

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
- retained #19-baseline source: `36e0128fa401fb2f093612f960fdd4433f30bb6db2902a4fce464a8df607b205`
- retained #19-baseline executable: `80e1a2104d31d915033cb403d67348702a52cb22eed26fa9e8786cd026721cd9`
- retained round 1 CPU0/1/2: `81122fa5db83526b0058224610cd7431c5505a83d4b298d56c0d2b2301a0f721`, `87d3888070086bb3cdd7090d774118c5a4bf429ca8276c1b7f54af56e8447c32`, `e5543f6776c00ef621b98bfdb09bec4cf6079cb22611e3ae834999bdb37a893b`
- retained round 2 CPU0/1/2: `9f11dd4b888b690f8d552c9528b9ef74e56937c6e322edd5beff7d062013b16d`, `b1b14ed140dd28fef20a6740af6c9d92210d57ae781882588561004adcf71096`, `f45bafa5d65f9fd0b2f056fcb687d689f93f974605ea0573e78d508f3bc655d8`
