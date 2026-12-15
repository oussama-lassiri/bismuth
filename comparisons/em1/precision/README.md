# Residual-carrying table control, 15 December 2026

**Decision.** Keep this as an independent accuracy diagnostic. Do not select
it in production. It addresses all three observed strict misses on the
substitute table but costs 4.9× the draft time for a single and 5.4× for six
in this replay. The default exact cancellation behavior remains unchanged.
No original Em1 result, vendor win or hardware acceptance follows.

## What this checks

The [earlier isolation](../TABLE_STREAM_20261215.md) found that even an
exact dot over rounded intermediate matrices missed three entries. This
control retains the residuals of the operator products, both parts of each
sum and the low-order cross terms of the final trace. It always computes
every entry. It never uses the identity of a missed entry, a threshold
fitted to a table, an assumed relation or a reference answer as input.

The transformation of each product and addition is based on TwoProductFMA
and TwoSum in [Ogita, Rump and Oishi, 2005](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf).
The low accumulators and products involving them still round. This is
compensation on finite normal-scale data with round-to-nearest, not a proof
of correct rounding. Avoid overflow, underflow, fast math and flush-to-zero.
When a component cancels exactly, the standard path's precise answer for
the rounded operator outputs and this estimate of the full contraction
are different contracts. Do not swap them silently.

[Packed projections](strips.rs) keep eight real and imaginary rows contiguous
across the inner dimension. [Quadrants](quarters.rs) check each Cross block
against the actual Paired blocks, sharing a projection only on an exact
quarter turn. Both significand parts are rotated. [The contraction](compensated.rs)
assigns 16 × 16 tiles to workers and combines partial sums in worker order.
Storage includes packed operator rows, per-thread tiles, partial tables and
thread startup in each call. There is no dependency on a vendor library.

## Fresh-process results

One warmup and one timed operation per fresh process in AB/BA order, pinned
to CPUs 1–6 on the Xeon Platinum 8573C allocation. Each operation includes
the whole job, including six tables where indicated. This short reversed
screen is for cost and accuracy, not performance acceptance. Peak is the
maximum full process VmHWM in MiB. File input and the first call are covered
in process wall time. The draft reuses its work vector after warmup. The
new reference pays for packing and allocating on every call.

| Input | #14 ms | Compensated ms | #14 / compensated peak MiB | #14 worst relative | Compensated worst relative | Strict failures per call |
|---|---:|---:|---:|---:|---:|---|
| 800 single | 302.865 | 1478.505 | 266.2 / 132.1 | 1.331e-10 | 1.093e-13 | 3 / 0 of 441 |
| 800 batch of six | 2056.624 | 11093.306 | 707.8 / 574.0 | 3.762e-13 | 1.553e-16 | 0 / 0 of 2646 |
| 1300 generated | 1032.237 | 11806.800 | 1051.5 / 429.6 | 2.799e-14 | 9.951e-17 | 0 / 0 of 441 |

Strict means complex magnitude of the error at most 1e-12 times the magnitude
of the independent reference, with zero absolute tolerance when the reference
is zero. [The checker](../check_tables.py) combines exact split real products
in extended precision and reduces 512-element blocks. It also rounds, so the
reported errors are disagreements with that reference. The same three misses
on #14 (139, 427 and 428) appeared in both orders. All #14 captures exactly
match the previously measured binary. [Independent tests](exact_tests.rs)
also compare 140 full-complex results against dense signed 128-bit integer
products at seven matrix sizes from 2 through 38 and recover
a lost unit through cancellation at 2^54. Both passed in generic x86-64
and AVX-512-enabled builds with Rust overflow checks on.

Three newly generated holdouts at 68, 284 and 632 passed every entry on
both packed variants in both process orders. The 68 and 284 timings split
by order. Sharing quadrants won both 632 and both 800 pairs against the
packed compensated baseline. The 800 quadrant medians differed between
series (2253 and 1479 ms). Load varied, no clocks or thermal counters
were available. Keep all samples. The scalar, row-grouped and strip-packed
screens are separate from matched pairs. Only the scalar screen used AVX2
without AVX-512 enabled on the driver.

## Reproduce

Use the [#14](https://github.com/oussama-lassiri/bismuth/pull/14)
source at `a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a` with Rust 1.100.1
and the BUW CPU v3/v3.1 runner at SHA-256
`fab17b3cd381b59d14b902d550ea657430e39a7d81c87552ea278c269fa58488`.
Stage the additional engine in a fresh directory. It does not alter the
input driver, original engines or gate. Set COMP to this directory,
SOURCE to the #14 tree and BUW to the unmodified BUW CPU bundle.
Use only an allocated CPU subset and target features supported there.

```sh
python3 "$COMP/stage.py" "$BUW/bench_openblas.rs" staged
rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 --crate-name bismuth --crate-type rlib "$SOURCE/src/lib.rs" -o libbismuth.rlib
rustc --edition 2021 -O -C overflow-checks=yes --test --extern bismuth=libbismuth.rlib "$COMP/exact_tests.rs" -o exact_tests
taskset -c "$CPUS" ./exact_tests --test-threads=1
rustc --edition 2021 -O -C codegen-units=1 -C llvm-args=-align-all-functions=6 -C target-feature=+avx2,+fma,+avx512f --extern bismuth=libbismuth.rlib staged/bench_openblas.rs -o bench_openblas
taskset -c "$CPUS" ./bench_openblas tables --engine compensated --kind single --data "$ROOT" --nev 200 --n 800 --round 0 --reps 1 --capture single.bin
OPENBLAS_NUM_THREADS=1 python3 "$COMP/../check_tables.py" "$ROOT/s3_nev200" 800 single fresh_errors single.bin
```

For six use batch6 twice in place of single as the kind. For 1300 keep
nev 200, use single for the runner and control for the checker. Always use
fresh output paths. Repeat with engine bismuth, then reverse the order. The
staging tool deliberately rejects other runner hashes. In the actual timing
screen each experimental driver substituted the one table call in its
own process and printed variant=compensated. See the [earlier driver details](../TABLE_STREAM_20261215.md)
for the four unused SciPy symbol strings. The separate staged dual-engine
smoke used stock BUW symbols and reproduced the single-table bytes of both
timed versions. Its timings are excluded from the screen.

All inputs remain substitutes. See the [earlier manifest](../TABLE_STREAM_20261215.md).
The private evidence bundle includes all 36 process records with command
arguments, captures and errors, the three early alternatives, holdout
generator, reference arrays and raw solver records. SHA-256
`723e09ee5a5d21e413f4d30e55d7233e11f314b23e24dc0400d4c5fdc028644b`.
No input matrices or gauge fields are included. The seven original blocks
and authentic ensemble provenance are still missing.

Next test an a priori projection error bound and measure how many complete
rows and columns need extra precision. Use independent cancellation-heavy
holdouts before any selective refinement. Keep the existing verifier.
Rerun the whole application with oneMKL and other matching controls on the
original hardware.

## Build and new input SHA-256

```text
7c05b04b374305f5e5a6f8ef0f390d4a4092c239cb0e7d2644ab92b06f97b882  stream/libbismuth.rlib
e90f968d91c5d15a4993f6068cd0545ee14cd137df7e4059c1a3520bcb33d374  bench_openblas.rs
420a8da9f46fb0daa04e79a43e54765b2d18ee6ea9353916b5cff347e5d03314  quarters/bench_openblas.rs
71dedfdb6cbc337d9bf398a5c8a6d4749109036a35e0b4a55e8de06c2ab19aa3  quarters/compensated.rs
bc83c5707f772c9eddf46cebb69d765409b989a23c1f95a404b94169d4fbccd8  quarters/strips.rs
703e899116c689103ecf7bc52b79b2385c0d50cdc97bddcbb3fcbb47fdd81c98  quarters/quarters.rs
b8917fef984ed95c2473043f38c3160234ab56f44082818590741966b2b5ddd9  quarters/exact_tests.rs
bdc4beba75e933518e4ce58cb573fdb5dad5988a623d894a131ad95afcfeeffd  strips/compensated.rs
90e2752f1a772905a164f355b691a9b9b25840cb596dd4e0c0a7a2e36dd835b7  more_holdout.py
5b6c4e8b59c4e9844ba83079def5d21e3dd610166991c128c0f5c9f0a25a34f7  matched/bench_openblas
5019732ed33c2826b3170a4e360706c71eebf10dec8c4bf882457255e5f5f9ce  accurate/bench_openblas
1d6f5e210e4e1ffcc6051cf16a65a8eb6e07db9e39723885b41a55faa90e9c70  lanes/bench_openblas
a5cf28f28d7fbfb0ad0850575ab350b639b499d9b88294aff755ba4989b638e8  strips/bench_openblas
3a299c0e47651cbfae69eabcbece27df1843985cb4068a500d0909a5ff9b455f  quarters/bench_openblas
d563d080fedf91694c2f3fd7782c65d734591c04aa59dcb74710bc089e12ac52  hold68/s3_nev17/F_single.bin
10213d82645284c75728f213ce1ad7b96837fb23340eb4b7c62a0d878469aed4  hold68/s3_nev17/R_single.bin
1c263b47bcf1cf4113c5762aed73427847df1fb1e8f1e93e3bf74bb873a5219b  hold68/s3_nev17/ops_t16_diag.bin
511f9bc877425eab487dea7fa66378073f1ee6b2379257e8fb99b7f580c44bfe  hold68/s3_nev17/ops_t16_h.bin
c54007a995a88b9c998678da4d6d57b4b794172805bac02a51d5b105b8187607  hold68/s3_nev17/ops_t24_diag.bin
a86b5cb29d37049c1347c4dcbe9cede4c67f828b1165583e4a1f6a27a62d0946  hold68/s3_nev17/ops_t24_h.bin
431f45b85153e546fce20604e464be77642dfdd3aa70b49f6a5de71587819fa6  hold284/s3_nev71/F_single.bin
8d9e2143470e8b6a7f135910fb85f1d420855c35df53ca3b22444f82259dacb4  hold284/s3_nev71/R_single.bin
a2b7fbe12b4733bc236f266ba116742dfc014a93c62b72d7310d8bd124a0e253  hold284/s3_nev71/ops_t16_diag.bin
d4751c4274b56e7d66644273601a0a1bbdd4291a92bdcf7b8f6d4a1ff5db7962  hold284/s3_nev71/ops_t16_h.bin
6ac5487cc24a80fd60fb1434d6f8117b17456894a5c096d4360438121f9d9ca4  hold284/s3_nev71/ops_t24_diag.bin
9620fbb6293981f558a5ad413d353c8c87bf4270d28a6402d2df89ec60a1a810  hold284/s3_nev71/ops_t24_h.bin
b32e4e28eb5107237b0817fc4a6c093c3692b912c7205329f50ff585306d9e1e  hold632/s3_nev158/F_single.bin
d97f1f409c1cdf7968d10804f6ea46f6a38d4266d839301cdb5df810fec6e4f2  hold632/s3_nev158/R_single.bin
c088560baad48492cb06d7e9e24322ae3ee24e8e104ff1f78850886d7eddfe62  hold632/s3_nev158/ops_t16_diag.bin
12a10f51cc4ba580db42b18badf7f875e754a28e30d87b0e1efeb87b5867dc02  hold632/s3_nev158/ops_t16_h.bin
a49d445ef0678ba64f9ed50a7a0091a89438d8772289ba9a5b3957d966e8eda4  hold632/s3_nev158/ops_t24_diag.bin
61b5d2014a81d0507ba5d1dd2d3f58e1779bf77a7e10d0e7dcbcaba54460612c  hold632/s3_nev158/ops_t24_h.bin
```

## Raw timings and errors

```csv
series,cell,round,build,ms,peak_MiB,pre_MiB,process_seconds,entries,max_abs,max_rel,failed,sha256
accuracy_smoke,hold260,0,accurate,297.663,19.5,18.1,0.70353,441,3.2916022625e-16,9.9766121580e-17,0,e88169ec769cbc84323d96077dd03c086ae7708775df362c125d4ba0f433a75f
accuracy_smoke,single,0,accurate,7102.272,125.2,123.8,15.08105,441,2.5210056265e-11,1.0924587073e-13,0,78904ccdc1826279123976087688859a5cbfa1dc3b4ae22a2df934db8d208e14
lanes_smoke,hold68,0,lanes,6.582,4.2,2.8,0.02006,441,2.5303543644e-16,1.0683846973e-16,0,70d8b881f6ecdf9ebca8a144bbea4ca157842254bf49b43be8e5d89bcae30a03
lanes_smoke,hold284,0,lanes,222.768,22.7,21.3,0.4828,441,4.4593803417e-16,1.0371760002e-16,0,ff5012e472b50c8f82ba00dca38e26030c9a8dcf67bcb2328ca55c888ff3270d
lanes_smoke,single,0,lanes,4504.303,125.2,123.8,9.82561,441,2.5210056265e-11,1.0924587071e-13,0,c456be310347b79e048c8f951363d278ba61b70c677af8d333e6494f3e71f1fa
strips_smoke,hold68,0,strips,5.982,4.2,2.7,0.01617,441,2.5303543644e-16,1.0683846973e-16,0,70d8b881f6ecdf9ebca8a144bbea4ca157842254bf49b43be8e5d89bcae30a03
strips_smoke,hold284,0,strips,135.071,23.4,21.3,0.31976,441,4.4593803417e-16,1.0371760002e-16,0,ff5012e472b50c8f82ba00dca38e26030c9a8dcf67bcb2328ca55c888ff3270d
strips_smoke,single,0,strips,2670.652,158.9,123.7,5.94088,441,2.5210056265e-11,1.0924587071e-13,0,c50b08af8256af4c1d9e7d2d98146030dff2fe2b55ceee56c53d85b79c5478f4
accuracy_ab,hold68,0,strips,6.232,4.2,2.7,0.03596,441,2.5303543644e-16,1.0683846973e-16,0,70d8b881f6ecdf9ebca8a144bbea4ca157842254bf49b43be8e5d89bcae30a03
accuracy_ab,hold68,0,quarters,5.993,10.5,2.7,0.02476,441,2.5303543644e-16,1.0683846973e-16,0,70d8b881f6ecdf9ebca8a144bbea4ca157842254bf49b43be8e5d89bcae30a03
accuracy_ab,hold68,1,quarters,8.661,10.6,2.8,0.02064,441,2.5303543644e-16,1.0683846973e-16,0,70d8b881f6ecdf9ebca8a144bbea4ca157842254bf49b43be8e5d89bcae30a03
accuracy_ab,hold68,1,strips,6.408,4.3,2.8,0.02428,441,2.5303543644e-16,1.0683846973e-16,0,70d8b881f6ecdf9ebca8a144bbea4ca157842254bf49b43be8e5d89bcae30a03
accuracy_ab,hold284,0,strips,237.394,23.4,21.2,0.41837,441,4.4593803417e-16,1.0371760002e-16,0,ff5012e472b50c8f82ba00dca38e26030c9a8dcf67bcb2328ca55c888ff3270d
accuracy_ab,hold284,0,quarters,320.071,29.6,21.4,0.51657,441,4.4593803417e-16,1.0371760002e-16,0,ff5012e472b50c8f82ba00dca38e26030c9a8dcf67bcb2328ca55c888ff3270d
accuracy_ab,hold284,1,quarters,182.079,29.5,21.3,0.48624,441,4.4593803417e-16,1.0371760002e-16,0,ff5012e472b50c8f82ba00dca38e26030c9a8dcf67bcb2328ca55c888ff3270d
accuracy_ab,hold284,1,strips,616.713,23.3,21.3,0.94212,441,4.4593803417e-16,1.0371760002e-16,0,ff5012e472b50c8f82ba00dca38e26030c9a8dcf67bcb2328ca55c888ff3270d
accuracy_ab,hold632,0,strips,3099.778,103.9,99.2,7.67727,441,3.3901157318e-16,1.0313530559e-16,0,0025d7a7c2739578dd20dba89ec5bf8657d0895595e7c3b33ad4d2ac26cc44a2
accuracy_ab,hold632,0,quarters,1187.342,107.4,99.2,2.54303,441,3.3901157318e-16,1.0313530559e-16,0,0025d7a7c2739578dd20dba89ec5bf8657d0895595e7c3b33ad4d2ac26cc44a2
accuracy_ab,hold632,1,quarters,1027.462,107.5,99.2,2.05813,441,3.3901157318e-16,1.0313530559e-16,0,0025d7a7c2739578dd20dba89ec5bf8657d0895595e7c3b33ad4d2ac26cc44a2
accuracy_ab,hold632,1,strips,1581.471,103.9,99.2,3.2785,441,3.3901157318e-16,1.0313530559e-16,0,0025d7a7c2739578dd20dba89ec5bf8657d0895595e7c3b33ad4d2ac26cc44a2
accuracy_ab,single,0,strips,2835.382,158.8,123.7,6.22235,441,2.5210056265e-11,1.0924587071e-13,0,c50b08af8256af4c1d9e7d2d98146030dff2fe2b55ceee56c53d85b79c5478f4
accuracy_ab,single,0,quarters,2226.041,132.1,123.9,4.6388,441,2.5210056265e-11,1.0924587071e-13,0,c956aba5ea1e3e4b5c2de94caa6ff8364f50ba29c73cf84acecf10c335eee2da
accuracy_ab,single,1,quarters,2280.315,132.1,123.8,5.20795,441,2.5210056265e-11,1.0924587071e-13,0,c956aba5ea1e3e4b5c2de94caa6ff8364f50ba29c73cf84acecf10c335eee2da
accuracy_ab,single,1,strips,3074.77,158.9,123.8,6.56794,441,2.5210056265e-11,1.0924587071e-13,0,c50b08af8256af4c1d9e7d2d98146030dff2fe2b55ceee56c53d85b79c5478f4
precision_pair,single,0,matched,289.98,266.2,123.8,1.10197,441,2.5210056542e-11,1.3307747215e-10,3,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
precision_pair,single,0,quarters,1483.871,132.1,123.9,3.30699,441,2.5210056265e-11,1.0924587071e-13,0,c956aba5ea1e3e4b5c2de94caa6ff8364f50ba29c73cf84acecf10c335eee2da
precision_pair,single,1,quarters,1473.139,132.1,123.9,3.19685,441,2.5210056265e-11,1.0924587071e-13,0,c956aba5ea1e3e4b5c2de94caa6ff8364f50ba29c73cf84acecf10c335eee2da
precision_pair,single,1,matched,315.75,265.8,123.8,0.87391,441,2.5210056542e-11,1.3307747215e-10,3,5d0b883d6d9243027be0d222e08f7085997e58a3d81b783fa8f506bf47aa564f
precision_pair,batch,0,matched,1750.169,707.8,565.7,6.7849,2646,3.1377580201e-11,3.7612932652e-13,0,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
precision_pair,batch,0,quarters,11400.651,574.0,565.7,22.47285,2646,2.8563817978e-11,1.5527327395e-16,0,156074b6fb6133811576940a9b8a9a1f71fce027cc3f6f5939573123fc58025b
precision_pair,batch,1,quarters,10785.96,574.0,565.8,22.01789,2646,2.8563817978e-11,1.5527327395e-16,0,156074b6fb6133811576940a9b8a9a1f71fce027cc3f6f5939573123fc58025b
precision_pair,batch,1,matched,2363.078,707.7,565.7,5.37628,2646,3.1377580201e-11,3.7612932652e-13,0,fc2188494cfd21de5de7df3a2a6da24233e29948ea6ce8b5fb835cfe4d866898
precision_pair,control,0,matched,1018.668,1051.5,324.2,3.46906,441,2.9311437587e-18,2.7987675876e-14,0,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
precision_pair,control,0,quarters,11938.572,429.6,324.2,24.58391,441,1.1485133356e-19,9.9504893024e-17,0,2c7926fe387bb9609813d7a125bb677b1a67c05d5a08f8254b45c09453973a59
precision_pair,control,1,quarters,11675.027,429.4,324.2,25.56823,441,1.1485133356e-19,9.9504893024e-17,0,2c7926fe387bb9609813d7a125bb677b1a67c05d5a08f8254b45c09453973a59
precision_pair,control,1,matched,1045.806,1051.5,324.2,3.23436,441,2.9311437587e-18,2.7987675876e-14,0,f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37
```
