# Bounded exact-cancellation passes, 15 December 2026

This is development evidence for [draft #16](https://github.com/oussama-lassiri/bismuth/pull/16), stacked directly on [draft #14](https://github.com/oussama-lassiri/bismuth/pull/14). It does not use the seven original Em1 matrix blocks and is not an Em1 result.

## Findings

`EM1-TABLE-021` **confirmed**. Draft #14 allocated the vector exact-product digits only when every active output component fit together below 32 MiB. Over-budget cases therefore fell back to the scalar verifier. Splitting active components into balanced passes removes that cliff while preserving the same digit representation, carry propagation, cancellation trigger, replacement rule and 32 MiB bound. Dense n=1216 and n=1300 development controls improved 4.91x and 4.29x against #14.

`EM1-TABLE-022` **confirmed**. Vectorizing only one or two active components can scan every operator bank for less work than one AVX2 register. The final dispatch keeps the scalar verifier below one component per four banks. It improved six of eight paired n=264 process medians, with a 3.8% median reduction, instead of regressing that sparse case.

`EM1-RIVAL-023` **confirmed**. Plain OpenBLAS is not a correct competitor on the cancellation controls. It failed 20 entries for each sparse table and 120 for the six-table control. OpenBLAS followed by the same Bismuth exact repair passed, but #16 was 1.48x faster at sparse n=800 and 1.73x faster on the repeated six-table control. Plain OpenBLAS passed the dense controls and remained about 29% faster at n=1216 and 22% faster at n=1300. The correct hybrid remained about 3.6% faster on both dense controls. The overall performance goal is still open.

`EM1-EVIDENCE-024` **open high risk**. The host exposes no usable package temperature or throttle counters. The original seven matrices, authenticated physical ensemble data, i9-14900KF acceptance host and oneMKL replay are absent. No result here closes the 4525 ms versus 95.6 ms report cell.

## Exact change and build

- Parent #14 commit `a56c9e7f6cc4b1f3ebb069223cd728d20fbb467a`
- Candidate #16 commit `536c76ab6ad5c47fbfc92e47e8a3ce841bb50205`
- Parent `src/complex.rs` SHA-256 `1e7d3534537b8c1b7511f9a70382acfa8120f7c98c12332357fc5cb88ea18855`
- Candidate `src/complex.rs` SHA-256 `e7f5f6b2ab06a8c55e5715e5a5c19bbf6aecb7c7938076535d1c2851c104570c`
- Candidate `bench_openblas` SHA-256 `2f332a5cdb2bc24fca3fe21450d0b9f80057b8e68ca66683a2516f79dd386a57`
- Rust 1.100.1, edition 2021, `-O -C codegen-units=1`
- Xeon Platinum 8573C VM, six pinned CPUs out of nine, fresh processes, alternating order and one warmup
- No system setting changed. Production remains independent of OpenBLAS.

The source diff is one file, 70 additions and 7 deletions. The new regression covers two active components, a ragged trace tile, both virtual quarter-turn directions and a subnormal term.

## Correctness

- 65/65 library tests passed
- 4/4 cancellation torture tests passed
- 7/7 Dirac tests passed
- 6/6 solver tests passed
- 82 checks in total
- Every timed output was checked against an independent NumPy split-product or bounded-integer reference at 1e-12 relative error
- Every #16 Bismuth capture was byte-identical to #14

The raw table stores each process order, median, timed samples, peak RSS, entry count, maximum absolute and relative error, strict failures, failing indices, output SHA-256 and exact result line. Its SHA-256 is `ca7fe9e15751713c619d0d68797ce300be4065d5c8d45f8d325bc7129f10ab15`.

## #14 versus #16

These fixed-seed controls exercise the verifier and do not stand in for scientific input.

| Control | #14 median | #16 median | Paired #16 wins | Reference |
|---|---:|---:|---:|---|
| sparse n=264, one exact zero | 16.989 ms | 16.364 ms | 6/8 | pass |
| sparse n=392, 20 exact zeros | 57.442 ms | 35.874 ms | 5/6 | pass |
| sparse n=800, 20 exact zeros | 305.082 ms | 222.632 ms | 6/6 | pass |
| dense n=1216 | 6242.155 ms | 1271.863 ms | 6/6 | pass |
| dense n=1300 | 6658.089 ms | 1551.003 ms | 6/6 | pass |
| repeated six-table n=800 | 1872.590 ms | 1271.857 ms | 4/4 | pass |

The batch control repeats one synthetic cancellation table six times. It measures repeated execution and 2646 checked outputs only. It does not model six independent Em1 blocks.

## Matched OpenBLAS controls

The competitor library is SciPy's LP64 OpenBLAS 0.3.30 SkylakeX build. The pure driver calls only OpenBLAS for projection and trace. The hybrid driver stages the same OpenBLAS work, then invokes the same Bismuth exact verifier. Both are benchmark-only.

Four fresh rounds, two timed calls per process:

| Control | #16 | Pure OpenBLAS | Pure status | Correct hybrid | Hybrid status |
|---|---:|---:|---|---:|---|
| sparse n=392 | 37.267 ms | 37.213 ms | fail 20 | 45.642 ms | pass |
| sparse n=800 | 213.485 ms | 326.736 ms | fail 20 | 316.493 ms | pass |
| dense n=1216 | 1311.767 ms | 1161.222 ms | pass | 1264.632 ms | pass |
| dense n=1300 | 1567.851 ms | 1363.156 ms | pass | 1511.511 ms | pass |

Sparse hybrid outputs differed bytewise from #16, but both independently passed 1e-12. Neither is described as exact. Dense hybrid outputs were byte-identical.

## Six-table execution and memory

Four Latin-order fresh-process rounds:

| Engine | Median | Peak RSS | Accuracy |
|---|---:|---:|---|
| #14 | 1872.590 ms | 706.0 MiB | pass |
| #16 | 1271.857 ms | 707.8 MiB | pass |
| pure OpenBLAS | 1707.814 ms | 990.5 MiB | fail 120 |
| OpenBLAS plus exact repair | 2203.091 ms | 990.6 MiB | pass |

#16 was 1.73x faster than the correct hybrid and used about 283 MiB less peak memory on this repeated synthetic control.

## Inputs and tools

- `sparsegen.py` SHA-256 `08e2389f7fdc6fd9607194c8663f3300b8d985324a388315afafe7a87468d2e2`
- `densegen.py` SHA-256 `2baaea09bef1624c205e31a11efd46b8eb9a738d805051e846872a85120ae616`
- `check_tables.py` SHA-256 `accd7d8e4e0eeb2b1fb328da17267d157e9cdcaf30f4cccab59d40d58636f439`
- raw summarizer SHA-256 `866c68869115c3047844aeaaf03b6020c87fa78edbf8715c5d5e40aeff3e3b9a`

## Decision and next work

Keep #16 as a stacked draft. Do not merge from this VM evidence. The bounded-pass change is general and preserves the accepted output bytes, but the original hardware gate remains mandatory.

The next CPU table target is the dense correct-hybrid loss. Work should reduce the verifier's per-pass bank rescans or share already computed projection data without changing rounding or relaxing the 32 MiB limit. In parallel, the CPU Dirac line still needs a reusable deflation setup measured separately from solves, a fixed-order convergence experiment and matched openQCD 2.4.3 replays. Native Hopper/QUDA, Arm, distributed, real ensemble, operator provenance, thermal and full-configuration evidence remain open.
