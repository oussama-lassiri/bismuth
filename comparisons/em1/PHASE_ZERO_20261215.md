# Exact common-phase zero proof, 15 December 2026

This is development evidence for [draft #18](https://github.com/oussama-lassiri/bismuth/pull/18), stacked directly on draft #17. It does not use the seven missing Em1 matrix blocks.

## Finding

`EM1-TABLE-026` **confirmed**. The dense controls spend about 0.25 seconds proving imaginary zeros that already follow term by term from exact operand phases. During the existing compact trace packing, retain a two-bit proof that a projected bank satisfies `im = re` or `im = -re` for every finite value. Two opposite proven phases make each imaginary product pair exact additive inverses. When the computed imaginary result is already zero, the exact repair must also be zero and the existing replacement condition preserves its signed zero.

The proof is data-dependent and has no dimension or benchmark-name exception. It stops checking a bank as soon as both phase possibilities fail. Real components, nonzero imaginary components and unproven banks keep the unchanged cancellation screen and exact repair.

## Exact build

- Parent #17 `431f2888619c6c3444a956b4c5e0f30fe3159c35`
- Candidate #18 `608d7138129393303432072ed56f1ec24562cd77`
- Candidate source SHA-256 `7cf8abd937b53deb7bd08b210c3bca85af9e7b0414e205eb9f0eeee1fba736c2`
- Candidate rlib SHA-256 `cc2e7c8ce09926896df940fec72f5121dadff002e9e19839620b7f535da90ef5`
- Candidate bench SHA-256 `e5b0fa3669112f24a43d6f6baea272e29cb62da1c35d3fe90e36a2489bd4bdf4`
- Rust 1.100.1, edition 2021, `-O -C codegen-units=1`
- Xeon Platinum 8573C VM, six pinned CPUs out of nine
- Fresh `bench_openblas` processes, alternating order and one warmup

The source diff is one file, 44 additions and 13 deletions.

## Correctness

- 66/66 library tests passed
- 4/4 cancellation torture tests passed
- 7/7 Dirac tests passed
- 6/6 solver tests passed
- 83 checks in total
- New test proves an opposite-phase signed zero is retained and rejects a false same-phase shortcut
- Every n=800, n=1216, n=1300 and 2646-entry batch capture was byte-identical to #17
- Every capture passed the independent strict 1e-12 extended reference

Stable output SHA-256 values were `acd048c1...de913f` for n=800, `e93ea2c1...60a6d` for n=1216, `c0ea6254...1b26` for n=1300 and `7bbc4756...9b38` for the six-table control.

## Parent comparison

| Control | #17 median | #18 median | Paired wins | Decision |
|---|---:|---:|---:|---|
| dense n=1216 | 1204.452 ms | 998.329 ms | 4/4 | 17.1% lower |
| dense n=1300 | 1462.199 ms | 1185.855 ms | 4/4 | 18.9% lower |
| sparse n=800 | 215.886 ms | 215.180 ms | 4/6 | unresolved |
| repeated six-table n=800 | 1291.934 ms | 1293.220 ms | 2/8 | unresolved, 0.1% median difference |

Dense process medians in execution order:

```text
n1216 #17: 1198.980, 1476.720, 1209.923, 1197.415
n1216 #18: 1007.907, 985.615, 988.750, 1140.503
n1300 #17: 1476.209, 1458.676, 1465.721, 1457.896
n1300 #18: 1186.420, 1252.157, 1185.290, 1170.898
```

The n=800 medians combine six alternating pairs. The batch medians combine two four-pair sets. Batch processes were noisy, with medians from 1.23 to 1.95 seconds. No batch speed conclusion is drawn.

## Plain OpenBLAS comparison

SciPy LP64 OpenBLAS 0.3.30 SkylakeX ran with one vendor thread inside six outer workers. Both engines used the same six-CPU budget and fresh process order. All dense outputs were byte-identical and independently correct.

| Control | #18 median | OpenBLAS median | Paired wins | Decision |
|---|---:|---:|---:|---|
| dense n=1300 | 1219.249 ms | 1224.304 ms | 2/4 | unresolved |
| dense n=1216 | 1028.347 ms | 991.294 ms | 0/4 | OpenBLAS 3.7% faster |

```text
n1300 #18: 1220.299 [1201.690,1227.819,1220.299]
n1300 OpenBLAS: 1482.030 [1831.965,1482.030,1180.687]
n1300 OpenBLAS: 1278.525 [1278.525,1377.742,1164.001]
n1300 #18: 1211.401 [1211.401,1246.088,1196.056]
n1300 #18: 1218.198 [1257.345,1218.198,1200.123]
n1300 OpenBLAS: 1156.545 [1159.948,1156.545,1153.523]
n1300 OpenBLAS: 1170.082 [1171.719,1170.082,1156.444]
n1300 #18: 1283.675 [1211.400,1310.356,1283.675]
n1216 #18: 1013.072 [1012.392,1013.072,1013.528]
n1216 OpenBLAS: 966.956 [966.956,905.184,1152.780]
n1216 OpenBLAS: 1012.408 [1012.408,1018.537,924.803]
n1216 #18: 1030.439 [1036.730,1030.439,1021.614]
n1216 #18: 1026.254 [1049.203,1026.254,1001.327]
n1216 OpenBLAS: 1003.632 [1324.281,1003.632,944.411]
n1216 OpenBLAS: 979.997 [965.009,979.997,1046.207]
n1216 #18: 1031.403 [1063.175,991.198,1031.403]
```

#18 used about 1052 MiB versus 1429 MiB for OpenBLAS at n=1300 and 921 MiB versus 1253 MiB at n=1216. The prior 22–29% dense OpenBLAS advantage is reduced to unresolved at n=1300 and 3.7% at n=1216. The overall goal remains open.

## Decision and next work

Keep #18 as a stacked draft. It clears the local 3% threshold on both intended dense cells and does not have a confirmed sparse or batch regression. Do not merge without the unchanged physical i9 gate.

The next table target is the remaining n=1216 OpenBLAS lead, then original n=800 and six-table inputs when recovered. Original seven matrices, oneMKL replay, genuine ensemble and operator provenance, thermal counters, deflated openQCD, QUDA, native Arm/Hopper, distributed and full-configuration evidence remain open.
