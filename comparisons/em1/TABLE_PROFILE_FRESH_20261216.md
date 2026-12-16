# Fresh n=800 cancellation-profile localization — 2026-12-16

Status: **generated diagnostic only; not Em1 evidence**.

The original seven scientific matrix blocks remain absent. This replay used
the archived deterministic `profile` generator at seed `346783`. It localizes
the cancellation-heavy CPU path and checks its output; it cannot reproduce or
resolve the report's genuine-input 4525 ms versus 95.6 ms oneMKL cell.

## Identities

- exact archived #19 `src/complex.rs` SHA-256:
  `0ce7c1a2f6b3058102c34aa3804db3aee97cbe7f343cb0f9baaaaa69d5a60bf0`
- retained executable SHA-256:
  `19208e811b8b041c9a72b5a4ab7b98a12bc70b957e8429a6ed0c6cfc601acca8`
- #19's originally reported executable SHA-256:
  `0641e293b77d411ec417b45680268a2e581802fb34d6633a81a11239f6db788a`
- generated flat source SHA-256:
  `891f5c1fdeef3f6b2cd9412222c403dedb1f94e7dec83127e7453892d4c4e9d5`
- all eight 441-entry output captures SHA-256:
  `20ca9e39198c2f4534e14d187e4196ca21b297070b617e92433b40e25d949395`
- host: Intel Xeon Platinum 8573C, Linux x86-64, nine available logical CPUs
- NumPy `2.3.5`; `longdouble` mantissa 63 bits

The executable identity mismatch means this is an unattested preserved
artifact even though the source directory is exact. Its times must not be used
as #19 acceptance evidence. Future exact builds must pass PR #28's source/build
attestation.

## Repacked input manifest

| File | Bytes | SHA-256 |
|---|---:|---|
| `F_single.bin` | 10,240,000 | `bd40ba188297da7a151ac85ef61479b64a49cd588f75272ca071e7d861121c72` |
| `R_single.bin` | 10,240,000 | `3671b9366bf962deae95ce1ee7ae7969ae976a1060f451ac2c98e1f52357ed6a` |
| `ops_t16_diag.bin` | 44,800 | `d9d2e1f41b85d201e680878599c2172b98e3ae759d2eb0873c4859070f0e5a72` |
| `ops_t16_h.bin` | 35,840,000 | `93deafe75a22ead30a22f1d004aca992f9dc8cf52c908e428f014ca54709d33f` |
| `ops_t24_diag.bin` | 44,800 | `d6ebf299c4b7b934cc6a7a159c04dab77023cbbb9fa3bb011a938967b0dd1123` |
| `ops_t24_h.bin` | 35,840,000 | `3db4df2394e5e3e0f034db24cfcfa88b277b9e0f67ba92ba2f09312eeb7b7dc2` |

## Raw process results

Each row is a fresh `bench_openblas tables --engine bismuth --kind single`
process pinned with `taskset`. The harness performs an untimed warm call. Round
0 was collected as 6, 1, 2, 4 logical CPUs; round 1 reversed the tested sweep
as 6, 4, 2, 1. Physical-core topology, thermal counters and throttle counters
were unavailable, so all timings are rejected for hardware acceptance.

| Round | Logical CPUs | Reps | Samples (ms) | Median (ms) | VmHWM (MiB) |
|---:|---:|---:|---|---:|---:|
| 0 | 6 | 2 | 4052.437, 4289.090 | 4170.764 | 401.6 |
| 0 | 1 | 1 | 4891.550 | 4891.550 | 535.4 |
| 0 | 2 | 1 | 5731.647 | 5731.647 | 554.9 |
| 0 | 4 | 1 | 3707.516 | 3707.516 | 400.6 |
| 1 | 6 | 1 | 2853.010 | 2853.010 | 401.7 |
| 1 | 4 | 1 | 2931.163 | 2931.163 | 400.4 |
| 1 | 2 | 1 | 5310.052 | 5310.052 | 554.8 |
| 1 | 1 | 1 | 4610.156 | 4610.156 | 535.5 |

The output is stable but scaling is not: two CPUs lost to one in both sweeps,
four and six varied substantially, and the fastest budget changed. That is a
parallel-efficiency/shared-host signal, not a basis for a speed claim.

## Rejected compensated control

The harness's archived compensated algorithm was also run in a fresh six-CPU
process on the same generated input. It took `27780.216 ms`, used `165.8 MiB`
VmHWM, and produced capture SHA-256
`c9da2cb645978688868961c1ddc01259c33ea8b6cfe3bbfe2fbfc713d4e55c4a`.
Against Bismuth's exact-cancellation capture its maximum relative difference
was `2.5234619443316506e-13`, with zero entries above `1e-12`.

This avenue is rejected: it was roughly an order of magnitude slower on this
host and did not preserve Bismuth's exact rounded-projection accumulation
bytes. Its small tolerance error is not permission to weaken the required
cancellation behavior.

## Independent accuracy replay

The archived dense reference was evaluated in 63-bit extended precision and
then permuted from its `(Diagonal, Paired, Cross)` order to the native
`(Diagonal, Cross, Paired)` order, exactly as the BUW audit does.

- entries: 441, all finite
- maximum absolute error: `2.1202595836779104e-11`
- maximum relative error: `2.523953059949317e-13`
- worst native index: 179
- count above `1e-12` relative error: 0

A first direct comparison without the required bank permutation produced large
false errors and was rejected. Do not repeat that invalid ordering.

## Follow-up implementation

Draft PR #29, exact head
`8381c412e1b1447ac1219da1b59039451a71fe85`, reuses the established AVX-512
16x6 kernel in the trace contraction so adjacent 8-row panels share each
packed six-column right panel. Its pushed source blob is
`1997539a654fc1b14383202513e5a00d8da8bc16`, SHA-256
`267f2c3a9e2e99058b39c312e4d281f44609a6ad05bbb39d0d1c18b03c59c4ba`.
An independent index mirror passed 1,875 exact-coverage checks over bank widths
8 through 32 and all three real planes.

PR #29 is source-only here. Rust 1.100.1 is unavailable, so there is no
candidate binary, Rust-test result, bitwise candidate capture or timing claim.
Build exact head, run all #19 tests and output replays, then alternate against
an exact source-attested #19 build. Reject any byte change or accepted-cell
regression.

## Open evidence

- original seven scientific matrix blocks and authenticated provenance
- matched oneMKL replay of the reported n=800 cell and all 441 entries
- genuine six-table batch and n=1300 control with thermal evidence
- full CPU topology and physical-core controls
- openQCD 2.4.3 including deflation, QUDA, native Arm/Hopper, distributed and
  full-configuration comparisons

