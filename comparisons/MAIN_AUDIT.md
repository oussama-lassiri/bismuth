# Main integration audit

14 December 2026. Audited `main` at `e7d156fb1db2216328df3bae1c398fda2a09baa4`.
The 14 December Knechtli report used `4c86b70c92ce08159545c24aeec1f1d946e952dd`.
The numerical sources match that report on `main` and `astra-interim`
(`ffa60e196a9d2efe38c03b2bb4c71bb7b79269dd`), which adds the report.
The cancellation verifier was introduced at `2934ee75e57a826ca81c13738778ff6cd2f94c19`.
[Report and original harness](https://github.com/oussama-lassiri/bismuth/tree/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1).

## What goes into main

| Finding | Evidence | Integration |
|---|---|---|
| B01. Building a Rust dependency required a vendor installation. | Root Cargo invoked `build.rs` with `--no-default-features --lib` and failed when `OPENBLAS_LIB_DIR` pointed at an empty location. | Adapt PR #1’s standalone core manifest to the current source, including the C ABI feature and the existing independent tests. Use `bismuth-core` for offline Cargo consumption. |
| B02. A complete benchmark run could be mistaken for hitting the performance targets. | The original wrapper checks complete measurements. Replaying a historical set yields T1 3/6, T2 0/12 and T3 4/4. | Add PR #1’s separate target scorer with strict input completeness and optional failing exit status. |

This integration uses the same production sources, ABI header, frozen correctness
files and gate as the audited `main` snapshot. The root Cargo manifest continues
to run vendor validation. The separate core manifest targets the existing Linux
x86-64 implementation.

## Draft decisions and reproducible failures

| Work | Evidence and evaluation | Remaining before integration |
|---|---|---|
| B03. The f32 C ABI regression test could accept an undersized workspace. | The literal `16777217.0f` rounds to 16,777,216. A temporary strengthened assertion compared the query result with the exact requested integer in double precision. The existing ceiling calculation passed it. | Keep the current test file. The proposed assertion is recorded for the owner. |
| PR #1 at `5d5bbd9` | Its common base is `0267ec7`. Nine files changed on both lines, including `complex.rs`, `cholesky.rs`, `pool.rs` and the manifests and benchmark driver. It contains useful numerical and comparison work on the older line. | Port numerical changes as focused tickets. Preserve the more recent C ABI, GPU, Dirac, Cholesky and worker changes from main. [Progress and raw evidence](https://github.com/oussama-lassiri/bismuth/blob/5d5bbd913ae14337734f146ea2cab8bbfa793d96/comparisons/PROGRESS.md). |
| N01. Refined dense solve can silently lose a small source. | For A = [1] and B = [1, 1e-50, 0], current main returns [1, 0, 0] with global backward error 5e-51. The small column has 100% relative error. PR #1 contains per-source scaling and verification. | Check the focused refinement patch on the current line, including inverse fallback and accepted-output selection for unequal right-hand sides. |
| N02. Exact trace on rounded operands leaves projection error. PR #2 at `d95e006`. | On an earlier four-core experiment the new verifier reduced time on a passing synthetic 800 table from 2.04–2.21 s to 0.66–0.86 s. The fastest correct rival still led by 1.30–1.56×. Two strict errors remained across six tables. Independent dyadic cases locate loss inside the operator product. | Split the ticket to the project’s size cap, keep exact correction semantics, recover the original forward and independent reverse matrices, and compare all projections and entries. [Proof and raw runs](https://github.com/oussama-lassiri/bismuth/blob/5d5bbd913ae14337734f146ea2cab8bbfa793d96/comparisons/em1/DIGITS.md). |
| N03. Narrow conjugate projections. PR #3 at `54fbd45`. | Streaming the tall operand moved two local four-spin projections from 48.45 and 41.80 ms to 14.32 and 8.64 ms with matching output bytes. OpenBLAS won one of the two, and width five is still a loss in separate tests. | Repeat neighboring widths, clear the original host and spill checks, and measure GPU projection separately. [Projection measurements](https://github.com/oussama-lassiri/bismuth/blob/5d5bbd913ae14337734f146ea2cab8bbfa793d96/comparisons/em1/PROJECTION.md). |
| N04. Dirac workspace and subnormal residual. PR #4 at `8306d74`. | The draft reuses scaled input storage during reconstruction. Its earlier four-source control saved about 486 MiB. This audit independently supplied six finite subnormal sources with a zero solution. Main gave NaN in every case. The combined draft returned exactly one in every case. | Run the hardware gate and match more sources and full solve costs, including openQCD deflation setup and reuse. [Solver measurements](https://github.com/oussama-lassiri/bismuth/blob/5d5bbd913ae14337734f146ea2cab8bbfa793d96/comparisons/em1/SOLVERS.md). |

The rejected operator regrouping left all 20 captured outputs identical, but
four panels lost three of four unseen 800 orders. Retain the original grouping.
[Raw samples](https://github.com/oussama-lassiri/bismuth/blob/5d5bbd913ae14337734f146ea2cab8bbfa793d96/comparisons/em1/panel.csv).

The original `bench_openblas` rejected the Xeon Platinum 8573C VM before timing
because it lacks the hybrid i9 topology. The complete i9 suite, exact compiler
builds, placement and thermal records remain required for the kernel drafts.

## Checks for this integration

Rust 1.100.1, commit `20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, Linux x86-64.
With vendor paths set to intentionally absent directories, the core manifest
passed 80 release tests. The checks cover exact cancellation, concurrent calls,
the independent dense Wilson-clover operator, pivoting, Cholesky and the
verified solver. An external Cargo project computed real and complex products
and verified a solve. The C program at `tests/capi_test.c` passed against the
core shared library with `capi` enabled. The linked consumer and shared library
require no BLAS or LAPACK library. The target scorer passed tests with historical,
duplicate, incomplete, unparseable, nonfinite and nonpositive samples.

```sh
cargo test --release --locked --offline --manifest-path core/Cargo.toml
cargo build --release --locked --offline --manifest-path core/Cargo.toml --features capi
cc -O2 -Wall -Wextra -Iinclude tests/capi_test.c -Lcore/target/release \
  -Wl,-rpath,"$PWD/core/target/release" -lbismuth -lm -pthread -o /tmp/bismuth-capi-test
/tmp/bismuth-capi-test
readelf -d core/target/release/libbismuth.so
python3 -I scripts/targets.py --require-targets /path/to/three-original-i9-logs
```

## Next acceptance runs

1. Retain the seven independent GPU matrix blocks and corresponding operator
   hashes from the original machine. Both regenerated gauge files match their
   historical hashes. The 1300 control generator is reproducible. The original
   441-entry and six-table comparisons still require the GPU bytes and original
   CPU timing and thermal controls.
   [Input provenance and recovery](https://github.com/oussama-lassiri/bismuth/blob/5d5bbd913ae14337734f146ea2cab8bbfa793d96/comparisons/em1/RECOVERY.md).
2. Obtain authorized ensemble data, matching distillation vectors and
   elementals, full reference observables and independent native QUDA and
   openQCD runs. Account for operator setup, deflation, projection, memory and
   convergence. Native Arm, Hopper and multi-node comparisons are open.
3. Use the per-cell inventory to repeat broader products, solves and applications
   on independent hardware. Keep x86-64 observations, Arm emulation and genuine
   native runs separate.
   [Measured rivals and gaps](https://github.com/oussama-lassiri/bismuth/blob/5d5bbd913ae14337734f146ea2cab8bbfa793d96/comparisons/em1/RIVALS.md).
