# Compact exact trace digits, 15 December 2026

This is development evidence for [draft #17](https://github.com/oussama-lassiri/bismuth/pull/17), stacked directly on draft #16. It uses fixed-seed synthetic controls, not the seven missing Em1 matrix blocks.

## Finding

`EM1-TABLE-025` **confirmed**. `TraceDigits` occupies 40 bytes because its 32-bit exponent is followed by four aligned 64-bit digits. The exponent is guaranteed to be between -800 and 900 on the vector route, with a separate fallback sentinel. Storing unchanged digits in one allocation and signed 16-bit exponents in another uses 34 bytes per active tile. More components fit under the same 32 MiB digit budget, reducing the dense n=1216 and n=1300 controls from three full-bank passes to two.

The change does not alter the exact-product kernels, digits, exponent, carry propagation, cancellation test, replacement test or final rounding. It changes no API, dependency, frozen file or vendor-production path.

## Exact build

- Parent #16 `536c76ab6ad5c47fbfc92e47e8a3ce841bb50205`
- Candidate #17 `431f2888619c6c3444a956b4c5e0f30fe3159c35`
- Parent source SHA-256 `e7f5f6b2ab06a8c55e5715e5a5c19bbf6aecb7c7938076535d1c2851c104570c`
- Candidate source SHA-256 `f90a6cca5285036705d066a12b3665eb59670a64ca0fba95fac6eabc9f9ddde7`
- Candidate rlib SHA-256 `95a4fb3b1cb25e801ce28c1ec66e129da2a31b7428e68d4c3a33a02af26f2d69`
- Candidate bench SHA-256 `deb0ac4a8cdd203c8f9bf1a1ac17340ce39b8e69ea23aa552f400af13f69eba5`
- Rust 1.100.1, edition 2021, `-O -C codegen-units=1`
- Xeon Platinum 8573C VM, six pinned CPUs out of nine
- Fresh `bench_openblas` processes, alternating order and one warmup

## Correctness

- 65/65 library tests passed
- 4/4 cancellation torture tests passed
- 7/7 Dirac tests passed
- 6/6 solver tests passed
- All n=800, n=1216, n=1300 and 2646-entry batch captures were byte-identical to #16
- Independent extended split-product checks passed every captured entry at strict 1e-12 relative error
- n=1300 candidate, parent and hybrid captures exactly matched the independent reference in all 441 entries

Stable output SHA-256 values were `acd048c1...de913f` for n=800, `e93ea2c1...60a6d` for n=1216, `c0ea6254...1b26` for n=1300 and `7bbc4756...9b38` for the six-table control.

## Parent comparison

| Control | #16 median | #17 median | Paired wins | Decision |
|---|---:|---:|---:|---|
| dense n=1216 | 1411.647 ms | 1296.802 ms | 4/4 | 8.1% lower |
| dense n=1300 | 1661.237 ms | 1573.539 ms | 3/4 | 5.3% lower |
| sparse n=800 | 220.025 ms | 217.127 ms | 4/6 | unresolved |
| repeated six-table n=800 | 1405.034 ms | 1311.796 ms | 2/4 | unresolved |

Peak RSS stayed within about 0.3 MiB in each parent comparison. The repeated batch duplicates one synthetic table and is not an Em1 substitute.

## Correct OpenBLAS hybrid

Eight alternating pairs compared #17 with OpenBLAS 0.3.30 projection and trace followed by the same Bismuth exact repair at n=1300. Orders split 4–4. Median process times were 1498.621 ms for #17 and 1516.697 ms for the hybrid. This replay removes the previously confirmed 3.6% hybrid advantage, but does not establish a Bismuth advantage.

The hybrid used about 1429.7 MiB peak versus 1052.4 MiB for #17, around 377 MiB more. Plain OpenBLAS remains a correct and faster competitor on these dense synthetic controls. Its previously measured 22–29% advantage is still open.

## Decision

Keep #17 as a stacked draft. The implementation meets the one-file and line limits and clears the local 3% evidence threshold on both intended dense cells. Do not merge without the unchanged physical i9 gate.

Next table work should target the projection path that plain OpenBLAS still wins, without delegating production to a vendor library. Original seven matrices, oneMKL replay, genuine ensemble and operator provenance, thermal counters, deflated openQCD, QUDA, native Arm/Hopper, distributed and full-configuration evidence remain open.
