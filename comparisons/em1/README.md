# Knechtli Em1 investigation · 14 December 2026

## Latest exact trace review

[New measurements, proofs, limitations and BUW pilot](DIGITS.md) for
[draft #2](https://github.com/oussama-lassiri/bismuth/pull/2) at
9dcb75b0bbc9c9061cbc7ed542be4ccc2bc49c14 (docs updated at d95e006) supersede the timing sections
below. The perturbed synthetic 800 case passed all 441 checks and still
took 1.30–1.56 times as long as the fastest qualifying rival per order.
The six-table run retains two strict misses. Estimates from compensated
reprojection are separate diagnostic outputs. No change to protected values.

## Previous review heads

- [Exact cancellation](https://github.com/oussama-lassiri/bismuth/pull/2) at a2abe3897666962c395d8613ec0f252960e29bbf
- [Conjugate panels](https://github.com/oussama-lassiri/bismuth/pull/3) at 54fbd4528fcec3031f43ef49d1504ea54a563485
- [Dirac workspace and residuals](https://github.com/oussama-lassiri/bismuth/pull/4) at 8306d744297cf8fff48e3a74d5a68a17845deb43

[105 combined release tests](integrated-scale.log) passed on this host.
[Solver sensitivity](SOLVERS.md) shows why even a full residual below 1e-12
does not by itself certify individual distant projections. The [GPU handoff](GPU.md)
uses artificial matrices to check file exchange here. Native output, the
original thermal and hardware gates, full deflation and genuine ensemble tests
are outstanding.

The [report checkout](https://github.com/oussama-lassiri/bismuth/tree/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1) and the two seeded gauge files are identified.
The 800 × 800 GPU propagators and genuine ensemble remain unavailable.
**No reproduction of the reported 4525.449 vs 95.638 ms pair.** Do not substitute
the results below for it. No hardware gate, complexity acceptance or merge.

- [Versions and reproduction](REPRODUCE.md), [rivals and missing scope](RIVALS.md)
- [Original attribution and first draft](TABLES.md), [Dirac and deflation](SOLVERS.md)
- [CPU projection and GPU traffic](PROJECTION.md)

## Earlier verifier

[Draft #2](https://github.com/oussama-lassiri/bismuth/pull/2) at
a2abe3897666962c395d8613ec0f252960e29bbf keeps the same trigger inequalities
and exact products, worker pool, ordering within each dot and rounding. Each long
dot uses a 17 KiB accumulator. In base 16 the 106-bit product shifts at most three
places. Carrying each 131072 terms bounds the bin magnitude before incoming
carries by 2^126 + 16. The geometric sum including incoming carries fits i128.
Full exponent coverage includes subnormals. The second commit in this revision
enumerates columns and rows without dividing every flat index.

[Reversed fresh-process comparison](replay.csv) in milliseconds, four EPYC CPUs,
one warmup and one timed call, identical inputs and outputs required between
Bismuth builds. Both inner and outer schedules per vendor. Best passing vendor
per order uses the strict complex relative threshold of 1e-12 on every entry.
Measured peak includes inputs. Preparation of files and startup are outside
timing. Other cores were active during some runs, including the first control.
No power or thermal counters. Repeat on a quiet node.

| Case | Original | Updated | Best eligible vendor | Updated peak MiB | Misses per call |
|---|---:|---:|---|---:|---:|
| Synthetic 800 with 1e-8 reverse perturbation | 12209, 11568 | 2111, 2184 | oneMKL 459, 470 | 400 | 0/441 |
| Synthetic 800 seed 607321 | 12192, 12253 | 1933, 2204 | OpenBLAS 464, oneMKL 476 | 400 | 1/441 |
| Harness control 1300 | 2402, 1983 | 2448, 1890 | OpenBLAS 1899, 2022 | 1051 | 0/441 |

The perturbed case still loses by about 4.6×. Its best vendor peaked at 564 MiB.
At 1300 the order changed and OpenBLAS peaked at 1424 MiB. No stable speed win.
[Additional two-process sweeps](final.csv) compare outputs to archived original
bytes in [timings.csv](timings.csv) or [stress.csv](stress.csv). The first 800
profile took 1606 and 1832 ms after 11848 and 11457 ms previously. Six synthetic
tables took 10625 and 10599 ms after 72265 and 70931 ms, peaking at 842 MiB.
These are separate sweeps. One of 441 and two of 2646 strict failures persist
respectively. All output bytes are unchanged. No ranking for a failing case.

The [sensitivity experiment](stress.py) uses the regenerated banks and **one**
locally solved projection column. The other 799 columns are random. Paired
reverse mapping triggered 196 real and 245 imaginary checks. An independent
1e-8 perturbation left 196 real and 242 imaginary checks. The unmodified
algorithm with instrumentation spent 10483–12465 ms in those passes. Actual
report trigger counts remain unknown. [Input hashes](stress.sha256).

## Reject the shared accumulator

[Variant runs](variants.csv) separate the narrower base and column iteration.
[Known inverse](inverse.rs) tests lower bidiagonal Cholesky factors with diagonal
powers alternating between ±350 or all unit. At sizes 32, 64 and 128 the
[initial overlapping bins](inverse.csv) cost 379, 1874 and 8689 microseconds
against 273, 1279 and 5882 originally on extreme inputs. Base 16 throughout was
even slower. **Reject both shared implementations.**

8a169eae6df17a7f2951ea2827a9c53e30c98a74 keeps the original Cholesky path
and uses the large accumulator only for traces with at least 4096 matrix
elements. [First recheck](recheck.csv) and [final head](final-inverse.csv).
The final extreme-input medians were 283, 1229 and 5692 microseconds vs 285,
1223 and 5719 in that run. Ordinary inputs had mixed results within 5%.
All analytic checks passed. These small measurements cannot rule out every
regression. [Rational and carry tests](verifyisolated.log) exercise both paths.
A disposable checkout with #2, #3 and #4 together passed [104 release tests](latest.log)
with [these file hashes](latest.sha). The older [103-test run](combined.log)
used 2576601 with the same #3 and #4. No branches merged.

## Why changing only the final sum cannot fix the five misses

The previous [screen](TABLES.md) selected seven cells in twelve synthetic tables.
Two additional sensitivity tables selected none. For each of 6174 entries,
[record the exact trigger mask](protect.py) before changing any value. Reproject
only screened entries using compensated products. [Locking the original
components](protected.csv) blocked seven changes and fixed only one of five misses.

For a real component fixed to x and an imaginary component free to take any
value, the smallest possible complex error against z is |x − Re(z)|. Exchange the
roles for an imaginary lock. Combine two locks by Euclidean norm. Divide by |z|
for the relative floor. This is independent of how the free component is computed.

[Independent exact reconstruction](exact.py) splits the binary inputs into
signed base-65536 digits. Bounded integer matrix products fit binary64 exactly
for these moderate inputs. Carry and form the final trace with integer dot
products and arbitrary-precision integers. [32 small scalar rational checks](exactcheck.py)
cover dense and diagonal operators. [Exact fractions and threshold decisions](dyadic.csv)
confirm that **four** locked values alone exceed tolerance, with relative floors
of 1.29e-12 to 5.32e-12. This conclusion applies only to these inputs.

[Alternate output](alternate.csv) repeats the exact trace after improving
the two projected operands. The original output is kept and checked separately.
All 6174 alternate entries passed the extended reference and all seven flagged
entries passed the exact oracle. The screen is heuristic and this changes the
operands of the protected reduction. Keep it outside production. It still needs
range protection, adversarial within-chunk cancellation, actual propagators,
holdouts and overhead checks. Carry both outputs through validation. Never
silently replace the original exact result.

## Exponent extraction trial, keep out of #2

[Comparison-only code](normal.py) extracts the two exponents and handles normal
finite products with integer masks. Other cases still take the original decoder.
[Checks](normal-check.log) passed. Every captured Bismuth output matched the
previous bytes. The trigger-heavy [paired and perturbed cases](normal.csv)
improved in both orders. The [six-table trial](long.csv) took 9.84 and 8.60 s
vs 11.82 and 11.29 for a2abe38. The same two misses still apply.

[Four new holdouts](fresh.csv) from [fresh.py](fresh.py) all passed for the
three Bismuth builds. At 260, 324 and 516 the new path was faster than the
draft in both orders. OpenBLAS still beat the new path on those three sizes.
The unrelated 384 case appeared slower. [All six order permutations](revisit.csv)
gave 51.88 vs 51.68 ms using the median of seven warm calls in each process,
then the median across processes. At 1300 the [four further orders](control-repeat.csv)
gave 1960 vs 1817 ms and the trial lost three times. This control normally
runs no exact rechecks. Separate compilation on another core and changing
load are confounders. Do not attribute that difference to marginal exponent
costs. That experiment remains excluded until the control has been independently repeated
with equivalent code placement, quiet cores and the same original gate.

The names original, combined and normal denote ffa60e1, a2abe38 and this
unpublished experiment respectively. All new references use the same extended
precision checks and original relative threshold. The 1300 repeat uses the
outer vendor configurations only. Both were the faster configurations in the
original comparison. [Input and build hashes](normal.sha256).
