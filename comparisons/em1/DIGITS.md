# Exact trace checks on shared operator tiles

[Draft #2](https://github.com/oussama-lassiri/bismuth/pull/2). The numerical
commit is e4fd7cb7c4373de41f1414f207da250a876625b3. The next commit adds an
untimed check in the standard benchmark. Use a2abe3897666962c395d8613ec0f252960e29bbf
as the previous draft and ffa60e196a9d2efe38c03b2bb4c71bb7b79269dd for the
report-compatible numerical source. The accepted report binary is unavailable.

These are CPU controls on one shared EPYC 9V74 host. No recovered GPU output,
ensemble measurement, thermal evidence or original gate result. The 800 case
named perturbed has one measured column, 799 generated columns and a deliberately
perturbed reverse. The [input hashes](stress.sha256) and [construction](stress.py)
are unchanged. The six other pairs are synthetic. Do not compare times here
numerically to the 4525.449 and 95.638 ms in the original report.

## What changed

We still decide whether to correct each real or imaginary component from the
original table and the original norm thresholds. The compact view regenerates
the rounded diagonal products once per tile. The same 768 complex entries are
shared across all active pairs. A worker encodes each tile sum as three or
four signed words and an exponent. Each word becomes two exactly representable
terms in the prior integer accumulator. The trace is rounded once, with the
prior finite and signed-zero replacement rules. No result or sub-sum from
another engine is used. Untriggered components retain their original bytes.

The first version had only three words. On the perturbed 800 example 39,825
of 273,750 tile checks were out of range, costing a complete reread of 190
component sums. Adding a fourth word cut that to 27 tiles across nine sums
with 1024-entry tiles. The working version shortens tiles to 768 for a simple
signed overflow bound and falls back on just the offending tile. These counts
are from diagnostic builds and do not describe the final tile geometry.

## Why this represents every product

Let e be the sum of the two maximum unbiased exponents plus four. Ignore
exact zeros when finding the minima and maxima. All-zero blocks can use
exponent zero. Reject subnormals, infinities and NaNs before SIMD processing.
Use original products if e lies outside [-800,900], the combined exponent
spread exceeds 100, or a worker is outside nearest rounding mode. The scalar
algorithm remains available for sparse checks, large banks and non-AVX2/FMA
dispatch. The current production line as a whole is x86-specific.

1. For a nonzero product xy the leading exponent is at most e−3. Its lowest
   possible bit is e−108−spread. Thus all products and their residual bits
   are representable without overflow or underflow. Compute p = round(xy)
   and q = fma(x,y,−p). Then xy = p+q exactly. This uses
   [Ogita, Rump and Oishi, algorithm 3.5](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf).
2. Adding a center of 1.5 times 2^b rounds to multiples of 2^(b−52)
   for offsets of magnitude at most 2^(b−1). Relative to the center's
   binary representation, the bit pattern changes by the signed count of
   grid units. This also holds at the two endpoints. Subtract the center
   exactly. Subtracting the rounded part from the input is exact too, as
   the nonzero part differs by at most a factor of two.
3. For spread ≤48, p is on the e−104 grid and q on the e−156 grid.
   Extract the first two words from p with b=e,e−52 and two from q with
   b=e−52,e−104. For spread ≤100, one more level on each suffices.
   The first q fits because the rounding error in p is at most 2^(e−55).
4. Each grid receives at most two contributions of at most 2^51 units
   per product. There are at most 1536 products. The magnitude of the
   signed digit sum is bounded by 3 times 2^61, below 2^63. Integer
   addition modulo 2^64 followed by subtracting the bias counts therefore
   recovers the exact signed sum. Splitting at bit 32 avoids any integer
   conversion wider than binary64 precision. The lowest scale is 2^−1008.
5. The extra shared digit buffer is capped at 32 MiB. A failed reservation
   uses the scalar path. The transient diagonal block holds at most 16 ×
   768 complex doubles per worker, 192 KiB. Operator storage is unchanged.

[Independent integer check](digitproof.py) decodes both operands in Python
and compares the exact scaled integer, before rounding, for 8192 components
including cancellation, maximum lengths and both exponent windows.
[Results](digit-proof.log). The [104 release tests](digit-release.log) include
a mixed diagonal/dense test against the original scalar reduction. These tests
do not establish new projection accuracy. A genuinely wrong projected entry
can remain wrong when its products are summed exactly.

## Matched observations

[Each order and winner](digit-summary.csv), [800](digit-primary.csv),
[batch](digit-batch.csv), [1300](digit-control.csv) and [fresh inputs](digit-fresh.csv)
retain all 136 processes, including disqualified calls. The numerical source
used for dig6 is e4fd7cb. Combined means a2abe38. Original means ffa60e1.
The controller alternated the order and reversed it in the next allocation
of processes on the same host. The 800 orders 2 and 3 rotated the starting
engine too. No vendor shares a running process with another implementation.

| Input | Previous draft ms | New draft ms | Fastest passing vendor ms | Strict misses per new call |
|---|---:|---:|---|---:|
| Perturbed 800, order 0 | 2085.922 | 857.217 | oneMKL 582.157 | 0/441 |
| Perturbed 800, order 1 | 2035.771 | 750.167 | BLIS 577.731 | 0/441 |
| Perturbed 800, order 2 | 2207.973 | 723.498 | BLIS 463.294 | 0/441 |
| Perturbed 800, order 3 | 2175.417 | 664.654 | oneMKL 485.757 | 0/441 |
| Six 800 tables | 12378, 11332 | 3641, 3088 | none | 2/2646 |
| Generated 1300 | 1965, 1736 | 1825, 1797 | OpenBLAS 1893, 1759 | 0/441 |
| Near paired 256 | 40, 40 | 26, 19 | OpenBLAS 17, 16 | 0/441 |
| Profiled 340 | 293, 272 | 58, 62 | none | 1/441 |
| Unrelated 416 | 73, 57 | 68, 67 | OpenBLAS 70, 65 | 0/441 |
| Perturbed profile 532 | 678, 744 | 228, 205 | OpenBLAS 146, BLIS 128 | 0/441 |

For the first four rows the new implementation took 1.30–1.56 times as
long as the fastest qualifying rival, down from 3.52–4.77 times for the
previous draft in the same orders. The reported memory high-water mark was
400.3–400.5 MiB vs 399.8–400.0 MiB before and 550.0–563.6 MiB for the winners.
Peak RSS includes inputs, allocation and warmup and cannot measure individual
scratch lifetimes. New batch peaks were 842.2 and 842.5 MiB. On the 1300
control the new draft peaked at 1050.5 and 1050.3 MiB vs OpenBLAS at 1424.4
and 1424.3 MiB. The ranking reversed there and at 416. Keep the 416 slowdown
in order 1 open until repeated. Every new Bismuth capture matched previous
bytes, including the misses. The four fresh cases also matched a new build
of the original. Failed cells do not qualify for speed rankings.

Timing uses four CPU IDs, one warmup, two calls per 800 single process, one
per batch or control process and three per holdout process. The raw sample
lists and the harness medians are both recorded. Each vendor had outer
parallelism with one internal thread and a separate four-internal-thread
trial. CBLAS LP64 oneMKL 2026.2.2 GNU, OpenBLAS 0.3.29 pthread and BLIS 2.1
pthread used the same outputs and the same benchmark adapter. The clock
covers operator products, traces and corrections, with scratch reused after
warmup. File reading, input preparation, allocation before the timer, the
independent reference and final capture are excluded. Compare cold-start
costs separately. No thermal telemetry. The small holdouts overlapped a
release build on separate cores. The main sequence waited for release tests
and ran serially. [Load snapshots](digitseries.log) cannot prove isolation.
These runs cannot certify the original i9 target or BUW performance.

## Where the error starts

At size 340 all [nine configurations](digit-common.csv) missed entry 182
in both orders. The [rational reconstruction](digit-exact.csv) gives a real
answer with zero imaginary part. The imaginary component fixed by the
cancellation rule alone implies 4.4104e-12 relative error even with the best
possible real component. Actual error was 1.5248e-11. A separate compensated
operator product and exact trace got 2.4568e-13. Changing the protected output
would violate the existing contract. Its error is still counted.

The [single-path example](digitinside.py) isolates loss inside an operator
application. One active row adds 1, 2^-54, -1 and 2^-54 in that order. The
first tiny term disappears before the trace sees the row. The exact output
is -2^-53. [Three Bismuth versions and all three outer vendor schedules](digit-inside.csv)
returned -2^-54 in 14 places, with 245 correct structural zeros. The ratio
of absolute partial trace sums to absolute result was 1, even though half the
answer was lost. Repeating just the trace with perfect arithmetic cannot help.

## Screening experiments, comparison builds only

- A [coarse bound](digit-bound.csv) flagged all 245 zeros too. Separating
  the two halves eliminated those flags here. A more sensitive threshold
  [selected 6,878 of 7,938](digit-threshold.csv) ordinary entries. Reject.
- A [largest path test](digit-alternate.csv) with threshold 4096 caught the
  [smaller relative loss](digit-moderate.csv) but missed [32 lost terms](digit-crowd.csv).
  Scaling it with n [caught those](digit-adaptive.csv) but missed the [next case](digit-flat.csv), a
  [long run of small terms](digit-plateau.csv).
- The [row experiment](digit-row.csv) computes Euclidean norms of operator
  rows and maxima of input columns within each half. Combine the two sides
  only for compatible halves, taking the largest product B. Evaluate a
  separate estimate when B is positive and n × 2^-53 × B ≥ 1e-12 × |output|,
  or when the partial trace ratio exceeds 4096. This is a heuristic for
  moderate inputs, **not an error bound**. It does not sum all contributing
  paths. The implementation rejects unsupported magnitude ranges.

Across 22 tables the heuristic selected 65 of 9,702 entries, including all
62 strict errors. Recomputing both projected operands with compensation and
then taking an exact trace would clear all 62 against these references.
That estimate differs in 23 protected real or imaginary components. It goes
only to the diagnostic log. Captured table bytes match the existing outputs.
Screening the six synthetic 800 tables took about 7–10 ms each in a single
instrumented pass. Reprojection cost up to 711 ms more per table. These
single-pass diagnostic timings include different work from the ranked calls.

After fixing the screen, a [seeded holdout](digitunseen.py) varied the
complex phase, row, column, operator, length and scale across 12 more
tables of sizes 172–316. These share the single-path construction.
[All 168 errors among 5,292 entries](digit-unseen.csv) were flagged and
had exact dyadic answers in the separate estimate. All 2,940 structural
zeros stayed zero. Prior, new and instrumented outputs remained byte-identical.
The ordinary results still fail. This test says little about dense random
multi-path cancellation, unmeasured operators or a physical ensemble.

## Build and handoff

The [ordinary bench_openblas check](digit-parent.log) on 9dcb75b0bbc9c9061cbc7ed542be4ccc2bc49c14
passed its additional untimed test. All 26 named kernels survived the local
release link with no vector stack references detected by [the scan](checkparent).
This does not replace the original gate or its complexity limits.

The private CPU pilot Bismuth-BUW-Em1-CPU-v3.zip has SHA-256
`2f28b5f10b2d8c34039fec83172c28b94f0568145a03e41652dd4eca0e622118`.
It packages the e4fd7cb numerical source, a2abe38, the report-compatible
baseline and a separate vendor adapter. Optional BLIS needs LP64 CBLAS and
64-bit dim_t. The script refused to infer four physical cores from missing
sibling topology. A fresh extraction built successfully and [18 size-160
smoke processes](digit-kit.csv) passed on one CPU. No BUW job was submitted.
The four-CPU comparison above uses the separate research controller.

## Control repeats and cost breakdown

[Six more orders at 416](digit-repeat.csv) ran seven warm calls per process.
[Two new orders at 1300](digit-recontrol.csv) used one warm call each as in
the first trial. Each order included both Bismuth versions and all six vendor
schedules. [Per-order results](digit-recheck.csv) and [host load](digitrepeat.log).
All 64 new processes passed. At 416 the new draft was faster than the previous
draft three times and slower three times. It beat the fastest vendor in four of
six orders and lost twice to BLIS. At 1300 the draft took 2087 and 2175 ms vs
2512 for BLIS and 2476 for OpenBLAS. The original two orders are still part of
the record, including the loss to OpenBLAS. A stable lead over the prior draft
or rivals is unproven for both controls.

[Separate phase measurements](digit-phase.csv) used a [temporary copy](digitphase.py)
of 9dcb75b, with captures compared byte for byte to the timed run. Each row
below excludes warmup. These six processes are for attribution only. The
first operator application can include first-touch page faults. A rustdoc
build ran briefly on a separate CPU during the diagnostic work.

| Job | Operator application ms | Partial traces and fold ms | Exact checks ms |
|---|---:|---:|---:|
| Perturbed 800, forward order | 459.5 | 26.0 | 110.6 |
| Perturbed 800, reverse order | 479.4 | 31.5 | 115.4 |
| Six 800 tables, forward order | 2487.6 | 221.2 | 786.6 |
| Six 800 tables, reverse order | 2547.1 | 228.4 | 792.3 |
| Control 1300, forward order | 1707.9 | 109.3 | 0.007 |
| Control 1300, reverse order | 1601.0 | 84.3 | 0.007 |

Operator application now accounts for about three quarters of warm time
in the perturbed 800 case. Target that work next while preserving product
order and the existing imbalance dispatch. Do not remove exact checks.
[Updated API documentation](https://github.com/oussama-lassiri/bismuth/commit/d95e006820c4d4cc5be609cae363d3814c0a342e)
explains the numerical limits and extra private memory. This commit changes
comments only. Building the documentation succeeded with an existing
invalid HTML tag warning in src/dirac/gauge.rs.

## Rejected operator experiment

[Local tile experiment](digitlocal.py) at d95e006 attempts to keep the 8×6
output in registers, skip redundant output prefetches, unroll depth by two
and specialize the unit-scale epilogue for the three-product operator path.
The first version used an iterator over pairs of vectors in the epilogue.
Its disassembly contained 60 vector stack references. It was never timed.
Explicit indexing removed these references in this non-LTO comparison build.

[All 40 isolated processes](digit-local.csv) and [20 comparisons](digit-local-summary.csv)
used the same four CPU IDs, alternated versions and matched output bytes.
The new kernel took 7–20% less time in all four orders at perturbed 800.
It made the synthetic six-table batch 14.3% and 14.5% slower and lost both
1300 controls (+14.2%, +1.4%). Sizes 256, 416 and 532 were mixed. Reject
this variant. Do not select by table count, data or benchmark dimension.

## Shared errors can escape the screen

After the 12 holdouts, [a new construction](digitmany.py) transmits the same
operator rounding loss along several paths. At size 256, activate the first K
columns of the forward input and K matching rows of the reverse. The exact
entry is −K × (2^-10 + 2^-49). The ordinary result drops the second term.
[The row heuristic](digit-many.csv) caught the 14 wrong entries for K = 1,
16 and 32. It missed all of them at K = 64, 96 and 128. Relative error was
1.819e-12 throughout. The partial trace ratio remained 1.

[Two variants](digitaxis.py) aggregate squared weights over compatible rows
on [one side](digit-many-axis.csv) or [both sides](digit-many-both.csv).
Each detected all six constructed cases. On the earlier 22 tables these
would raise [selection counts](digit-energy.csv) from 65 to 154 or 642.
Counts were evaluated offline against captured outputs. No speed claim.

[Replicating along both axes](digitcross.py) defeats both variants. Each of p
rows contains p ones, 32 copies of p × 2^-54, p negative ones and p × 2^-10.
The active 128 columns lead to 128p contributions. All six tests still have
14 ordinary errors. The [peak](digit-cross-norm.csv) test missed every one.
The [one-axis](digit-cross-axis.csv) and [two-axis](digit-cross-both.csv)
variants missed all 14 for each p = 4, 8, 16, 32. The reference is exact
dyadic arithmetic. The captures matched the earlier and current numerical
drafts. **None of these screens certifies accuracy.** Keep separate
reference calculations and investigate operand residuals directly.

[Recomputing every entry](digit-force.csv) separately on those six
two-axis inputs recovered the 84 wrong entries, including the 56 missed by
the stronger screens. All 2,646 diagnostic estimates agreed with the exact
values. The ordinary captures still contained all 84 errors. There is no
claim that this extra work is cheap, universally accurate or compatible with
replacing the protected components.

## Combined correctness

A disposable combination of #2 d95e006820c4d4cc5be609cae363d3814c0a342e,
#3 54fbd4528fcec3031f43ef49d1504ea54a563485 and
#4 8306d744297cf8fff48e3a74d5a68a17845deb43 passed
[108 release tests](digit-stack.log). [Combined file hashes](digit-stack.sha256).
No branch was merged. The timing runs above use #2 in isolation.
