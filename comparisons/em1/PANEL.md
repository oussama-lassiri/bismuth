# Operator-panel experiment

14 December 2026. Comparison-only experiment on draft #2 numerical source
e4fd7cb7c4373de41f1414f207da250a876625b3. No production source was committed.

## Hypothesis

The shared packed operator stage spends most of its time in worker-local groups of
two 8-row panels. Grouping four panels could reduce scheduling and packing overhead.
Grouping one panel tests the opposite cache/work balance. Only the private constant
GP changed from 2 to 4 or 1. No algorithm, arithmetic order, dispatch rule, input or
output layout changed.

## Matched run

The exact report toolchain was rustc 1.100.1
(20ddd01716a87c0fcf06ae4752d85a4abc15bcdf). All builds used edition 2021,
-O, codegen-units=1 and llvm-args=-align-all-functions=6. The harness was the
CPU v3.1 adapter derived from a62b6a0. Every process used four assigned CPUs.
Each process warmed once and recorded three calls. Four process orders rotated
and reversed the variants. No vendor ran in these processes. Temperature and
frequency counters were unavailable, so these results cannot satisfy a hardware
gate or rank a competitor.

The original 1300 generator supplied the first control. An unseen size-800
profile input used seed 9128443 and the same binary format, 21 operators on each
side and 441 complex outputs. It is synthetic and has no Em1 interpretation.

| Case | GP=1 vs base | GP=4 vs base | Output |
|---|---|---|---|
| 1300 control | lost all four orders by 4.6–9.8% | won three by 2.1–3.6%, lost one by 4.9% | byte-identical in all 12 processes |
| unseen 800 profile | not continued after 1300 loss | lost three orders by 0.7–3.6%, won one noisy order by 18.4% | byte-identical in all 8 processes |

Pooled sample medians at 1300 were 5286.912 ms for GP=2, 5656.237 ms for
GP=1 and 5153.577 ms for GP=4. The apparent 2.5% pooled GP=4 gain does not
overrule its order loss. Peak memory stayed 1050.5–1050.6 MiB. At 800 the base
and GP=4 medians overlap and the process ordering is inconsistent. Peak memory
stayed 400.3–400.5 MiB.

Both unchanged and GP=4 sources passed the 61 release tests available in the
portable source bundle. All output hashes match within each input. This does
not add strict cancellation coverage. The 1300 input passed its existing
finite checks. The 800 profile output lacks an independent extended-precision
reference in this experiment.

## Decision

Reject GP=1. Do not keep GP=4. A one-line cache grouping change is tempting,
but it regresses three of four unseen-800 orders and one 1300 order. The result
does not satisfy the repository rule against unexplained regressions. Future
operator work should measure packing, kernel and writeback separately and target
a mechanism shared across shapes. Preserve GP=2 until a new hypothesis passes
the original 800, six-table, 1300 and adjacent holdouts.

[Raw rows](panel.csv) retain every sample, order, memory peak and output hash.
