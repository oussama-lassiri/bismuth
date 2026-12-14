# Stage 3 CPU investigation · 14 December 2026

[Report and source](https://github.com/oussama-lassiri/bismuth/tree/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1).
[D07b change for review](https://github.com/oussama-lassiri/bismuth/pull/2). No original-machine acceptance.

**Historical checkpoint at 2576601.** See the [revised verifier, inverse regression and exact error floor](README.md) before using any numbers below.

## What caused the slowdown here

[Instrumentation](instrument.py) counts exact rechecks in a disposable copy of the
original verifier. On synthetic 378751 the warm check spent 11,683 of 12,092 ms
(96.6%) recomputing 441 imaginary components and zero real components.
The generated 1300 control triggered neither. [Record](attribution.log).
The measured first number is specific to an exactly paired synthetic field.
The report's independent reverse solve has a small mismatch and its trigger counts
remain unknown. The reported 4525.449 vs 95.638 ms is a different machine and input.

09cbbeebbe247e4778d30ea64865d72e91089039 distributes output cells on the existing pool.
257660161d59b6b33ad1a90b181727f0c29507a7 defers carries in signed overlapping bins.
Both tests, all terms, accumulator precision, zero policy and final rounding are retained.
[Release suite](tests.log), [rational and long cancellations](dot.log).
On this CPU a single additional [radix-16 experiment](radix.py) took 2284.594 ms
[on the same synthetic case](timings.csv). It passed the [same arithmetic checks](radix.log).
Leave it out pending small inverse costs, stack impact (17 KiB accumulator), carry stress
and repeated multi-workload comparisons. The short tests do not reach the 2^30 carry
interval of the submitted variant.

## Matched calls and strict error

[Per-process results](timings.csv), [input hashes](fixtures.sha256), [generated control](control.sha),
[references](references.sha256), [executables](binaries.sha256). AMD EPYC 9V74, CPUs 1–4,
one fresh process per engine and order, first invocation untimed, one timed call.
Same directed products, complex doubles, output order and preparation boundary. All projections,
scratch use, trace and corrections included. Files and runtime startup excluded. Both thread
placements per vendor. Harness text saying 24 is a fixed label. The actual worker budget
was four with one vendor thread per worker, or four internal threads. Peak MiB is per process
including inputs. Load on other cores varied, particularly in batch pass two. No thermal
telemetry, isolation gate or 24-core claim. Repeat on the report machine before acceptance.

| Case | Original ms, both orders | Draft ms | Draft peak MiB | Fastest eligible vendor in each order, ms | Draft misses |
|---|---:|---:|---:|---|---:|
| Synthetic 800, 378751 | 11848, 11457 | 2924, 3029 | 400 | none | 1 of 441 |
| Synthetic 800, 607321 | 11984, 12598 | 3167, 3462 | 400 | OpenBLAS 391, oneMKL 486 | 1 of 441 |
| Synthetic 800, shared bank × 6 | 72265, 70931 | 19424, 19852 | 842 | none | 2 of 2646 |
| Generated 1300, native harness seed | 1834, 2085 | 1787, 1820 | 1051 | OpenBLAS 2124, 2064 | 0 of 441 |

On the batch the fastest raw vendor was OpenBLAS outer at 2988 and 3399 ms, with one miss.
No speed ranking if a path fails even one entry. Draft outputs match the original byte for byte
in every paired call. Relative errors use complex magnitude against a separate NumPy
extended-precision dense expansion, no absolute floor. This is stricter than the report's
floor and differs from its oneMKL reference. Index is zero-based in the report's native
D, Cross, Paired order. Batch indices include 441 times the table index. These are separate
observations from the historical report's two misses. Peak vendor memory at 1300 ranged from
1413 to 1448 MiB. The native control generator uses seed 0x13001300. Upstream published
no hashes for those files. Independent control error peaked at 2.80e-14 for the draft.

## Can we detect the failures without looking at an answer?

[Diagnostic](probe.py) reads the actual partial sums for each entry after the call.
Try compensated reprojection when sum(abs(partial)) / abs(total) exceeds 4096.
That threshold was fixed after examining the first profile and before generating the
four new inputs. It is an empirical screening rule. Reuse the two-product residual and
compensated sum experiment from PR 1. Never select by a reference value or index.

- [First eight tables](probe.csv) had four strict failures in 3528 entries. The screen
  selected six entries. No misses remained after recomputing them.
- [FMA adapter and four additional holdouts](holdouts.csv) checked all 5292 entries,
  including odd mode counts, unrelated operators and a reverse matrix perturbed at 1e-8.
  The additional miss at size 516 fell from 7.21e-12 to 3.83e-13. All five misses
  were found by seven flags across the twelve tables. These measurements include
  concurrent work outside the test CPUs and are for numerical diagnosis.
- **Keep this out of production.** It can replace an exactly corrected component,
  is unproved at extreme scales and can add hundreds of milliseconds. Next retain
  exact component flags, validate both the original and revised projected dots,
  test cancellation within a single chunk and reuse corrected panels. The production
  PR makes no accuracy claim beyond preserving the original behavior.
