# Knechtli CPU checkpoint · 16 December 2026

[Run the BUW kit](em1/buw5/README.md) · [Scientific contract](em1/buw5/SCIENCE.md) ·
[Original data audit](em1/ARCHIVE_INPUT_PROVENANCE_20261216.md) ·
[Historical measurements](em1/ORIGINAL_GAP_AUDIT_20261216.md) ·
[Full experiment log and rejected approaches](https://github.com/oussama-lassiri/bismuth/blob/09c3d4c20b2069b1a264c52137e9273e9dad2573/comparisons/PROGRESS.md) ·
[Rival inventory](https://github.com/oussama-lassiri/bismuth/blob/09c3d4c20b2069b1a264c52137e9273e9dad2573/comparisons/em1/RIVALS.md)

## What is integrated

The offline kit ports the staging and comparison work on #1 and integrity checks
through #28. It checks all 441 entries per table against an independent extended
precision reference. It records first calls, warm calls, wall time, peak RSS,
raw captures and thermal observations by process. Use site_check.py with
independently computed site tables to check numerical conventions.
Do not treat matching local digests as proof of data origin.

[PR #31](https://github.com/oussama-lassiri/bismuth/pull/31) combines #30, #27,
#15, #3 and #6 and their ancestors at ed741822a159459be7322b2c0131d30ba836e149,
tree 8b6f52fc0f2ce64c9a715bf5f5e37065ced8b21d, on main ebfb9938b95e6f03e7b5f2b44a2fc8a52c86226e.
The numerical changes remain candidates. The 24-panel threshold now governs
pairing only. The 16×6 route remains available below it. A full-width n=800
slab has 134 six-column panels or 67 pairs. Exclude rejected #20 and preserve
the current numerical line where the older #1 conflicts.

On the shared Xeon Platinum 8573C, rustc 1.100.1, the integrated release passed
115 tests using OpenBLAS 0.3.29 and a separate OpenBLAS 0.3.21 LAPACK reference.
The first attempt lacked the separate LAPACK library. Repeating the entire suite
with BISMUTH_LAPACK_LIB gave zero failures. The original gate on local replicas
of these exact trees passed the frozen-file checks and rejected the combined
1,678-line diff at the default 120-line cap. No cap override, hardware acceptance
or production promotion. Validate individual tickets on the original i9.

## Generated diagnostics only

Use the [pinned sources](em1/buw5/revisions.json) and build.sh flags.
Two four-logical-CPU bench_openblas passes ran in opposite orders, each with a
first call and one measured call per process. Seed 997521, profile generator.
These are exploratory samples on a shared VM without physical topology or
thermal counters. Background activity varied. No ranking is accepted.

| Generated n=800, 441 entries | Pass 1 ms | Pass 2 ms | Max peak MiB | Strict failures per pass |
|---|---:|---:|---:|---:|
| December source | 19350.756 | 18869.328 | 399.9 | 0 |
| Integrated | 999.230 | 1105.773 | 400.7 | 0 |
| oneMKL 2026.2.2 outer | 597.075 | 745.053 | 564.7 | 0 |
| oneMKL inner | 1075.700 | 1243.190 | 551.0 | 0 |
| OpenBLAS outer | 561.133 | 680.970 | 545.8 | 0 |
| OpenBLAS inner | 1609.502 | 1283.923 | 539.4 | 1 |

The original and integrated results were byte-identical across passes.
Worst relative error was 1.217e-13 rounded up. OpenBLAS inner missed the
strict threshold at zero-based index 362. The profiling copy reproduced the
original output and rechecked all 441 imaginary components, zero real ones.
The warm verifier took 16864.621 of 17618.867 ms. This attributes the slowdown
on this generated input only. Never transfer that percentage to the report.

The six-table layout check used exact phase changes, permuted operators and
power-of-two scales of the same generated input. All 2,646 entries passed in
both orders for integrated, oneMKL outer and OpenBLAS outer. These related
cases are a layout control and cannot stand in for six physical time pairs.

[Raw timings, output hashes and strict errors](em1/diagnostic-20261216.csv)
cover all 58 fresh processes. An additional four rounds on the same generated
800 input used three warm calls per process and two orders plus their reverses.
Medians of those process medians were 599.542 ms integrated, 442.672 ms
oneMKL outer, 507.266 ms OpenBLAS outer and 789.865 ms BLIS 2.1 outer.
oneMKL outer beat integrated in all four rounds. Integrated used 400.6 MiB
peak vs 568.9 MiB for oneMKL outer. OpenBLAS inner missed the same entry in
every round. Do not combine the two timing series or infer a physical speedup.

The generated n=1300 integrated outputs matched the baseline byte-for-byte.
All 441 entries passed for every tested engine. The integrated calls took
2450.447 and 1678.206 ms vs 1751.210 and 1719.851 for oneMKL outer, with
opposite ordering of the two engines by elapsed time. The machine was shared
with reference work and compilation on other logical CPUs in parts of these
diagnostics. Retest the size control in isolation.

The offline ZIP SHA-256 is 78b746e3328765505202a3be742e3860a93319b9d416f85ec2cb981926f773c9.
Two v5 four-worker smoke returns passed strict numerical replay. Review correctly
left them unresolved. The negative suite rejected 31 altered records. A separate
unit test with simulated site metadata detected a sign error at the final entry
of the sixth table. A real BUW allocation and actual site outputs are still needed.

## Outstanding

1. Recover the seven original blocks, fourteen banks and independent manifest.
   Run two full single and batch allocations. Check the original strict failures,
   verifier counts, first calls, warm samples and memory per configuration.
2. Obtain the actual ensemble data, operator mapping and independent connected
   tables separately. Confirm all other contributions and analysis steps before
   claiming full workflow coverage.
3. Keep the 1300 random control separate. Rerun on physical BUW EPYC and the
   original i9. Compare the fastest strictly passing schedules per cell.
4. Match openQCD 2.4.3 with and without deflation on identical RHS, true residuals
   and setup budgets. Match QUDA on the same GPU including projection and basis
   movement. Native Arm, Hopper, distributed runs, full configurations and the
   wider real/complex operations in the linked inventory are outstanding.
