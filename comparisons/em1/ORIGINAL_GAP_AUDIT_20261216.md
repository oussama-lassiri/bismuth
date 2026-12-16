# Original Knechtli Em1 n=800 gap audit — 2026-12-16

Status: **diagnostic evidence only; not an accepted Em1 comparison**.

This note audits the archived real-input run rather than substituting generated matrices. The archived harness and logs are available at commit [`a62b6a01031b18a9c609d12f0bdd1cf24fcd830a`](https://github.com/oussama-lassiri/bismuth/tree/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a). The seven original matrix blocks themselves are not present in the current checkout, so the real-input run cannot yet be replayed against later Bismuth revisions.

## Version and workload

- Harness: [`src/bin/bench_knechtli_em1.rs`](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/src/bin/bench_knechtli_em1.rs), archived at `a62b6a0`.
- Export under test: `4c86b70`, as recorded by [`KNECHTLI_BENCH.md`](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/KNECHTLI_BENCH.md).
- All 441 table entries were produced from the same 42-product reuse algorithm.
- Bismuth used its 24-worker pool. The fastest correct oneMKL mode was `outer24x1`: 24 outer workers, with each vendor call restricted to one thread.
- Bismuth additionally performed exact cancellation verification. oneMKL was tolerance-checked but did not reproduce that exact cancellation contract.
- Source and historical checkpoints `2934ee7`, `4c86b70`, and the archived evidence commit `a62b6a0` were inspected. The later `e7d156f` checkpoint remains tracked in the main progress ledger.

## Raw timing and memory

The archived summary is [`summary_nev200.json`](https://github.com/oussama-lassiri/bismuth/blob/a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/bench/knechtli_em1/results/summary_nev200.json).

| Cell | Engine | Three process medians (ms) | Median (ms) | Peak VmHWM |
|---|---|---:|---:|---:|
| n=800, one table | Bismuth CPU | 4525.449, 4600.820, 4451.242 | 4525.449 | 408.3 MiB |
| n=800, one table | oneMKL outer24x1 | 95.107, 96.866, 95.638 | 95.638 | 659.0 MiB |
| n=800, six tables | Bismuth CPU | 27144.246, 27086.680, 27015.705 | 27086.680 total / 4514.447 per table | 851.1 MiB |
| n=800, six tables | oneMKL outer24x1 | 583.147, 582.161, 582.958 | 582.958 total / 97.160 per table | 1120.9 MiB |

The raw timing ratio is 47.32x for the single table and 46.46x for the six-table batch. These are large, repeatable raw gaps, but they are **not accepted benchmark ratios** because the oneMKL rounds fail the unchanged-throttle gate and the cancellation contracts differ.

Bismuth used 250.7 MiB less peak memory for the single-table cell and 269.8 MiB less for the batch. This memory advantage does not offset the latency loss.

## Thermal gate

Package-throttle counters were recovered from the archived START/END records:

| Cell | Engine | Round counter deltas |
|---|---|---:|
| n=800, one table | Bismuth CPU | 0, 0, 0 |
| n=800, one table | oneMKL outer24x1 | +9, +20, +6 |
| n=800, six tables | Bismuth CPU | 0, 0, 0 |
| n=800, six tables | oneMKL outer24x1 | +141, +151, +119 |

Every Bismuth round passes the unchanged-counter gate. No oneMKL outer-mode n=800 round passes it. Therefore neither the 95.638 ms median nor a filtered oneMKL median is eligible under the original acceptance rule. A fresh, cooled, alternated rerun on the genuine inputs is required.

## Accuracy and cancellation

| Cell | Engine | Floor-based failures vs oneMKL | Strict no-floor `rel > 1e-12` count over 3 rounds | Maximum recorded relative error |
|---|---|---:|---:|---:|
| n=800, one table | Bismuth CPU | 0 | 0 | 6.542e-14 |
| n=800, one table | oneMKL outer24x1 | 0 | 0 | 5.558e-14 |
| n=800, six tables | Bismuth CPU | 0 | 6 (2 per run) | 3.432e-12 |
| n=800, six tables | oneMKL outer24x1 | 0 | 9 (3 per run) | 2.404e-12 |

The original batch headline used the floor-based `fails_vs_mkl=0` field. Under the stricter no-floor rule, neither engine passes the six-table cell. The batch result must not be presented as a strict-accuracy win for either implementation.

Bismuth's exact cancellation behavior remains distinct: the harness invokes the exact verifier for Bismuth. A faster replacement is unacceptable unless it preserves the same cancellation output and passes the independent accuracy checks.

## Confirmed bottleneck

At `4c86b70`, [`src/complex.rs`](https://github.com/oussama-lassiri/bismuth/blob/4c86b70/src/complex.rs) computes and folds the 42 reused products, scans every operator output for norms, invokes `verify_cancelled`, then revisits near-cancelled real or imaginary components with an exact `inverse_dot` over all `n*n` elements. The archived report records a cancelling component in every one of the 441 entries.

For n=800, this creates a large serial exact-verification tail over 640,000 elements per affected component. Host accounting corroborates that diagnosis:

- Bismuth single round 1: 27.4 s process wall time for the five measured calls, 39.0 s own CPU time, about 1.42 effective CPU cores.
- oneMKL outer round 1: 0.8 s process wall time, 10.7 s own CPU time, about 13.38 effective CPU cores.

The dominant loss is therefore not the shared 42-product multiplication stage alone. It is the exact cancellation verification path and its poor parallel utilization. This explains the shape of the gap; it does not yet fix it.

## Current candidate status

The current review line has already replaced the original serial all-pair fallback; this audit does not propose reintroducing it.

- `dc03c00e48ccb8dc95a998c1af504c7a55d511e6` distributes independent diagonal exact corrections across the caller's existing pool while preserving each cell's dot order.
- `c8affa09f0931c59bbf283390f4b3eb8439d6b02` proves a mathematically real trace only when the reverse propagator and both operator banks satisfy their adjoint identities **exactly**, then returns exact imaginary zero. A one-bit violation is covered by regression tests.
- Draft [#12](https://github.com/oussama-lassiri/bismuth/pull/12) at `38567d3621e9324a45296a5328d98fcf885c626d` further reduces projection traffic without changing output-lane K order. Its archived harness compiles unchanged against that candidate.

On the recovered substitute n=800 control—not the original seven blocks—#12 recorded 282.61 ms versus its 320.91 ms parent, with all 441 entries byte-identical. A later exact-repair profile kept all 441 repairs and measured roughly 171–177 ms for projection, 23–30 ms for trace, 1.1–1.2 ms for fold and 74–91 ms for exact verification. This is about fifteen times below the original 4525 ms Bismuth headline, but it is from a different host and substitute inputs and therefore cannot be divided by the original 95.638 ms oneMKL number.

The implementation direction is credible: it removes the confirmed serial scan pattern and retains exact-cancellation tests. It is not yet a verified Em1 fix. The original blocks are needed to establish that their exact adjoint identities select the intended real-trace path and that every one of their 441 cancellation decisions matches `4c86b70`. Even on the substitute, projection remains the largest cost and exact verification alone approaches the original oneMKL total, so a vendor-parity claim would be premature.

## n=1300 generated control

The generated no-cancellation n=1300 control recorded 251.094 ms for Bismuth and 338.376 ms for oneMKL outer24x1, both with zero strict no-floor failures. This is useful evidence that the catastrophic n=800 behavior is cancellation-path-specific. It is synthetic and is **not evidence of an Em1 fix**.

## Required next evidence

1. Recover the exact seven original matrix blocks and verify their hashes against the archived manifest.
2. Run the archived `4c86b70` binary, the last accepted binary, and each candidate in fresh alternating processes through `bench_openblas`.
3. Require unchanged package-throttle counters for every accepted round; cool and rerun rather than filtering until a convenient result appears.
4. Preserve all 441 outputs and exact cancellation decisions, and compare them against an independent high-precision reference.
5. Repair the six-table strict no-floor failures before accepting batch performance.
6. Validate the existing parallel/identity-based replacement against `4c86b70` on the genuine blocks, then reduce its projection and exact-verification costs without changing any cancellation decision.
7. Record allocation, preparation, peak memory, thread budget, and raw per-round telemetry for Bismuth and the fastest correct rival.

No claim of Em1 superiority or resolution is supported by the archived evidence.
