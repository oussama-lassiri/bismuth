# Main audit follow-through · 14 December 2026

[Main integration](https://github.com/oussama-lassiri/bismuth/pull/5) merged at
`ebfb9938b95e6f03e7b5f2b44a2fc8a52c86226e`. Production source and the original
hardware gate match `e7d156fb1db2216328df3bae1c398fda2a09baa4`.
The original `bench_openblas` stopped before timing on this Xeon Platinum
8573C VM. It reported missing hybrid CPU topology. Read the
[audit on main](https://github.com/oussama-lassiri/bismuth/blob/ebfb9938b95e6f03e7b5f2b44a2fc8a52c86226e/comparisons/MAIN_AUDIT.md)
for the branch overlap and integration decisions.

## Correctness

The original main build passed 101 release tests. The standalone manifest passed
80 overlapping tests with intentionally absent vendor paths. The separate Rust
dependency and C ABI tests passed, with no BLAS or LAPACK in the ELF dependencies.
The combined numerical sources of #2 `d95e006820c4d4cc5be609cae363d3814c0a342e`,
#3 `54fbd4528fcec3031f43ef49d1504ea54a563485` and
#4 `8306d744297cf8fff48e3a74d5a68a17845deb43` passed 108 release tests against two
distinct Debian LP64 OpenBLAS 0.3.29 builds. The pthread copy supplied BLAS
and the serial copy supplied LAPACK. At release link, all 25 named baseline
kernels and all 27 combined kernels were present, with no vector stack operands
under the frozen gate’s scan pattern.

[The new focused refinement draft](https://github.com/oussama-lassiri/bismuth/pull/6)
copies exactly the refinement file from #1 at `5d5bbd9` onto current main.
The public solve signatures remain compatible. The 109 changed lines fit the
ticket size cap. The i9 measurements and complexity tax are still pending.
[Independent holdouts](refinement_holdout.rs) used a diagonal or lower
bidiagonal matrix, dimensions 1, 3, 17, 66 and 131, three nonzero sources
and one zero source. The generated inputs and known solutions span powers
from 2^-1060 to 2^500. Main returned success while losing at least one source
in all 90 cases. The draft passed all 90 with 4.885e-15 worst element-relative
error. It also passed six existing solver tests and four cancellation tests.

[Direct edge checks](check_edges.rs) reproduce the zeroed 1e-50 source in a
multi-source identity solve. The refinement draft solves that exact identity.
The same program gives six subnormal Dirac sources to a zero-guess residual
check. Main gave NaN in all six cases. The combined draft returned exactly
one in all six.

## Bench build and scope

Rustc 1.100.1, commit `20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`. The library
builds used the stock Cargo release settings with fat LTO and function-entry
alignment. The separate comparison harness was built with edition 2021, -O,
codegen-units=1 and llvm-args=-align-all-functions=6. It starts from the
CPU v3.1 adapter and uses [solver.py](../em1/solver.py) to add the matched-source
mode. Two engine hashes and the adapter source hash identify the binaries.

```text
178aa88aaed88610e5bc19898f414b400db8a5359131ba657b4b6fa1ba62db70  main/bench_openblas
f2736cc9425793a64b160228dd1995d5d3eaef9e156f6c137e0e0b66af478421  stack/bench_openblas
570608e3bd5d11ee1887a97d2de769c64ef6d114666ff53e9cbbb3398afd4647  matched.rs
af990e018aca2e460ad8c188b519075aec6d9550eaea8106c99d2009747b0657  openQCD-2.4.3/bench_openblas
f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5  four shared spin-zero basis columns
7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515  Em1Opn_n1
```

The openQCD runner uses the original version 2.4.3 archive and the comparison
patch in [configure.py](../em1/configure.py), with one rank per pinned CPU.
Run the four open-boundary charm sources at t=16 on CPUs 1–4 with matching
fields, csw 1.769, mass 0.15 and a tolerance of 1e-10. Run Bismuth in its
matched mode and openQCD with SAP+GCR. Charge setup, solves, projection and
exports as distinct phases. The openQCD solves are independently checked by
applying the full operator to the saved answers. This VM provides no CPU
thermal counters. The open-boundary field matches the original hash and is a
generated test field. Genuine ensemble runs and the full 16-RHS measurement
remain separate.

For the 800 table, the operator banks come from [the recovery
record](../em1/RECOVERY.md). Each forward matrix is an independent complex
standard normal draw from NumPy 2.3.5 seed 974301, scaled by 3e-7.
Generate six in sequence, each from two arrays of shape (800,800) in
serialized order. In the single case use the sixth forward matrix.
Form its gamma5 adjoint and add a seventh complex normal draw normalized
to a Frobenius ratio 1.045e-8. These matrices probe the same table shape
and near-cancellation behavior as the report while the original matrices
remain missing. The CPU v3.1 dense extended-precision oracle scores all
441 entries. SHA-256 checks the generated inputs and the equality of the
recorded Bismuth outputs. Timing uses one warmup, one measured call per process
and two reverse process orders on four pinned CPUs. Process time and high
water mark include input loading. Native-library routines run in separate
processes and report their own thread counts.

## Four-source Dirac result

| Engine | Order 0 solve seconds | Order 1 solve seconds | Peak MiB in orders 0 and 1 | Largest relative residual |
|---|---:|---:|---|---:|
| Current main, four sources together | 64.944 | 85.905 | 6489.5, 6489.5 | 1.745e-11 |
| Combined drafts, four sources together | 78.834 | 74.947 | 6003.7, 6003.5 | 1.630e-11 |
| openQCD 2.4.3 SAP+GCR, four sources successively | about 54.0 | about 46.0 | aggregate rank peak pending | 6.218e-11 |

Both Bismuth orders used 52 inner matrix-vector applications and three
restarts. The draft used 485.8–486.0 MiB less peak memory, consistent with
reusing four full spinor fields. The timing comparison with main reversed.
The openQCD results are four times the printed averages of 13.5 s and
11.5 s per source. OpenQCD led in both orders under the requested full
relative residual limit. This comparison used SAP+GCR without deflation.
The configuration read, setup and output phases are reported separately
in the [raw logs](dirac-runs.md). Small build and correctness jobs used
other CPU IDs during the first Bismuth sequence. CPU temperatures and
aggregate openQCD rank memory are unavailable on this node.

The initial MPI wrapper contained an extra shell token and exited before
measurement. The corrected launcher runs each rank with one assigned CPU
and supplies the same four source columns. Both accepted openQCD runs
exported all four solutions, which passed the full residual check.

## Generated 800 result

| Engine and schedule | Order 0 ms | Order 1 ms | Peak MiB range | Entries beyond 1e-12 per call |
|---|---:|---:|---:|---:|
| Current main | 16,904.490 | 17,888.436 | 399.8–400.0 | 0/441 |
| Combined drafts | 2,550.969 | 3,125.141 | 400.2–400.6 | 0/441 |
| Intel oneMKL 2026.2.2 GNU LP64, four inner threads | 1,194.643 | 1,122.062 | 550.2–550.4 | 1/441 |
| BLIS 2.1, four outer workers and serial BLAS | 1,927.491 | 1,945.336 | 552.4–552.5 | 1/441 |
| OpenBLAS 0.3.29 pthread, four outer workers and serial BLAS | 1,052.408 | 1,232.909 | 545.5 | 2/441 |

The four Bismuth captures share SHA-256
`cbaa4b71bb7ba04988819bb5559c9553614f225e8a3e210fc281435c7cefdf4e`.
All 441 independently checked values pass, with maximum relative error
7.49e-13. The two process samples favor the combined
drafts by 6.63× and 5.72× over main in the respective orders. This
measurement includes the exact cancellation checks. The faster vendor
schedules all fail the same entry checks in both orders. The largest
vendor absolute error among the failed entries is about 6.02e-27, at a
small output whose relative error reaches 1.70e-12. Additional vendor
schedules and verification work remain open. No original Em1 byte or
thermal match. The [earlier six-table and 1300 checks](../em1/DIGITS.md)
remain separate from the new case.

[Raw logs](table-800-runs.md) · [Sample and memory rows](table-800.csv) ·
[Per-entry errors](table-800-errors.csv) · [Input hashes](table-800-inputs.json).
The first controller’s
completed main process was retained as a preflight after its parser
failed. It took 19,009.091 ms. Both recorded orders reran the case with
the corrected parser.

```text
e3541ee2c956c64383054ba116fb6ef86bbaf40035d64e1795185029fdcf0807  Debian pthread OpenBLAS .deb
edd238e774562e37cb67e01a8698ed4d33b5ba848ca2000c4237f4df124349d1  Debian serial OpenBLAS .deb
a36ed7b3f191c4bd65f79f51c22c7305686a67c51e9441a146e8bae5bdda00df  libblis.so.4
da6a4d229212bd108929feab917e250bbed701320b84fdec47676e313c4e6152  Intel oneMKL wheel
d64d2da6303fb79f3332903ad37148c13f1c64b1f118010cdbaac06e8e680151  libmkl_rt.so.3
```

## Size-1300 deterministic control

| Process order | Main ms | Combined drafts ms | Main peak MiB | Combined peak MiB |
|---|---:|---:|---:|---:|
| Main first | 7,730.369 | 7,551.729 | 1,050.5 | 1,050.6 |
| Combined first | 6,461.332 | 6,509.238 | 1,050.5 | 1,050.5 |

All four runs on the same four CPUs produced SHA-256
`f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37`.
It matches the prior capture with all 441 entries within tolerance.
The timing lead reversed with process order. These samples establish output
preservation for this control. The [raw captures](control-1300.md) and
[prior reference scores](../em1/digit-control.csv) retain the evidence.

## Open work

- Repeat the per-cell hardware gate on the reference i9 before promoting
  numerical changes. Retest cancellation and measurement controls on the
  genuine Em1 matrices and the complete six-table batch. Compare the fastest
  vendor schedule that passes all entry checks at each size.
- Extend the same-source Dirac runs to all 16 columns and multiple genuine
  configurations. Measure openQCD deflation with setup cost amortized and
  aggregate memory collected across ranks.
- Retain sustained clock and thermal readings for native Arm and Hopper runs.
  Repeat the GPU basis, projection and full residual checks against QUDA, and
  measure the multi-node decomposition separately.
