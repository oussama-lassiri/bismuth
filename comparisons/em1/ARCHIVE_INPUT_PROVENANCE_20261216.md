# Knechtli Em1 archive and input provenance, 16 December 2026

## Result

The archived benchmark driver is `src/bin/bench_knechtli_em1.rs` at
`a62b6a01031b18a9c609d12f0bdd1cf24fcd830a`.  The archive is usable for
reconstructing the benchmark contract, but it does not contain or authenticate
the original Stage 3 scientific matrices.  Generated inputs must not be used
to claim an Em1 result.

## Commit identity

GitHub comparisons establish the ancestry exactly:

- `2934ee75e57a826ca81c13738778ff6cd2f94c19` is the merge base of
  `4c86b70c92ce08159545c24aeec1f1d946e952dd`; the latter is 45 commits ahead.
- `e7d156fb1db2216328df3bae1c398fda2a09baa4` is one documentation-only commit
  ahead of `4c86b70c92ce08159545c24aeec1f1d946e952dd`.
- `a62b6a01031b18a9c609d12f0bdd1cf24fcd830a` is two commits ahead of
  `e7d156fb1db2216328df3bae1c398fda2a09baa4`.  Those two commits add the
  Knechtli report, harness, runner, result logs and council record; the compare
  contains no production-library source path.

Consequently, the harness archive is consistent with the production code at
`4c86b70`, plus later documentation and benchmark-only files.  It is not a
different production implementation.

## Exact original Stage 3 input contract

The complete supplied input set is 21 files:

1. Six forward complex-FP64 matrices, `F_b0.bin` through `F_b5.bin`, for
   sinks `t=19..24` from source `t=16`.
2. One independently solved reverse complex-FP64 matrix,
   `R_single.bin`, for `t=16` from source `t=24`.
3. Fourteen operator files: `ops_t{16,19,20,21,22,23,24}_diag.bin` and
   `ops_t{16,19,20,21,22,23,24}_h.bin`.

Every supplied matrix is an 800 by 800 column-major little-endian complex-FP64
block and is exactly 10,240,000 bytes.  The archived layout can alternatively
be recovered from complete `tau_per_charm_nev200_t16.bin` and
`tau_per_charm_nev200_t24.bin` files, each containing 48 such blocks in archive
time order.

The remaining seven staged matrices are deterministic derivatives, not
additional supplied science inputs:

- `F_single.bin` is byte-identical to `F_b5.bin` (the forward `t=24` block).
- `R_b0.bin` through `R_b5.bin` are reconstructed using the archive's exact
  gamma-five Hermiticity transform, including signed-zero bit handling.

The independent `R_single.bin` must not be replaced by a reconstructed
reverse.  That would erase the cancellation/solver check the benchmark is
supposed to preserve.

## What the archive authenticates

`bench/knechtli_em1/results/inputs.sha256` records only the two gauge
configurations and the openQCD 2.4.3 source tarball.  It does not record any of
the seven supplied matrices or fourteen operator files.  The archive README
also states that the approximately 3.6 GB `data/` directory and the gauge files
were excluded from Git.

Therefore the following evidence is still required on the authorized system:

- an independently supplied SHA-256 manifest covering all 21 supplied files;
- configuration, operator-definition, solver-setting and ensemble provenance;
- the original seven matrices and fourteen operators, or the two complete tau
  files plus the operators;
- two independent matched Bismuth/oneMKL replays with the same files, CPU and
  thread budget, including the 441-entry single table and six-table batch;
- accuracy, cancellation, memory, temperature and clock records.

No synthetic or reconstructed-only run closes this gap.
