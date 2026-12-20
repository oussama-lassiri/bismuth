# GPU270 · Light-quark paired polynomial experiment

This is a candidate, not an installed solver. It uses Bismuth
a6025adcb013e7e336016ea53e12cea1e58495c5, GPU269's benchmark-only device layout,
and QUDA c1224c5881a3cd947952de7ebf817319b9a6af61. It changes no production
dispatch. All inputs are generated, not an ensemble supplied by a physics group.

## Run on PLEIADES

In the source tree, run `bash package.sh /path/to/output` from this directory.
It verifies the complete parent GPU269 tarball before applying the experiment to
a temporary copy. The resulting archive contains the full Bismuth sources needed;
it doesn't require an earlier job to run. The existing GPU266 QUDA build at
`$HOME/bi-rivals.iGFcScNE/quda-build`, its sources and the site's build modules
are required. Allow about 15 GiB free disk.

Extract pleiades-gpu270.tar.gz in a fresh directory, enter gpu270 and run
`bash submit.sh` once. The Windows companion automates this. Use
`bash status.sh` to check and `bash collect.sh` to verify and collect. Jobs:

1. prep: CPU partition, 16 cores, 20 min requested. Verify sources and QUDA build,
   compile clean, profiling (unused for scoring), shift, stream and combined engines,
   generate fields and bases. All variants have the same ABI. Distinct directories,
   build hashes, runtime library checks and LOADED records disambiguate them.
2. rank after successful prep: rehearse all eight methods, then both full 800-column
   paths at 16 × 8³; run negative controls. Then 48 matched full-size process visits.
3. slice-light after successful rank, regardless of which method won: 800-column
   comparison on the **first** of the two new fields at 48 × 24³.

Each GPU job requests one A100, 16 CPU cores, 96 GiB and one hour. No promise of a fit.
A failed, partial or interrupted schedule is not a result. The launch guard stops starting
processes within the last two minutes. Tuning caches are per phase, not per solver call.
Same device within the rank run; do not compare absolute times across jobs.

## Primary endpoint fixed before A100 data

Field seeds 0x526603 and 0x526604, mass −0.33, cSW 1.769. Three rounds per field,
times 8, 16, 24. Each visit uses distinct warm (t=0) and scored batches of 16.
Match per-lane hashes within block, reject repeated lanes across blocks. Rotate
and reverse order to give each arm a mean position of 4.5. No profiler in scored paths.

- GPU8 and GPU12: plain power polynomial and device layout conversion.
- **PAIR12**: same GPU12 interface, alternate 2K−I and K, with consistent correction.
- STREAM12: plain GPU12 plus packing in the search-vector kernels and one avoided copy.
- BOTH12: paired filter plus fused packing; retains the initial correction copy.
- MG/1, MG/4, MG/16: QUDA multigrid at fixed source widths. Rehearsal disables
  tuning. The full A100 test enables tuning; reject new tune entries during scores.

The timer starts with pinned [source][parity][site][24] host input and ends with host
answers in that order. Include layout work, copies, solver checks and completion.
Exclude preparation, allocation, setup, hashing and independent verification. First
delivery is printed separately, not used to select the winner. CPU FP64 verification
of the original equation for every source including warmups, threshold 1e-10.
Reject policy changes, solver errors, invalid numbers and mismatched inputs.

Divide PAIR12 time by each fixed competitor's in the same round. Take the median
of three ratios per field per competitor. **Largest** such median against the three
MG widths across two fields must be below 1 to lead, at most 0.90 to hit the target.
Always report GPU8 and GPU12 controls. No substituting BOTH12 after seeing results.

## Separate resident workload

PAIR12 vs MG/16 only. One fixed time slice t=24; three alternating paired timings
following one untimed audit per solver. Use the median paired ratio, not the fastest
call. The 200 generated orthonormal vectors per time are not Laplacian eigenvectors.

Each process uploads the 6,370,099,200-byte basis once before timing. The clock
covers all 50 tiles: create 16 sources on device, solve into device memory, gather
and project with the same FP64 complex cuBLAS VᴴX operation, and finally deliver
one 491,520,000-byte host table [time][source column][sink spin and vector][real/imag].
Setup, warmup, file writes and independent audit are outside the clock. The smaller
16 × 8³ rehearsal uses t=8 and the same 800 columns, with a full warmup before measurement.

Before scoring, a separate full audit for each backend copies all solutions to the host,
reconstructs sources independently and checks all 800 original equations (1e-10 each).
It recomputes one complex sink per source on the CPU (absolute discrepancy divided by
sum of term magnitudes, tolerance 1e-10). Scored calls check solver status and residuals;
they **do not** repeat the independent full spinor copy. Every scored table must match
both audit tables over every element: maximum per-source relative 2-norm difference
at most 1e-8, a screening threshold, not a physics guarantee. Reject nonfinite,
truncated, extended or zero-reference columns. Comparing projected tables alone
cannot establish a Dirac residual.

Extract evidence.tar.gz in a clean directory, then run `bash replay.sh` with
Python 3.9+. It checks phase hashes and replays schedules, raw timings and checks;
it cannot rerun the equations or reconstruct the table comparisons from the archive.
The large reference tables stay on the cluster. Solver success is not a release gate.
