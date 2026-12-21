# GPU269 — three separate questions

Experimental PLEIADES bundle, not a production patch. It tests earlier GPU266 conclusions,
not the management service or CPU tuning. Source: Bismuth a6025adcb013e7e336016ea53e12cea1e58495c5
plus the explicit experimental changes here. QUDA c1224c5881a3cd947952de7ebf817319b9a6af61.
The package includes the solver source and GPU266 comparison helpers, not QUDA, external
libraries, or research data. All inputs are generated. No comparison to production QCD is implied.

## Running

Build the archive from this checkout with `bash package.sh /path/to/output` inside this directory.
On PLEIADES extract it under a new directory and run `bash submit.sh` inside gpu269.
It uses the same account, modules and existing QUDA build at
`$HOME/bi-rivals.iGFcScNE/quda-build` as GPU266. Allow about 15 GiB of free disk.
No dependency on existing Bismuth binaries or GPU266 output. Five jobs:

1. **prep**: CPU partition, 16 cores, 20 minutes requested. Check source and build identity,
   build the clean and profiled binaries, generate both full-size fields, a small field, and
   the 200-vector bases. Hash the resulting programs, field files, bases and QUDA inputs.
2. **profile** after prep: small 19-visit smoke test, both small 800-input rehearsals,
   offline validator tests, then 12 full-size instrumented visits. No scores from this job.
3. **rank** after profile: 114 fresh processes. No profiler in the scored binary.
4. **slice-charm** and **slice-light** each after rank. They may run on different GPUs;
   never use one job's time as another job's denominator.

Each GPU allocation requests one A100, 16 CPU cores, 96 GiB and 60 minutes. Dependencies
require successful exit, not a speed win. A failure, interrupted process, insufficient
time or incomplete schedule is not a result. The launch guard stops starting visits
within the final two minutes if the scheduler supplied an end time. No promise of a fit.
Each phase has private outputs and a QUDA tuning directory. Do not mix partial runs.
Check `bash status.sh`; only after all five passes use `bash collect.sh`. The latter
rechecks phase manifests and replays the logs before writing evidence.tar.gz.
Extract that archive to an empty directory; run `bash replay.sh` with Python 3.9+.
Replay checks the raw logs, sample records, schedules and ratios; it cannot re-solve
or recompute table differences without the original data. Phase hashes include nested
tuning files. Binary inputs, executables, and large tables are not shipped as log evidence.
Two audit tables per slice job remain on the cluster. Keep the kit and archive hashes.

## 1. Does standard-layout delivery improve?

Same 48 × 24³ periodic gauge inputs, time boundary convention, cSW 1.769, masses
+0.15 (Charm) and −0.33 (Light) as GPU266. Two generated fields 0x526601 and 0x526602,
three blocks (times 8, 16 and 24), 16 source spinors per block. A distinct warmup uses
time 0. Match the 16 source fingerprints across arms; reject reuse across batches.
The common clock begins with pinned host inputs in [source][parity][site][24] order
and ends with complete host outputs in the same order. Charge copies, layout changes,
solver checks, and synchronization. Exclude initialization, source creation, hashing and
the extra CPU check. Report first-use time from program entry separately (shared tuning
directory means not every visit is cold). No changing the winner based on setup time.

- CPU8: GPU solve, old parallel **CPU layout conversion**, same experimental library.
- GPU8: primary. One upload and download. Padded rectangular shared-memory tiles,
  adapted from [NVIDIA's transpose technique](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/).
  Reuse the solver pool only before and after the solve. The small test checks every
  slot and the inverse. The CPU check rejects a lane swap and injected NaN.
- FOLD8: exploratory Charm. Combine input conversion with the per-source magnitude
  check; emit canonical output when reading the solution for its final equation check.
  Output uses two half-fields after the first scratch half-field in a four-half-field
  pool. No credit for falling back to plain unpack or switching precision policy.
- Light GPU6 and GPU12: exploratory alternatives to GPU8. Change both the operator
  length and matching correction polynomial. No relaxed stopping rule.
- QUDA: MG, BiCGStab, GCR at widths 1/4/16 on Charm; MG at 1/4/16 on Light.
  All 16 lanes must return finite passing residuals. Reject new tuning entries during
  scored calls. QUDA's native host arrangement already matches the standard layout.

For every field and fixed rival take the median of three paired candidate/rival
delivery ratios. Report the **largest** of these medians. Below 1 is a lead, at most
0.90 meets the 10% time-reduction goal. Compare to CPU8 separately. GPU8 remains
primary regardless of other outcomes. Every delivery including warmup gets independent
full-equation CPU FP64 checks on all 16 sources, each at most 1e-10. No production
default changes or promotion on the strength of this screen.

## 2. Where does Light spend time?

See prepare.py (unique source anchors), fold.py, device.cu and trace.cuh.
Profiled runs use distinct P inputs on the first field. PROFILE prints mass, method,
block, inner application count, restart count and nine event durations in ms/input:
operator polynomial, two dot/norm stages, search-vector updates, combined update and
reduction including its wait, correction polynomial, upload, device pack, device unpack,
download. Raw parts are ms per 16. Event intervals are diagnostic, not a decomposition
of every host cost. Do not add them to the enclosing solver or delivery clocks.
The clean comparison does not pay event-recording overhead.

## 3. Do 800 sources finish sooner with data already resident?

The two fixed comparisons are GPU8 vs BiCGStab/16 (Charm) and GPU8 vs MG/16 (Light).
One generated field 0x526601, t=24, 200 generated orthonormal vectors per time,
four spins. Not measured Laplacian eigenvectors. Same source and sink basis on each
side. Compare three alternating pairs of complete calls on this one slice, not 800
independent timing samples. Report all paired ratios and their median.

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
