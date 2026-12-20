# GPU275 — learned polynomial replay for resident Wilson–clover solves

**Hold for competitive use.** This is a single-control diagnostic. It cannot
establish a win over tuned QUDA or reproduce Knechtli's workload. See
`comparisons/BASELINES.md` (included as `BASELINES.md` in the kit).
Earlier downloads with a default Submit action are superseded.

This is an isolated benchmark candidate, not a change to the default solver. It
tests the uploaded Wilson–clover testbed's BiCGStab replay idea on Bismuth's real
CUDA stencil. It does not import the Python testbed or depend on Python numerics.
The input is generated, not a physical ensemble or a set of true LapH vectors.

## Run

From the repository, run `bash comparisons/em1/gpu275/package.sh /tmp/gpu275-out`.
The packager uses the pinned **a6025ad** source export, GPU269 projection and layout,
GPU274 Duet control, and this overlay. `slurm_test.sh /path/to/pleiades-gpu275.tar.gz`
(run with bash) tests dispatch in a temporary directory with fake Slurm commands.

On PLEIADES the archive needs the same QUDA c1224c5 sm_80 build as GPU266 under
`~/bi-rivals.iGFcScNE/quda-build`, including the invert_test build metadata and
Eigen headers. The Windows launcher defaults to Hold and plain `bash submit.sh`
refuses submission. Only to reproduce this screen, select `ScreenOnly` in the
new launcher or run `bash submit.sh --screen-only` from the extracted kit.
The submitting host must reach upstream; a changed development tip, dirty
checkout or lookup error stops submission. The receipt is saved in upstream.txt.
Prep builds the two separate libraries, tests the roots, and fingerprints inputs.
Two independent one-A100 jobs depend on prep. Each does three full audits and nine
measurements. Run `bash status.sh` from the extracted directory for progress.
After both PASS, `bash collect.sh` rechecks artifacts and creates evidence.tar.gz.
Extract that archive in a fresh directory and use `bash replay.sh` without a GPU.
Offline replay validates logs, checksums and derived statistics. It does not re-solve
or check the omitted binary tables. Keep the remote audit tables for byte checks.

A local CUDA/MPICH build uses the same QUDA revision. Set QUDA_BUILD, CXX,
EXPECT_CXX (resolved libstdc++.so.6), EBROOTCUDA, LOCAL_MPICH=1, and LD_LIBRARY_PATH
including the absolute bin, QUDA lib/tests and MPI library directories. From a
fresh package: `bash build.sh local`; `bash replay-src/limits.sh`; then
`python3 -u check.py 16 screen light` and `python3 -u check.py 16 screen charm`.
An optional LOCAL_TUNE points at an existing local QUDA tune cache for the given
hardware and mass. For each mass repeat with `16 replay` instead of `16 screen`
and run `python3 -B guard_tests.py light` or `charm`. Existing run directories
are deliberately never overwritten. The limits test uses its own fault-injected
library; it cannot be selected by the normal runner.

## Computation

For the even Schur system let K = Aee⁻¹ Deo Aoo⁻¹ Doe, M = I − K.
At the first nonzero tile, choose the largest reduced source norm, form the
left-scaled RHS and run a single FP64 BiCGStab trajectory (train.cuh). This
borrows solver scratch before the first correction, reducing only the teacher's
dot products to the host. Require an explicitly recomputed relative residual
≤ 3.1e−11 in this reduced problem. Stop at 384 teacher iterations. The plan
belongs to the operator context under its mutex, never a global cache. Reset it
after warmup so training, coefficient generation and the first tile all count.

For step j with coefficients α, β, ω, roots.cpp builds the tridiagonal matrix
with diagonal 1/αⱼ + βⱼ/αⱼ₋₁ (omit the second term for j=0), subdiagonal
T[j+1,j]=−1/αⱼ and superdiagonal T[j−1,j]=−βⱼ/αⱼ₋₁. Its eigenvalues and
1/ωⱼ give the residual polynomial factors. Greedy log-distance Leja ordering
starts at largest magnitude, preserving multiplicities. Test the product at
complex arguments against the direct scalar recurrence in test_roots.cpp.
No assumption of a real spectrum, paired roots or guaranteed convergence.

Replay implements y ← y + (r + K y − y)/θ on all 16 lanes. Start at y=0,
so the first K is free. The first hop reads even sites; the second hop uses
the odd buffer and updates its own even site. Scaled half2 storage per site
and lane, FP32 hop/clover and correction arithmetic. Last shift writes the
FP32 correction for FP64 accumulation. No lane reductions between shifts.
The CUDA fragments and injection points are in replay-src; overlay.py checks
its anchors against the generated, hash-pinned baseline.

cycle.inc partitions the learned degree into roughly four groups below 80
weights and five otherwise, with spans clamped to 8–80. Shorten near tolerance
using log residual debt, preserving the cursor across group boundaries.
Recompute the unscaled FP64 Schur defect after every group, mask finished
columns, repeat the polynomial if needed. Growth above 100× the source norm,
budget exhaustion, failed training or failed final residual triggers one
fresh Duet attempt for the tile. Restore exceptional power-of-two source scales
before retrying. CUDA failures remain fatal. Any retry or precision switch
disqualifies the experiment, even if the answer is good. Zero input needs no
teacher. The final gate is the full reconstructed FP64 D, not M.

## What counts

One generated β=5.8 field, antiperiodic fermions in time, cSW=1.769, 200
orthonormal vectors per slice, one source time, 50 batches of 16. Cluster:
48×24³ at t=24, seed 0x526601; local: 32×16³ at t=16, seed 0x526622.
Do not pool devices or volumes. Compare REPLAY and DUET to QUDA BiCGStab/16
with HALF sloppy and refinement on Charm (+0.15), and two-level GCR MG/16
with SINGLE sloppy and refinement on Light (−0.33). Both use a double outer
solve. These are configurations, not the fastest possible QUDA. Tags 6 and
12 are inherited dispatch selectors, not replay degrees. For replay, mv
counts low-precision K applications, rst−1 counts completed correction groups
and LEARNED.shifts is their sum, not a throughput estimate.

Each arm's untimed audit independently checks all 800 full CPU residuals at
1e−10 and one FP64 projection element per source. Scored repeats rotate ABC,
BCA, CAB in fresh processes. Include GPU source formation, solve, FP64 cuBLAS
projection, and full host report return. Exclude common startup and warmup,
CPU checks and file I/O. No QUDA tune-cache growth during scoring. Require
each complete scored table to agree with every audit table to 1e−8 maximum
relative column norm. Never count an incomplete block. PAIRED A B means
median of three same-round time ratios A/B; ≤0.50 is half the time, not
merely 50% more throughput. Repeats measure timing variation on one field.
Any promotion needs new fields and hardware confirmation.

## Full-volume check on smaller device memory

After the default build (not the small local fixtures), `bash replay-src/transfer.sh`
streams 16 columns each at t=24, 0 and 47 for each mass. One plan persists
through all three calls per mass. The CPU reference verifies all 96 solutions.
This exercises both temporal seams and different spins without a resident basis;
it is not a projected benchmark and has no QUDA timings.
