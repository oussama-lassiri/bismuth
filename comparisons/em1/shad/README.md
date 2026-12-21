# SHAD and PAM-OS | Local Light decision

**Stop both proposals.** Neither SHAD size solved the fresh batch by the
28-application cutoff. Both projected versions used more than the allowed
12 ms per input for projection alone. Pair12 recovered all answers. A
persistent loop also lost, even with its final neighbor calculation fused
into the reductions. Keep Crest12 as a **candidate** for Light; leave
production and Charm alone. No A100, QUDA, real-ensemble or 800-source
SHAD result follows from these tests.

## Decision evidence • 17 December 2026

RTX 5080, CUDA 12, 16 logical CPUs. Base Bismuth
a6025adcb013e7e336016ea53e12cea1e58495c5 with private GPU269/270
overrides. Generated periodic 48 × 24³ field 0x526601, beta 5.8, 12
thermalization sweeps, m0 = −0.33, cSW = 1.769. Each independent trial
trained on 16 inputs at time 7, tested the same fresh 16 at time 15.
Independent training trajectories and different spaces mean the rank
comparison is not a controlled ablation. One full-size decision visit per
variant; no estimate of timing variance. The test hashes match across all
four. Smaller 16 × 8³ checks use seed 0x526600.

| Space | Setup s | Residual at 28 | Projection ms/input | Failed attempt | Pair12 recovery |
|---|---:|---:|---:|---:|---:|
| Compact 32 | 6.52 | 0.967 | 81.86 | 153.83 | 127.28 |
| Compact 64 | 7.31 | 5.498 | 107.15 | 179.16 | 127.39 |
| FP64 32, streamed | 7.59 | 0.249 | 623.50 | 695.50 | 127.25 |
| FP64 64, streamed | 9.07 | 1.529 | 1205.41 | 1277.29 | 127.18 |

Last two columns are separately timed GPU calls in ms/input. The failed
call returns no solution. Projection is **inside** it, including staging
and any stream waits. Setup excludes harvesting, which is charged to the
training call (~143–147 ms/input). The 28-application cap applies only to SHAD, not Pair12:
it is the uncapped control and took 44 applications. In compact 64,
wasting the first attempt and retrying costs **306.54 ms/input** in calls
alone, before setup, independent verification and teardown. No fallback is
a SHAD success. This is a stopping test, not a measure of how long SHAD
would need to converge if allowed to continue. Residual variability on
development runs was large; this does not prove a particular spectrum or
rule out local adaptive multigrid.

### The specified pivot

Three different fresh 16-input batches at times 7, 15, 23 on field 601.
Order rotated for Pair12, persistent and Crest12. Fused PAM-OS was a
subsequent pass over identical inputs, not interleaved. Fresh processes,
one distinct warmup each. Delivery includes layout, both transfers, solver
and GPU full equation check, not setup or external CPU checks.

| Method | ms/input median | Median paired time / Pair12 |
|---|---:|---:|
| Pair12 (shift) | 122.71 | 1.000 |
| Persistent only (pam) | 167.75 | 1.409 |
| Persistent + fused final hop (pam-os) | 159.91 | 1.299 |
| Crest12 | 114.46 | 0.931 |

The persistent grid removed in-loop host decisions but retained necessary
grid barriers. PAM-OS computes the final even-site hop inside its owning
dot-product thread, so other sites can still be fetching neighbors during
accumulation. This is not a separate network or asynchronous MPI pipeline.
Both builds reported 128 registers/thread, 0 local bytes and 33.3% theoretical
occupancy. These are not measurements of actual occupancy or proof of a
particular cause. See the separate GPU271 report for held-out validation:
9.993% less time there, just short of the strict 10% target.

## Implementation and mathematical correction

Following the distinction between residual projection and correction in
[Gaul et al.](https://arxiv.org/abs/1206.1506), write S for the even Schur
complement, A = Aee⁻¹ S, M = γ5 Aee. Then MA = AᴴM. D below denotes AU,
not the full Dirac operator. With E = Uᴴ M D and filtered inverse E⁺:

    Q = U E⁺ Uᴴ M
    P = I − A Q                 residual projector
    R = I − Q A = I − U E⁺ Dᴴ M   correction projector
    P A = A R
    P A p(A) y = P b
    x = Q b + R p(A) y

The proposal's A P and I − Q are not these operators. In particular P
annihilates AU, not generally U. With truncation, annihilation applies
only on the retained subspace. Reapply at each scaled correction; p is
Pair12's recovery polynomial. Final acceptance is on the original full
equation, never the projected residual or the approximate inner equation.

* generate.py checks every injection anchor. space.cuh harvests 8 FP32
  search-vector blocks before applications 3, 7, …, 31. extract.cuh uses
  FP64 Schur products and cuBLAS to compute WᴴW, Wᴴγ5 S W and WᴴM W.
  The CPU receives three 128² complex-double matrices (768 KiB). Storage
  of raw snapshots also costs 3.797 GiB in host RAM.
* ritz.py uses normalized Gram whitening with rank rejection, **not TSQR**.
  It can lose near-dependent directions. It solves the indefinite generalized
  Ritz pencil in §4.2, not the harmonic variant mentioned in the introduction.
  It keeps smallest |λ|, QR-orthogonalizes, and inverts the Hermitian E
  spectrally with a 10⁻⁵ relative cutoff. One mode was discarded in compact
  32; retained condition numbers ranged from 89.65 to 923.79 at full size.
  check_pencils.py independently recomputes all eight inverses by SVD.
* project.cuh uses a single ordered context stream. A rank-64 FP64 basis
  is 331776 × 12 × 64 × 16 = 4,076,863,488 bytes (**3.797 GiB**).
  U and AU together need **7.594 GiB**, on top of ~11.6 GiB solver storage.
  The full-size FP64 run therefore streams 16-column chunks from host memory;
  smaller FP64 cases are device resident. Streaming costs cannot be
  extrapolated to a resident A100. Compact mode stores both in FP32, stages
  the final 32 AU columns once per rank-64 batch into odd-solution scratch
  and restores the odd guess before reconstruction. All inner solves remain
  mixed precision. The FP64 full-size logs precede the small identity probe
  and scratch relocation (odd buffer to idle residual buffer); same equations.
* policy.rs rejects unknown masses, Charm, bad conditioning, materially
  incomplete runs, switches, missed deadlines and failed checks. One bad
  lane means recompute the whole batch. No partial output is released.
  Hardware faults abort the process, not a silent fallback. The C++ driver
  is a one-context experiment, not a public solver or concurrent service.
* probe.cuh tests P AU, R U and Q AU against known answers on the small
  GPU grid, including a zero lane and scales from 2⁻⁵⁶⁰ to 2⁵⁶⁰. Maximum
  error <8.5e−6 is an inner-precision identity check, **not** solve acceptance.
  Separate zero batches returned exact zeros. test_ritz.py covers projection
  order, reconstruction, rank loss, singular and nonfinite cases.
* The CPU checked 256 training/recovery solutions (maximum <1.70e−11)
  and 384 matched solutions including warmups (maximum <1.91e−11), all
  below 1e−10. These are evaluations, not 640 independent timing trials.
  Rejected projected iterates failed the GPU check and were never copied out.
* persistent.py makes grid-stride versions of the pinned device functions;
  pam.cuh handles launch and the polynomial; pam_loop.cuh owns the
  BiCGStab recurrence. No new production dependencies or dispatch changes.

## Reproduction

In the accompanying archive, run from its root:

    sha256sum --quiet -c SHA256SUMS
    python3 -B shad/audit.py evidence
    OPENBLAS_NUM_THREADS=1 python3 -B shad/check_pencils.py evidence
    bash shad/check.sh

The first two commands need no GPU or scientific packages. Raw logs and
pencils are under evidence; earlier partial, admission and debugging logs
are separately marked excluded (including the early odd-buffer overwrite).
Replay verifies logged data, not a fresh independent calculation of x.
The local GPU build uses Linux, CUDA with cuBLAS, g++-12, OpenMP, libcrypto.so.3,
rustc, Python 3, NumPy and SciPy (offline pencil step only); no QUDA needed.
Requires CPUs 0–15 available, ample host RAM and a free compatible GPU. Run
from a clean output directory. These commands do not call Slurm:

    src=$PWD/shad
    taskset -c 0-7 bash "$src/bootstrap.sh" pleiades-gpu271.tar.gz work
    cd work/gpu271
    bash "$src/run.sh" 8
    bash "$src/run.sh" 24
    (cd fp64 && bash "$src/run.sh" 8 && bash "$src/run.sh" 24)
    bash "$src/test_pam.sh"
    bash "$src/test_overlap.sh"
    python3 -B "$src/audit.py" .

The last command checks the recorded stop pattern; a successful candidate
or missing case requires fresh review. Floating-point reduction order changes
the extracted space. This is a local falsification kit, not a release gate.
Do not advance SHAD to the two-field or 800-source cluster stages on this result.
