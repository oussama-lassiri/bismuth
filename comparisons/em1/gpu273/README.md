# GPU273 · Flow: a smaller Light solver for Bismuth

**Decision: advance Flow to the paired A100 test, not to production.** On an
RTX 5080, Flow used 24.9–28.0% less time per input than Crest12 on two new
generated fields. This is a local Wilson–clover solve result. It is not a
claim against tuned QUDA, a real ensemble, or a full physics campaign.

## Measurement, 17 December 2026

48 × 24³, m0 = −0.33, cSW = 1.769, beta 5.8, 12 thermalization sweeps,
periodic gauge and antiperiodic fermion time boundary. One RTX 5080,
CUDA 12.0 (sm_80 + PTX), 16 logical CPUs. Engine: Bismuth
a6025adcb013e7e336016ea53e12cea1e58495c5 with GPU271 benchmark overlays.
No changes to the production API, Charm path, Manager, or default solver.

| Field | Crest12, ms/input at t=8,16,24 | Flow, same order | Median paired Flow/Crest12 |
|---|---|---|---:|
| 0x52660b | 114.57, 114.53, 110.62 | 82.51, 82.38, 82.48 | 0.7202 |
| 0x52660c | 110.68, 114.67, 110.63 | 83.09, 83.03, 83.16 | 0.7508 |

Each of 12 fresh processes warms on a distinct batch then solves 16 scored
inputs. Within each pair, the two solvers get identical lane hashes for both
passes. Across blocks the inputs differ. Order reverses across fields and
alternates across rounds. Take the median of three matched time ratios on
each field, then the **larger** of the two. The pre-run goal was ≤0.90. No
discarded visits, precision switches or recovery credit. Median elapsed time from program entry
to the first returned batch
(including setup, before external verification) was 5.51/5.55 s for Crest12 and
5.02/5.06 s for Flow on the two fields. Ranked times cover pinned
canonical input through returned canonical output, including GPU layout
conversion, both transfers, and solver checks; setup, generation, hashing
and CPU validation are outside. Host not reserved; a separate CPU build
on other logical CPUs overlapped late visits. Two fields are not a population.

The independent CPU checked all 384 solutions (192 per solver including
warmups) on the original unscaled equation. Worst ‖b − Dx‖₂/‖b‖₂:
Flow 3.246e−11 or less, Crest12 1.903e−11 or less, limit 1e−10. The mixed
lane test used scales 2⁻⁷⁰…2⁷⁰, an exactly zero lane, injected NaN, then
reused the workspace and tested an all-zero batch. The CPU metric is undefined
for zero b, so the test instead requires zero output exactly. NaN returned −3.

## Why this design

GPU272's ellipse-based Cheb12 needed 60–64 filter applications where
Pair12 used 40–42 on the development field. Its 64-direction recycling
prototype missed tolerance for every candidate column and spent 335–391
ms/input on projection and related work alone. See the GPU272 notes at
../gpu272/README.md in the repo or evidence/pilot/README.md in the ZIP. Retaining a large basis was not the cheapest way to cut work.

* [Long et al.](https://arxiv.org/abs/2601.05816) discuss data reuse across
  simultaneous sources and layout effects on CPUs. Here we retain the
  existing 16-lane GPU layout, **without** mixing the 16 linear systems.
* [D’Ambra et al.](https://arxiv.org/abs/2407.09848) study parallel polynomial
  smoothers for multigrid. We test a polynomial iteration as the entire
  inner correction, not their AMG algorithm or a claim that its bounds apply.
* [Clark et al.](https://arxiv.org/abs/0911.3191) show mixed precision with
  reliable Krylov updates in lattice QCD. Here we instead recompute the
  defect in double precision between groups of fixed polynomial steps.

### Derivation and implementation

Eliminate odd sites and left-scale by the inverse even diagonal. Write
K = Aee⁻¹ Deo Aoo⁻¹ Doe. For the normalized correction equation
(I − K)y = b, let a = 2.625, B = aK + (1−a)I. Crest12 applies BiCGStab
to I − (KB)⁶, then recovers the answer with an 11-step polynomial.
Flow keeps its two factors but removes the inner Krylov recurrence:

    z = b; y = 0
    repeat p times:
        u = B z
        y += a z + u
        z = K u            # unnecessary on the final pair

Because (I − K)(aI + B) = I − KB, the exact residual after p pairs is
(KB)ᵖ b. No inverse of K, diagonalizability or normality is needed for the
identity. This is a two-weight Richardson cycle, not a new convergence
theorem. The last K can be skipped because the next check recomputes
the defect from the updated solution. The complex non-normal test checks
every prefix through 44 pairs; maximum scaled identity error <1.2e−15.

In generate.py the shifted odd-to-even kernel reads its own old even
value before writing that site. The neighbor input is a distinct odd
buffer and no other thread writes this site/lane. Accumulate in FP32
before rounding u to scaled half storage. No new field allocation.
flow.cuh runs 2p−1 K calls per correction, then adds the scaled FP32
answer to the FP64 iterate. It removes the inner dot products and
separate recovery, not the outer verification. In the scored samples
Flow made 328–332 K calls vs 476–500 for Crest12. This is **derived**
work: Flow mv counts K; for converged unswitched Crest12 here use
12 × mv + 11 × (rst − 1). One K is two parity hops. Neither count
includes outer double work. GPU12/degree=12 is a private ABI selector,
not Flow's polynomial degree. The loaded library identifies the method.

The 96-step small-field Arnoldi sample gave max |KB| ≈ 0.868, or
−log ≈ 0.142. The development trace (0x526601, t=7) with 40 pairs left
7.99e−11 before a fifth correction. We fixed a 44-pair cap before the
two new fields. Schedule p = min(44, ceil(log(r/(0.4 tol))/0.14)+3)
for worst active relative defect r. It only schedules a double check.
For example K = −0.6 gives |KB| = 1.92: convergence is not guaranteed.
The inherited stagnation guard can switch to FP32 after two corrections;
such results are rejected, as are unfinished or nonfinite solves. The
fast path uses a 1,500 K budget, at most 14 outer visits, the full
double equation check, and independent verification in the harness.

## 800 columns: separate correctness tests

* **Full geometry, local, unranked**: 0x52660b at t=24; 200 generated
  orthonormal vectors × 4 spins. The 6,370,099,200-byte basis does not
  fit alongside the solver in 16 GiB. stream.sh stages 132,710,400 bytes
  at a time for cuBLAS instead of shrinking the problem. It changes no
  solve kernel. Both methods reconstruct every source independently on
  the CPU and check each returned 4D solution before accepting a table.
  Both passed all 800 checks, without switches. The largest CPU relative
  residual was 2.987e−11 for Flow and 1.948e−11 for Crest12 (rounded up).
  For one independently recomputed complex sink per source, the largest
  absolute difference normalized by the sum of term magnitudes was 1.666e−16.
  We compared all 30,720,000 complex entries of the two tables. Maximum
  relative column difference ‖Flow − Crest‖₂/‖Crest‖₂ was 5.462e−11 at
  zero-based column 111 (limit 1e−8). Independent C++ and NumPy passes
  agreed. The ZIP includes all 800 pairs of squared norms in columns.csv.
  The comparator rejected a single wrong column, NaN and truncation in
  intentionally damaged copies of the smaller table. Across the 50 tiles,
  Flow took a median 328 inner K calls and Crest12 took 476. Do not use
  this staged correctness path as a resident timing.
* **Resident rehearsal, local, unranked**: 16 × 8³, t=8, all 800 sources.
  Fresh kit build; actual QUDA MG at widths 1, 4 and 16 for host solves;
  then Flow and MG/16 for projection. Worst independent audit residuals
  3.307e−11 and 7.556e−11 respectively. Worst relative column difference
  ≤3.892e−10 across the four reports. QUDA autotuning was disabled for
  rehearsal. The small-grid timings are not evidence of a competitive lead.

## Run or review

The local ZIP includes the implementation, tests, raw logs, both source
kits, generated-header hashes, and the original pre-run files. The
form of generate.py was cleaned up after scoring; generated clean.inc
is byte-identical. A clean local rebuild also reproduced the smoke field,
both ranked fields and the entire 6.37 GB basis byte for byte. No large
fields, tables or full spinors in the ZIP.

From the extracted ZIP on Linux:

    bash src/replay.sh
    OPENBLAS_NUM_THREADS=1 python3 src/identity.py evidence/pilot/ritz.jsonl

The first command verifies the archive manifest, checks order, all timing
records, CPU residuals, lane hashes, library selection and completion,
then runs negative controls on copies of the logs. It replays recorded
checks, not the underlying equations. The second requires NumPy.

Rebuild the local experiment (Rust, g++-12, OpenMP, CUDA, cuBLAS,
libcrypto.so.3, CPUs 0–19 available; scratch disk ≥10 GiB, host RAM
64 GiB tested). Use an idle GPU; run steps sequentially:

    src="$PWD/src"
    export EBROOTCUDA=/usr CXX=g++-12 OMP_THREAD_LIMIT=16 OMP_DYNAMIC=false
    export EXPECT_CXX=$(g++-12 -print-file-name=libstdc++.so.6)
    sha256sum --quiet -c SHA256SUMS
    taskset -c 16-19 bash "$src/local.sh" pleiades-gpu273.tar.gz new
    cd new/gpu273
    bash "$src/limits.sh"
    bash "$src/rank.sh"
    PYTHONPATH=. python3 -B "$src/audit.py" .
    bash "$src/stream.sh"
    PYTHONPATH=. python3 -B "$src/check_window.py" stream
    python3 -B "$src/columns.py" stream compute  # independent comparison with NumPy

To recreate the PLEIADES kit, from the extracted ZIP root (GNU tar):

    mkdir rebuilt
    bash src/package.sh pleiades-gpu271.tar.gz rebuilt/pleiades-gpu273.tar.gz
    cmp pleiades-gpu273.tar.gz rebuilt/pleiades-gpu273.tar.gz

The cluster tarball contains all Bismuth sources for this test. It needs
the earlier GPU266 QUDA build at the documented location, not any other
submitted job. Its README specifies all clocks and checks. The Windows
companion uses Submit/Status/Collect. Tested with local PowerShell 7
and stubbed transport/scheduler commands; no remote submission here.
For a local rehearsal with matching QUDA and MPICH, extract the tarball
in a new directory, set QUDA_BUILD, CXX and EBROOTCUDA, then in gpu273
run `bash "$src/rehearse.sh"`. This does not run the ranked A100 phase.

**Next decision:** the kit uses fresh seeds 0x52660d and 0x52660e.
Compare with Crest12 and tuned QUDA MG/1,4,16 in 30 matched visits.
Separately compare the full-size resident 800-input workflow to MG/16
on the first field. Report the ratios separately. No inferred speedup
from another card. The protocol is a screen on generated inputs. Real
gauge fields and Laplacian eigenvectors are still needed before treating
any result as representative of production physics.
