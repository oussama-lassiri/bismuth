# GPU272 — Cheb12, recycling and reverse propagators

**Local decision, 17 Dec 2026: don't promote either solver.** Crest12 remains
the fastest control on these inputs. The reverse-block shortcut works for
matching contexts; it is not an acceleration of a fresh solve. This is a
standalone benchmark overlay, not a production solver or a new release. No
changes to Charm, dispatch, solver ABI, validation seeds or cluster jobs.

## Light, 48 × 24³: paired inputs, not an A100 comparison

RTX 5080, CUDA 12, 16 logical CPUs. Base a6025adcb013e7e336016ea53e12cea1e58495c5
plus GPU271's private benchmark sources. Generated periodic gauge 0x526601,
beta 5.8, 12 sweeps, antiperiodic fermion time boundary, m0 = −0.33, cSW = 1.769.
Each method sees identical 16-column input hashes at t=7,15,23. Each process
warms up on distinct sources, then times canonical pinned host input through
returned canonical host output, including device rearrangement. Construction
and CPU verification are separate. Three observations on **one field**;
not three independent gauge fields. No production ensemble or QUDA measurement.

| Method (log label) | Filter applications, chronological | Median ms/input | Worst independently checked relative residual |
|---|---|---:|---:|
| Pair12 (shift) | 42, 40, 42 | 123.12 | 1.61e−11 |
| Cheb12 alternating extremes (leja) | 60, 62, 64 | 171.35 | 1.66e−11 |
| Cheb12 three-term (three) | 62, 66, 64 | 640.63 | 2.00e−11 |
| Crest12 (crest) | 36, 38, 38 | 114.74 | 1.48e−11 |

Gate 1 required at least 15% fewer applications AND 10% less time than
Pair12, no switches, CPU residuals ≤1e−10. Both Cheb12 forms lost on all
three inputs. Median paired work ratio 1.524 for both, delivery ratios
1.394 and 5.081. The latter is specific to this implementation with extra
FP32 state. It is not a statement that all three-term recurrences cost 5×.

### Why the proposed math did not guarantee speed

* The draft ellipse excluded 58/96 small-grid estimates. fit_ellipse.py uses
  GPU270's real Arnoldi probe on 0x526600 only and fits a real-centered
  axis-aligned ellipse by minimizing −log of the product of inverse axes.
  c=.359860389, a=.604045999, b=.458350704, f=.393428774. These points are
  **not** a certified enclosure of the full operator. A normalized Chebyshev
  polynomial is a candidate, not an unconditional minimax or matrix-norm
  contraction guarantee. See [Fischer & Freund](https://ntrs.nasa.gov/citations/19890003829).
* cheb.py generates paired residual/recovery kernels from the immutable
  export. For each step z'=(αK+β)z+γz_old, y'=αx+(αK+β)y+γy_old.
  Check x−(I−K)y=z at every prefix and match normalized T12 including K=1
  without division by zero. The recovery uses an initialized term and 11
  hops, not a twelfth solve. “leja” is the plan's alternating extremes,
  not a greedy Leja search. Peak sampled prefix magnitudes: 3.965 vs .940.
* Cheb12's slope at 1 rose from 18 to 23.764. Its worst sampled |Q| improved
  from .489 to .407, but median |Q| deteriorated from .022 to .355. That
  suggests a tradeoff, not proof of cause. Score actual full-equation work,
  not the slope. The earlier SHAD prototype already used γ5 Aee and
  projected inside the iteration; it wasn't a plain γ5 RHS-only control.

## Recycling falsification (Pair12 as specified after Gate 1)

The first cycle builds a 160-column search space in ten 16-column steps.
small.hpp solves the harmonic pencil Hbarᴴ Hbar g = θ Htopᴴ g using double
complex LAPACK and reorthogonalizes coefficient vectors. Save U=VG for the
64 smallest finite independent directions. Even a failed first batch is
allowed to **train**, never to supply an answer. Before batch two, explicitly
recompute A_Q U in four blocks, where A_Q=I−Q(K), factor as C R, and
reuse on the third batch. No mixing across operators. For Y solve the
projected least-squares problem, then use VY + U R⁺(CᴴB − B_m Y), with
B_m=Cᴴ A_Q V, and apply Pair12 recovery. See
[Parks, Soodhalter & Szyld](https://arxiv.org/abs/1604.01713) for block recycling.

* blocks.cuh: two orthogonalization passes, FP32 cuBLAS complex multiply,
  double Gram accumulation for thin factors and refresh. Gram eigensolves
  mask singular directions below 1e−7 relative Frobenius scale, keeping
  every RHS in the least-squares problem. R⁺ truncates at 1e−6 relative
  singular value; R R⁺ restricts projections to retained directions.
  Recheck the effective Frobenius defect below 1e−6. Measured 1.60e−7.
* storage.cuh: scaled half U and V, float C. Ten packed V blocks borrow five
  idle solver slots; the next vector is live scratch. U+C require an extra
  2.85 GiB. Restore the borrowed odd guess before full reconstruction.
  FP32 U/V is an optional small-grid control. The proposal's 1.80 GiB
  catch-all cannot cover full FP64 input and output alone (3.797 GiB).
* gcro.py limits solves to two cycles, checks the reduced residual after
  16 applications and caps at 20. Final acceptance requires the full FP64
  equation and independent CPU check for **every** column. On failure,
  bench_openblas.cpp explicitly retrieves rejected device solutions for
  CPU audit outside the clock, then restarts Pair12. No fallback credit.

| t | Retained | Candidate worst, CPU | Recovered worst, CPU | Projection etc., ms/input |
|---|---:|---:|---:|---:|
| 7 | 0 | 1.673e−7 | 1.23e−11 | 335.35 |
| 15 | 64 | 1.445e−7 | 9.57e−12 | 390.22 |
| 23 | 64 | 1.469e−7 | 1.38e−11 | 390.88 |

All 48 candidate columns missed 1e−10 at 20; all 48 recoveries passed.
Gate 2 required ≤16 applications and ≤6 ms/input projection work on
both later batches. The grouped clock includes orthogonalization, small
solves, copies and synchronization, not just GEMM. Setup was 248 ms on
batch one, refresh 1,191 ms on batch two. The two ten-step cycles alone
make 2 × 2 × (1+…+10) = 220 prior-block removals. Each reads a 486 MiB
expanded block for the dot and again for the update: ~224 GB of logical
reads just for those two operands, not 14 GB total or a hardware counter.
Per-batch K counts are 12 × mv + 11 × corrections + 48 on refresh only,
excluding separate outer FP64 checks. No iteration estimate beyond cap.

**Stop before retuning or cluster validation.** |θ65|=1.03803 belongs to
the filtered problem. Even A_Q=0.9 has twelve possible complex preimages
under Pair12. It does not imply a remaining K edge of .85. A future retune
needs direct evidence on the projected operator. Neither the 26-step
trigger nor an A100 2× result can be inferred from a failed 20-step test.
The adaptive 50-batch solver, its logging overlap and validation on
0x526603/604 were not activated. No solver changes went through the release gate.

## Reusable result: reverse propagation

reverse.rs returns γ5 τᴴ γ5 in spin-major, column-major order, only for
swapped endpoints and matching vector count, context digest and finite
mass bits. Caller must authenticate the forward table and bind its gauge,
action, boundary conditions, basis and layout to that context. This is
not an identity for arbitrary projected reports or different masses.

bench_openblas_reverse.cpp ran two independent Crest12 slices (starts
7 and 8, 16 × 8³, 0x526600, 200 generated orthonormal vectors resident,
50 groups of 16 per start). All 1,600 spinors passed the CPU full equation
(worst 1.88e−11). A separate CPU dot checked one projection per column.
Both entire 800 × 800 cross-blocks were compared column by column against
the transformed opposite block: worst relative differences 2.03e−10
and 2.33e−10 vs 1e−8 allowed. This **only** avoids an extra solve when
the required reverse block is already implied by a validated forward
block. It cannot supply every sink for a different source time. This
helper is optional, not silently enabled in a public API.

## Reproduce

From the extracted evidence bundle root (Linux):

    sha256sum --quiet -c SHA256SUMS
    PYTHONPATH=evidence python3 -B src/audit.py evidence
    python3 -B src/fit_ellipse.py
    rustc --edition 2021 -O src/reverse.rs -o bench_openblas_conjugate
    (cd evidence && ../bench_openblas_conjugate "$(sed -n 's/^REVERSE start=7 .*context=//p' conjugate.log)")

First two commands require only coreutils and Python 3; fitting uses NumPy
and SciPy (tested 1.26.4 / 1.11.4). The fifth command checks the archived
binary blocks, not GPU speed. The ZIP includes the matching GPU271 base
archive, separate local logs, audit helpers, probe source, input hashes
and both binary blocks. It does not contain all 1,600 full spinors.

To rebuild, use Bash with Rust, g++-12, OpenMP, CUDA (nvcc including sm_80
PTX, cuBLAS), system libcrypto.so.3 and liblapack.so.3. Tested on Linux
with CPUs 0–15 available and an otherwise idle 16 GiB 5080. Use a fresh
work path, and run sequentially. No Slurm commands required.

    export EBROOTCUDA=/usr CXX=g++-12 OPENBLAS_NUM_THREADS=1
    src="$PWD/src"
    taskset -c 4-7 bash "$src/bootstrap.sh" pleiades-gpu271.tar.gz work
    cd work/gpu271
    bash "$src/run.sh"
    taskset -c 4-7 bash "$src/block.sh" shift fp32
    bash "$src/fp32.sh"

The last two commands are the optional FP32 U/V storage check (small
grid only). That also needed recovery on all three batches. CPU setup
and Krylov timing can vary. The clean rebuild reproduced the probe,
fields, basis and generated kernels byte for byte and independently
repeated the failed block test and successful reverse audit. Evidence
includes earlier debugging runs (out-of-range smoke time fixed, one
allocation failure with overlapping workloads, two failed orthogonality
checks before changing cross-block accumulation to FP64). They do not
count as scored visits. The released scripts serialize those stages.
