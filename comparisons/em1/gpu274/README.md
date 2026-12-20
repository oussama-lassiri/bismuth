# GPU274 · Duet versus QUDA

Research overlay, not the production solver. The primary goal is a **time ratio ≤0.50**
(2× throughput) on **each** mass. A lead below 1.0 is a separate, weaker result.
Keep delivery and resident decisions separate. Do not mix the RTX and A100 clocks.

## What changed

For the even Schur system, K = Aee⁻¹ Deo Aoo⁻¹ Doe. Each active source is scaled
individually; after inverse diagonal scaling we solve (I−K)y=b. With z=b, y=0,
repeat the following pair:

    u = a K z + (1−a) z
    y += a z + u
    z = K u

By expansion, (I−K)(aI + aK + (1−a)I) = I−K(aK+(1−a)I). Thus in exact
arithmetic the updated defect is K u. The last K can be skipped because the
outer iteration recomputes the true defect. No assumption of Hermiticity,
orthogonality between sources or an accurate Ritz enclosure is needed for
this identity. It does NOT prove convergence, e.g. K=−0.6 expands for both
weights. In particular, do not assume convergence near a physical critical mass.

- Light (−0.33): a=2.625, cap 44 pairs; Charm (+0.15): a=1.9, cap 8.
  The final group is shortened using measured residual debt, not a hard-coded
  iteration count for a given input. See duet-src/cycle.cuh. The rates and
  margins are scheduling heuristics only. A shorter group can never accept a result.
- duet-src/duet.cuh: 16 independent sources; private spinors are [site][12 complex
  components][16 lanes][real,imag]. One aligned half2 read per complex value.
  FP32 scale per site and lane, FP32 hop/clover arithmetic and sum. Each pass reads
  opposite parity; the shifted pass also reads its own old even site before replacing
  it. One owner per output; stream ordering separates passes. Each pair folds both
  increments into one FP32 accumulator update. No extra solver-field allocation.
- duet-src/engine.sh pins the generated baseline hash and inserts the kernel and
  cycle in a separate library. GPU6 and GPU12 in DUET logs are private dispatch
  tags (Charm and Light), **not degrees**. In DUET and FLOW, mv counts K applications;
  GPU8 counts applications of the polynomial. Compare elapsed times, not raw mv.
  No pilot environment overrides are compiled into the measured library.
- FP64 defect recomputation, reconstruction and full-equation checks are unchanged.
  Any precision switch, nonfinite value, bad column or scored QUDA tune count
  change invalidates the run. There is no credit for a fallback. Controls:
  GPU8 both masses, original Flow Light, QUDA c1224c5 MG at widths 1/4/16 on
  both, plus unpreconditioned BiCGStab and GCR at all three widths on Charm.
  These are specified configurations, not the best possible QUDA tuning.

## What counts

* plan.py and challenge.py: One A100 per job. Two new generated 48×24³ gauges
  0x52662a/b (beta 5.8, 12 sweeps), cSW 1.769, antiperiodic fermion time.
  Staggered and mirrored order across fields. After miniature checks, full-size
  **unscored** QUDA primes on each field/arm (6 Light, 18 Charm) use distinct
  sources and the same per-rank tuning directory. Then three blocks at t=8,16,24:
  36 Light and 66 Charm scored visits. One process per visit with a different
  t=0 warmup batch. Verify lane hashes, shared inputs, device, loaded engine, times
  and all 16 original-equation CPU FP64 residuals ≤1e−10 on both batches.
  Rank pinned canonical input through returned output including copies, conversion
  and solver checks, not construction, warmup, hashing or external verification.
  Retain every score. For each fixed opponent and field, median the three **paired**
  time ratios; take the largest QUDA median. Report controls even if Duet loses.
* slices.py: t=24 on 0x52662a only. Resident 200-vector generated orthonormal basis,
  four spins. Device source construction, 50 batches, common FP64 cuBLAS projection,
  report return. Excludes startup, basis upload, warmup, external audit and file I/O.
  QUDA MG/16 Light and BiCGStab/16 Charm fixed from GPU269, not reselected.
  Each engine's separate audit verifies all 800 solutions independently and one
  projected entry per column. Three alternating scored pairs use internal residuals
  and compare all columns against both audit tables (relative norm ≤1e−8). Report
  median of paired ratios and every raw trial. No independent re-solve inside scores.
  This is not a thermalized production ensemble with measured Laplacian modes.

## Operation

Use the companion Windows PowerShell block. Submit once. Status and Collect are
separate actions. Five jobs: prep → rank-light → slice-light and the same prep
→ rank-charm → slice-charm. No dependency on GPU273, no cancellation of prior jobs.
Each rank runs tiny smoke and failure controls before full scoring. A failed
rank stops its own slice only. On PLEIADES from the extracted kit use
`bash status.sh`; after all five passes `bash collect.sh` verifies the phase
manifests, replays validation and writes evidence.tar.gz. Keep the matching kit.
The archive contains logs and table fingerprints, not binaries, full fields or
raw tables. Keep audit tables on cluster if further numerical review is needed.

## Research and reproduction

[Clark et al.](https://arxiv.org/abs/0911.3191) motivate high-precision defect
correction; [Loe and Morgan](https://arxiv.org/abs/1911.07065) motivate studying
polynomial roots and stability. This is a fixed Richardson product, not GMRES.
[Long et al.](https://arxiv.org/abs/2601.05816) discuss multi-RHS locality; this
GPU packet layout is a measured design choice, not a direct result of their paper.
The archived probe is from GPU272. Scaling it by .775, approximately the squared
ratio of diagonal mass factors, is a Charm search proxy, not a measured spectrum.

Repo path comparisons/em1/gpu274: package.sh takes the original pleiades-gpu273.tar.gz
and destination pleiades-gpu274.tar.gz. slurm_test.sh takes the result and uses only
a fake sbatch. test_model.py checks polynomial identities with NumPy offline.
For a local RTX screen, use workstation.sh in a separate fresh extraction with
MPICH, QUDA_BUILD, CXX, EBROOTCUDA, EXPECT_CXX and library paths configured.
It admits N=16 only locally. Use rehearse.sh on a different fresh extraction
for the cluster control flow (tiny untuned GPU smoke results are not timings).
