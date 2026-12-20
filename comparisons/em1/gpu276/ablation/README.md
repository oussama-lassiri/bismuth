# GPU276 Plus — Replay teacher and group length

Run **only** the Plus kit for a new campaign. It includes the seven original
GPU276 jobs, with the same solver sources, screening roster, selection rules,
held-out comparison and QUDA pin. It adds a CPU build and one independent A100
diagnostic after the original prep. No result or winner from this branch feeds
back into that campaign. This is not an 800-RHS comparison or a production field.

## Operation

- Build with `bash comparisons/em1/gpu276/ablation/package.sh /tmp/plus`.
  Save pleiades-gpu276-plus.tar.gz to Downloads and paste gpu276-plus-windows.txt
  in Windows PowerShell. Use Submit once, Status later and Collect after completion.
  Do not submit the old seven-job kit too. If the original campaign is already
  in Slurm, Plus is a **new** campaign, not an in-place upgrade.
- After prep succeeds, ab-build compiles a separate ab-bin/ against the same
  source snapshot, Eigen and Rust CPU verifier, then generates and certifies
  the two sets of modes. ab-screen depends only on ab-build. It requests one
  A100, 16 CPUs, 96 GiB and one hour. All 16 RHS on every recorded successful
  tile get an independent full FP64 CPU residual check, ≤1e−10. Warm-up uses
  spin 3; its teacher is discarded. The controls retain their original
  libraries. Probes cannot retry with Duet; nonconvergence is logged as
  REJECT and invalidates the entire corresponding arm for that mass.
- Inspect ab-results/<mass>-<spin>-probe.log for raw group logs. Run
  `python3 -B ablation/report.py` from the extracted kit after the screen,
  independent of QUDA job completion. `bash replay.sh` recomputes the original
  comparison when available and the side report if its receipt exists.
  `bash collect.sh` requires all nine jobs and includes the new raw logs,
  mode certificates, build and result hashes. A completed screen can include
  invalid arms, which do not receive ratios. Replaying checks the records;
  it does not rerun CUDA or certify the underlying machine.

## Fixed panel, predeclared contrasts

On GPU276's **tuning** field 0x526601, never either held-out field, train
at t=24; carry the identical polynomial to t=47. For each of spins 0,1,2
repeat the paired experiment with a fresh plan. Both panels use the same
layout: lanes 0–7 are the lowest eight eigenvectors of the spatial covariant
Laplacian on that slice; lanes 8–15 are the first eight of the pre-existing
random orthonormal basis. The two sets are separately orthonormal, not
jointly orthogonal. They share a stopping decision. Mixed-panel times are
not separate timings for smooth and random sources.

The Laplacian uses raw (not smeared) gauge links, periodic spatial boundaries,
diagonal 6 and negative forward link and adjoint reverse link. Lanczos on
(I−L/12)^8 with double reorthogonalization selects the largest filtered Ritz
values. Check eigenpairs on L itself (max residual ≤1e−9; orthogonality
defect ≤1e−10). These are computed low modes on a generated gauge, **not**
LapH files from Knechtli's group.

Per mass and spin: 19 paired arms, 38 solves of 16 RHS.
1. Unmodified Duet and stock GPU275 Replay.
2. BiCGStab teachers norm (largest reduced RHS norm), LapH0, LapH7 and
   random0 × spans auto, 20, 40 and 80. Auto is GPU275's 4/5-group
   heuristic bounded to [8,80]. A span is a **maximum shift count**;
   remaining polynomial length and the original residual-based need
   estimate can shorten it. Hold teacher fixed to compare spans and
   span fixed to compare teachers. Norm can pick the very same lane as
   LapH0. Do not equate auto with 80. Order is forward, reversed, rotated.
3. Separately compare GMRES-LapH0/40 with BiCGStab LapH0/40. FP64 full
   Arnoldi, two-pass classical Gram–Schmidt, QR least squares every two
   steps, harmonic Ritz roots and Leja ordering. No restart. Limit 384,
   requiring 22.78 GiB for Q at full volume in addition to the base engine;
   reserve 256 MiB headroom. The basis is freed before replay. Both teachers
   must pass an explicit one-lane preconditioned residual ≤3.1e−11.
   The probe streams full host spinors and never allocates the resident
   distillation basis. It is not a demonstration of resident GMRES fit.

## Reading the evidence

- TILE: n, mass, spin, engine, forced lane (−1 norm; −2 GMRES on 0),
  requested span (0 auto), tile (0 training, 1 transfer), input SHA-256.
  PLAN: selected lane, iterations, degree, teacher residual, train_ms,
  tile count and the 16 reduced source norms. GROUP: zero-based polynomial
  offset, shift count and all 16 relative FP64 Schur defects **after** that
  group, including the terminal refresh. Traces are buffered until the
  API returns. The FP64 defects are not full-operator residuals. VERIFY
  and RESULT give the separate full-operator check.
- Degree = 2 × BiCGStab iterations or GMRES Arnoldi steps. Duet's
  cycle.cuh already adds 2 × pairs − 1 to mv. The tag 12 selects Light,
  not a multiplier. Compare degree to Duet mv on the training panel,
  then actual K counts (shifts − groups) on transfer. The latter exclude
  teacher work and FP64 refreshes. Report refresh count separately.
- pass1_L0-3/random: medians of the worst defects in lanes 0–3 and 8–15
  on transfer at the first complete pass, NA if any stopped earlier.
  grew counts increases of the worst lane defect; inspect raw lanes for
  individual growth. The code zeros inactive corrections but recomputes
  every lane's defect. Group count and K totals are checked per solve.
- Ratios are per-spin paired medians versus Duet. first_api includes
  learning; transfer_api uses the plan without rebuilding; both_api charges
  the whole two-tile pair. API includes GPU layout and host transfers,
  not source preparation, log printing or external verification.
  transfer_inner uses the engine's Schur clock. These are exploratory
  timings: gate markers ≤0.90 and ≤0.85 apply to transfer API only, not
  the held-out GPU276 score. No claims from best-of-many arms.

## Rehearse locally

From the packaged root after the primary README's local build and environment:
```bash
bash ablation/compile.sh
ab-bin/modes 0x526600 ab-bin/modes8 | tee ab-bin/modes8.log
bash ablation/run.sh 8 3
python3 -B ablation/report.py ab-results 8 3
python3 -B ablation/test_report.py ab-results 8 3
python3 -B ablation/verify_modes.py  # optional independent dense NumPy check
```
Use a fresh output directory. 16×8³ runs cannot populate the 48×24³ report.
