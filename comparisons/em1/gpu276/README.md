# GPU276 — held-out A100 resident perambulators

**Question.** On one A100, with gauge/operator and basis resident, which of
the tested implementations returns a verified 800-column report sooner? Compare
two masses separately. This is a direct QUDA + cuBLAS screen, not QUDA-LapH,
QCDlib, a real ensemble or a reproduction of Knechtli's production runs.
See BASELINES.md for workload-specific evidence and limits. Do not pool GPU269
times with this campaign, or use the RTX smoke timings to make performance claims.

## Run on PLEIADES

1. Package from the source checkout with
   `bash comparisons/em1/gpu276/package.sh /tmp/gpu276-out`. From Windows,
   put pleiades-gpu276.tar.gz in Downloads and paste the corresponding
   gpu276-windows.txt block into PowerShell 5.1. Use Submit once, Status later,
   then Collect. This is a new kit, not a resubmission of GPU273 or GPU275.
2. Alternatively, in one fresh extracted gpu276 directory on the login node:
   `bash submit.sh`, then `bash status.sh`. The submission checks the live
   lattice/quda develop head against QUDA_REVISION and the clean checkout in
   ~/bi-rivals.iGFcScNE/quda. The upstream receipt includes the latest numeric
   tag when available. It uses develop for the current MRHS/MMA implementation;
   no claim that develop beats every historical release. If upstream moves,
   rebase and rehearse before repackaging. No silent downgrade or reuse of old
   libraries. Do not delete submitted/ after a partial submission.
3. Seven jobs: one CPU prep, one tuning job per mass, two confirmations per
   mass. Each GPU job requests one A100, 16 CPUs and 96 GiB. Tuning and
   Light confirmations allow two hours for cold kernels, independent CPU
   checks and restarts of each process; Charm confirmations allow one hour.
   Each confirmation depends on its mass's successful tuning, not the other
   field's result. Tune / test directories are exclusive. Failed jobs, including
   memory or time limits, invalidate the affected screen; keep the logs.
4. Only after all phases PASS: `bash collect.sh`. It validates original files,
   receipts and phase hashes, recomputes selection and scores, and emits
   evidence.tar.gz plus its SHA-256. Extract in an empty directory and run
   `bash replay.sh` (Bash, GNU coreutils, Python 3, no GPU). Binary builds,
   gauges, basis and large tables are not packed. Replay verifies recorded
   checks, not the underlying arithmetic. Audit tables remain on the cluster;
   scored tables are compared and hashed before deletion.

Prep builds a private Release sm_80 QUDA and invert_test from the pinned
Git object and the original CCCL, Eigen and CPM downloads in
~/bi-rivals.iGFcScNE. The kit supplies Bismuth a6025ad plus the GPU269, Duet
and Replay overlays. Build settings, resolved libraries and hashes, inputs,
raw logs, GPU status and parameter dumps remain in the evidence. The working
tree and the cluster's previous builds are not modified.

## Frozen experiment

- See roster.py for the exact 43 arm/mass entries, not a Cartesian product.
  Charm (+0.15): 20 QUDA settings including non-MG BiCGStab and GCR at
  widths 4/8/16, HALF and SINGLE sloppy/refinement, alternative 8/12/18
  reconstructions, longer GCR restart and MG. Light (−0.33): 17 QUDA settings
  including HALF BiCGStab/16, MG widths 4/8/16, 24/32 vectors, two or three
  levels, smoothing, restart, coarse tolerance, reconstruction, preconditioner
  precision and coarse/transfer MMA and MRHS collapse variants. All use FP64
  outer accuracy, reliable_delta 0.1 and clover coefficient c_sw=1.769.
  MMA flags enable paths, not proof of actual tensor instruction utilization.
- The [public J250 example](https://github.com/cosmon-collaboration/quda_laph/blob/e74c74b776126237c37c7fe70879b0552ea61114/aux/input_perambulators_J250.xml#L86-L119)
  inspired the 24/0/8/0.1 restart/pre/post/coarse profile; this is not its
  ensemble, coarse eigensolver, TRLM deflation or application. MG uses SINGLE
  sloppy; the HALF-sloppy MG setup probe failed a precision check on this
  build. HALF and SINGLE MG preconditioners are tested. Width one lost the
  earlier batched comparison and is not part of this bounded search. Width
  eight and compact blocks limit the three-level footprint; fit at full
  scale and runtime need confirmation on hardware.
- Bismuth: GPU8 control, Duet and learned Replay. GPU6 (Charm) and
  GPU12 (Light) are dispatch tags, not degrees for Duet or Replay.
  All use 16 RHS tiles. Replay starts fresh after warmup and pays for the
  teacher once per report. No charging repeated requests as solver gains.
- Generated 48 × 24³ gauges (beta 5.8, 12 sweeps), anti-periodic temporal
  fermion seam, t0=24. Identical generated orthonormal 200-vector basis, not
  physical LapH modes. Training gauge 0x526601; held-out 0x527611 and
  0x527612. Only the gauge varies; the basis and source time are fixed.
- On the training gauge, warm four tiles then time tiles 0/13/26/39 three
  times with full CPU checks outside each timing. Rank by 12.5 times the
  median four-tile sum after subtracting the first teacher cost, plus that
  cost once. This proxy excludes the common final download. It cannot
  guarantee the global optimum. Freeze the fastest Bismuth, two fastest QUDA
  profiles, plus GPU269's incumbent and HALF BiCGStab/16 on Charm; duplicate
  selections count once. Each held-out phase reconstructs the choice from all
  tuning logs before proceeding. No reselection after seeing held-out times.
- Each finalist gets an independent, untimed full audit per field before
  three measured rounds in rotating order (reversed on field two). Separate
  processes; per-job QUDA cache. One warm tile per measured A100 process.
  Setup (including MG construction), MG construction and warmup are logged;
  do not sum overlapping timers. The primary clock
  includes source construction, solves, projection, synchronization and one
  full FP64 report download (491,520,000 bytes), not process start, operator
  upload, file I/O or external checking. This is not cold-start time.
- CPU full-operator relative residual ≤1e−10 for every audit input; one
  independently accumulated sink dot per input, scaled error ≤1e−10.
  The QUDA dump reflects the initial host MatQuda check. RESIDENT records
  the device I/O settings subsequently used by the solver.
  Every scored tile requires solver residual checks, no Bismuth fallback,
  and no growth of the QUDA tuning cache. Scored executions do not copy out
  full spinors for a second CPU solve check. Instead, compare all 800 projected
  columns to each audited reference (maximum relative column error ≤1e−8).
  Never infer a full spinor residual from a projected table.
- Score Bismuth seconds / QUDA seconds within round, then median separately
  for each field and finalist. Report raw times, ranges, and the **largest**
  paired median. Below 1 wins this screen; at most 0.50 means at least 50%
  less elapsed time throughout by that criterion. Three rounds and two
  generated fields are not a production confidence interval.

## Local verification

From the repository, run `bash comparisons/em1/gpu276/slurm_test.sh /path/to/pleiades-gpu276.tar.gz`
for isolated fake dispatch. For CUDA smoke use a fresh extraction, the same
QUDA source and settings, QUDA_BUILD, CXX, EXPECT_CXX, EBROOTCUDA, LOCAL_MPICH=1
and LD_LIBRARY_PATH including absolute bin, QUDA lib/tests and MPI directories.

```bash
set -eu
bash build.sh local
for mass in light charm; do
    for i in 0 1 2; do python3 -Bu experiment.py smoke "$mass" "$i"; done
    python3 -B experiment.py read-smoke "$mass" report
done
python3 -B tests.py
```

To compare effective settings against the eight original GPU269 incumbent logs,
run `GPU269_EVIDENCE=/path/to/gpu269-evidence.tar.gz python3 -B tests.py`.
This optional regression test checks the archived SHA-256 before reading the
dumps. It does not import historical times into GPU276.

Local 16 × 8³ uses different seeds, all 800 columns, tuning disabled and
in-process priming for QUDA (disabled caches do not reload). No A100 score
is issued. Local outputs cannot populate an A100 directory.
