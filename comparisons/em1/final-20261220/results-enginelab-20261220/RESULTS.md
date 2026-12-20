# Solver test on one A100 (`enginelab`, job 23720926), 20 December 2026

Research job, unscored. It cannot change a race verdict. Kit: `../beyond-duet2/a100-kit/enginelab/` (archive
sha256 a18f9e53…). Evidence as received: `in/enginelab-evidence.tar.gz`
(sha256 1fb967bf19f06fa24d083f50dc1f0089acc57b11d67085519cc733dea9e1fd89, equal to the checksum the cluster
printed), unpacked in `evidence/`. Its logs contain the cluster user name in paths; this file does not.

## Outcome

Neither candidate dwarfs Duet2 on the A100. Whole tile of 16 inputs, times faster than Duet2:

| Case | Duet2, ms | Comet | Duet3 | Comet + Spectrum |
|---|---|---|---|---|
| Em1-like | 324.25 | 275.40, **1.18x** | 303.29, 1.07x | 308.75, 1.05x |
| Light | 627.78 | 519.80, **1.21x** | 567.45, 1.11x | 552.76, 1.14x |
| Charm | 143.29 | 128.49, **1.12x** | 136.30, 1.05x | 161.95, 0.88x (slower) |

- Comet (the parallel thread's solver) with the race's own FP64 projection is the fastest in all three cases.
- Spectrum, Comet's INT8 projection, is a loss on the A100. With the same solver the rest of the tile goes from
  25.6 to 59.1 ms (Em1-like), 25.6 to 59.2 (Light) and 25.3 to 58.8 (Charm). The kit's `RESULT` lines compare
  it with Duet2 and so show part of Comet's gain; against Comet alone it is 12%, 6% and 26% slower. The cause
  is not isolated.
- On the local RTX 5080 Comet was 1.6 times faster in the solver and 2.1 times with Spectrum. On the A100 the
  solver gain is 1.20 / 1.22 / 1.14 and Spectrum costs time, as section 6 of `../beyond-duet2/FINDINGS.md`
  warned.

## What was run

One A100-SXM4-40GB (node gpu21002), CUDA 12.9.1, 15:14 to 15:30. All build logs are empty (no warnings).

- Stage 1: one solver step alone on a synthetic 48 x 24^3 field, 16 inputs, at two chunk settings.
- Stage 2: complete solves on the tuning field of each case (`em1-t30` and the Light and Charm tuning fields)
  through the race kit's slice program. Each run is its own process and times 4 tiles (64 inputs) 3 times each;
  the figures are medians of the 12 timings. The program recomputes all 16 answers of every timed tile and one
  projection entry per input on the CPU and stops on a failed check. Held-out fields were not used.
- Baseline `duet2` is the library built in the finished pilot folder. Its source is the raced source: the kit's
  copies of the engine files are byte-identical to the pilot folder (the job compares them and reported no
  difference) and to the sealed final kit (compared here, 11 files).
- Settings: Em1-like and Light at chunk setting z3, Charm at z6. The race's finalists were z4, z3 and z6; in
  the race's own tuning z3 and z4 differed by 0.06% on Em1-like (16.264 against 16.254 s). Each candidate ran
  at this one setting, not tuned.

Sanity gates of the kit's README: Stage 1 `base` 1.765 ms per K (pilot 1.76) and Stage 2 `duet2` solver
298.6 / 602.3 / 118.0 ms (pilot 299 / 605 / 118). Both pass, so the run is comparable.

## Stage 2 in full

Solver alone and whole tile in ms; K = operator applications; checks = 64-bit residual checks (the number of
corrections is one fewer: 4, 5 and 6 on Em1-like for Duet2, Duet3 and Comet); worst = largest full-equation
residual, recomputed on the CPU (limit 1e-10). All 21 runs clean: no fallback, no failed tile.

| Case | Engine | Solver | Tile | K | Checks | Worst residual | Solver vs Duet2 | Tile vs Duet2 |
|---|---|---|---|---|---|---|---|---|
| Em1-like | Duet2 | 298.62 | 324.25 | 144 | 5 | 5.6e-11 | | |
| | Comet | 249.75 | 275.40 | 148 | 7 | 5.1e-11 | 1.196x | 1.177x |
| | Duet3 | 277.40 | 303.29 | 145 | 6 | 5.5e-11 | 1.076x | 1.069x |
| | Comet + Spectrum | 249.64 | 308.75 | 148 | 7 | 5.1e-11 | 1.196x | 1.050x |
| Light | Duet2 | 602.26 | 627.78 | 310 to 315 | 5 to 6 | 8.6e-11 | | |
| | Comet | 494.22 | 519.80 | 318 to 320 | 8 | 6.7e-11 | 1.219x | 1.208x |
| | Duet3 | 541.85 | 567.45 | 323 to 325 | 6 | 4.8e-11 | 1.112x | 1.106x |
| | Comet + Spectrum | 493.57 | 552.76 | 318 to 320 | 8 | 6.7e-11 | 1.220x | 1.136x |
| Charm | Duet2 | 117.98 | 143.29 | 40 | 5 | 2.7e-11 | | |
| | Comet | 103.18 | 128.49 | 42 | 7 | 4.6e-11 | 1.143x | 1.115x |
| | Duet3 | 110.97 | 136.30 | 40 | 5 | 3.5e-11 | 1.063x | 1.051x |
| | Comet + Spectrum | 103.17 | 161.95 | 42 | 7 | 4.6e-11 | 1.144x | 0.885x |

Spread: on Em1-like and Charm every timing of a run is within 0.5% of its median. On Light one of the four
tiles needs fewer steps in every engine and runs up to 3% shorter (Duet2 583 ms against 602); the medians are
not affected. The differences between engines (5% to 21%) are far outside that.

Where the solver time goes (profile builds, ms per tile):

| Case | Engine | Start | Hops | Last correction | 64-bit defect | Final |
|---|---|---|---|---|---|---|
| Em1-like | Duet2 | 6.3 | 241.2 | 11.2 | 35.8 | 4.1 |
| | Duet3 | 6.3 | 208.9 | 13.5 | 44.7 | 4.1 |
| | Comet | 4.7 | 185.1 | 17.5 | 42.5 | 0.0 |
| Light | Duet2 | 6.3 | 533.0 | 14.2 | 44.6 | 4.1 |
| | Duet3 | 6.3 | 473.3 | 13.5 | 44.7 | 4.1 |
| | Comet | 4.7 | 420.0 | 20.8 | 47.7 | 0.0 |
| Charm | Duet2 | 6.0 | 64.9 | 11.3 | 32.3 | 3.6 |
| | Duet3 | 6.0 | 58.4 | 10.8 | 32.3 | 3.6 |
| | Comet | 4.6 | 40.9 | 17.6 | 40.1 | 0.0 |

Both candidates gain on the hops and give part of it back around them: Comet makes 7 or 8 checks where Duet2
makes 5 or 6, and Duet3 one more on Em1-like. The buckets are not cut at the same places in the three engines
(Comet books nothing under `final`), so across engines only two sums are compared: the hops, and everything
else in the solver. Everything else is 57.3 ms for Duet2 against 64.6 for Comet on Em1-like, 69.2 against 73.2
on Light and 53.2 against 62.3 on Charm.

## Stage 1: why the gains are small

Milliseconds per K for 16 inputs (chunk setting z3; z2 agrees within 1%):

| Step | ms per K | Against Duet2 |
|---|---|---|
| Duet2 as raced (`base`) | 1.768 | |
| Duet2 with unit time links (`tg`) | 1.716 | 3% faster |
| Lean arithmetic, the Duet3 step (`lean`) | 1.525 | 1.16x |
| Comet's 8-bit step | 1.431 | 1.24x |
| Duet2, memory traffic only (`copy`) | 0.914 | 52% of the step |
| Comet, memory traffic only | 0.543 | 38% of Comet's step |
| `packed` | 2.046 | 16% slower |

- The A100 step is about half memory traffic and half arithmetic. It is not arithmetic-bound, as section 3 of
  `FINDINGS.md` had guessed.
- The model of that section is refuted for the lean step: 62% fewer floating-point instructions give 14% less
  time. The model allowed up to 1.8 times.
- Comet's step gains more than the model allowed (1.24 against 1.1), because memory traffic does count on the
  A100.

## What is still open, and its size

The two gains act on different parts of the step: Comet lowers the traffic floor (0.914 to 0.543 ms per K),
the lean arithmetic lowers the part above it (0.854 to 0.611). A step with both had not been built when this job ran. It was built afterwards (same evening): see `../beyond-duet2/FINDINGS.md` section 10. It was timed on an A100 later that evening (job 23722526): 1.26 / 1.31 / 1.15 times Duet2 per tile, below the projection that follows. Record: `../results-combolab-20261220/RESULTS.md`.

Projection only: if the two savings add, the step would take about 1.15 to 1.19 ms per K, and Comet with that
step about 240 to 244 ms per Em1-like tile, that is about 1.3 times Duet2 (1.4 on Light, 1.2 on Charm). The
test is one more Stage 1 row on an A100: a lean 8-bit step.

Upper bound for arithmetic savings, also a projection: a Comet step whose arithmetic cost nothing (traffic
only), at Comet's own step count and with its checks unchanged, gives 160 ms per Em1-like tile, 2.0 times
Duet2 (2.4 on Light, 1.4 on Charm). On Charm the hops are already
only a third of Comet's tile; the checks and the fixed 25 ms per tile dominate there.

## Decision

- Duet2 stays the raced engine. Nothing measured here justifies replacing it without a new race.
- If a faster version is wanted, the base is Comet's solver with the FP64 projection, and Spectrum is dropped
  for the A100. Before it could race it needs a fallback (it has none: a stalled tile fails the run), its
  constants were tuned on one chain of fields and on the RTX, and it has to be timed on held-out fields.
- Duet3 as a complete engine is not worth pursuing alone (5% to 11%). Its arithmetic is worth one test inside
  Comet's step.

## Limits

- 64 distinct inputs per case, on the tuning field only. The 12 timings per run are 4 tiles timed 3 times.
- One card, one job, one lattice size. The node was shared with other jobs during the day.
- The tile times are not report times: 50 x tile is an extrapolation, and no ratio against QUDA follows from
  this job.
- Candidates were run untuned at one chunk setting each.

## Checks made here

- Archive checksum equals the one the cluster printed.
- Every figure of the cluster's `STAGE2` lines recomputed from the 21 run logs with a separate script: equal to
  the printed digits. `stage1.txt` is identical to the `STAGE1` lines of the job log.
- Each run loaded the library it was meant to (read from its `LOADED` lines); only the two Spectrum folders
  printed `PROJECTION spectrum`.
- In each of the 21 runs the largest residual the solver reported agrees with the largest one recomputed on
  the CPU, to the four digits compared.
- The job log starts with a `module` warning (`Invalid command 'update'`); the same line is in the race job
  logs and the builds succeeded.
