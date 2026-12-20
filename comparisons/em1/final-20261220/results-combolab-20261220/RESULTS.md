# Combined solver step on one A100 (`combolab`, job 23722526), 20 December 2026

Research job, unscored. It cannot change a race verdict. Kit: `../beyond-duet2/a100-kit/combolab/` (archive
sha256 54c9a383…). Evidence as received: `in/combolab-evidence.tar.gz`
(sha256 2cdd80be41a4988c9a5c3269e950d439140aac113a4c8d34939c32d6f48c8c4b, equal to the checksum the collect
step verified), unpacked in `evidence/`. Its 18 run logs contain the cluster user name in paths; this file
and the job log do not.

## Outcome

The combined step is a real gain and a smaller one than projected. Whole tile of 16 inputs, all three solvers
in this one job:

| Case | Duet2, ms | Comet | Combined | Combined against Comet | Estimate written before the run |
|---|---|---|---|---|---|
| Em1-like | 324.26 | 275.11, 1.18x | 258.03, **1.26x** | 1.066x | about 1.3x (240 to 255 ms) |
| Light | 630.69 | 521.04, 1.21x | 481.26, **1.31x** | 1.083x | about 1.4x |
| Charm | 143.25 | 128.35, 1.12x | 124.36, **1.15x** | 1.032x | about 1.2x |

- Comet's solver with the combined step is the fastest solver measured on the A100 so far in all three cases.
- All three results are below the estimate. Em1-like at 258.0 ms is outside the 240 to 255 ms window.
- Against Comet the rule set a band: a tile within 3% counts as no gain. Em1-like (6.2% less time) and Light
  (7.6%) are clear of it. Charm clears it by 0.14 ms: 124.36 ms against a line at 124.50 ms (3.1% less
  time). It counts as a gain and the 12 timings of the two runs do not overlap (124.31 to 124.67 ms against
  128.29 to 128.62), but it is small.
- The step itself landed at the pessimistic end of the three scenarios of `../beyond-duet2/FINDINGS.md`
  section 10: 1.31 ms per K, where "the two savings add" would have given 1.15 to 1.19.
- It does not dwarf Duet2. Duet2 stays the raced engine.

## What was run

One A100-SXM4-40GB (node gpu21004), CUDA 12.9.1, started 19:54. All six build logs are empty, so the combined
step compiles with the cluster's compiler without a warning; that was the one point not verified beforehand.

- Stage 1: one solver step alone on a synthetic 48 x 24^3 field, 16 inputs, at two chunk settings.
- Stage 2: complete solves on the tuning field of each case (`em1-t30`; `0x526601` for Light and Charm) through
  the race kit's slice program. Each run is its own process and times 4 tiles (64 inputs) 3 times each; the
  figures are medians of the 12 timings. The program recomputes all 16 answers of every timed tile and one
  projection entry per input on the CPU and stops on a failed check. Held-out fields were not used.
- Three solvers per case: `duet2` (the library built in the finished pilot folder, as in job 23720926),
  `comet` (unchanged) and `combined` (Comet's solver with `lean8/lean8.cuh` as its step). All use the race's
  FP64 projection. The job compares the kit's copies of the race sources with that folder and reported no
  difference.
- Settings as in job 23720926: Em1-like and Light at chunk setting z3, Charm at z6. Nothing was tuned.

## Comparable with job 23720926

The rule asked for these to agree within 2% before anything else is read. All do.

| Quantity | Job 23720926 | This job | Difference |
|---|---|---|---|
| Stage 1 Duet2 step, ms per K (z2, z3) | 1.765, 1.768 | 1.768, 1.779 | 0.2%, 0.6% |
| Stage 1 Comet step | 1.424, 1.431 | 1.437, 1.444 | 0.9%, 0.9% |
| Stage 1 Comet, memory traffic only | 0.540, 0.543 | 0.540, 0.543 | under 0.1% |
| Stage 2 Duet2 solver, ms (Em1-like, Light, Charm) | 298.6, 602.3, 118.0 | 298.7, 605.1, 118.0 | 0.0%, 0.5%, 0.0% |
| Stage 2 Duet2 tile | 324.3, 627.8, 143.3 | 324.3, 630.7, 143.3 | 0.0%, 0.5%, 0.0% |
| Stage 2 Comet solver | 249.8, 494.2, 103.2 | 249.6, 495.3, 103.1 | 0.1%, 0.2%, 0.1% |
| Stage 2 Comet tile | 275.4, 519.8, 128.5 | 275.1, 521.0, 128.4 | 0.1%, 0.2%, 0.1% |

All comparisons below are inside this job.

## Stage 2 in full

Solver alone and whole tile in ms; K = operator applications; checks = 64-bit residual checks; worst = largest
full-equation residual, recomputed on the CPU (limit 1e-10). All 18 runs clean: no fallback, no failed tile.

| Case | Engine | Solver | Tile | K | Checks | Worst residual | Solver vs Duet2 | Tile vs Duet2 | Tile vs Comet |
|---|---|---|---|---|---|---|---|---|---|
| Em1-like | Duet2 | 298.70 | 324.26 | 144 | 5 | 5.6e-11 | | | |
| | Comet | 249.60 | 275.11 | 148 | 7 | 5.1e-11 | 1.197x | 1.179x | |
| | Combined | 232.27 | 258.03 | 148 | 7 | 5.1e-11 | 1.286x | 1.257x | 1.066x |
| Light | Duet2 | 605.08 | 630.69 | 310 to 315 | 5 to 6 | 8.6e-11 | | | |
| | Comet | 495.34 | 521.04 | 318 to 320 | 8 | 6.7e-11 | 1.222x | 1.210x | |
| | Combined | 455.66 | 481.26 | 318 to 322 | 8 | 6.6e-11 | 1.328x | 1.311x | 1.083x |
| Charm | Duet2 | 117.97 | 143.25 | 40 | 5 | 2.7e-11 | | | |
| | Comet | 103.11 | 128.35 | 42 | 7 | 4.6e-11 | 1.144x | 1.116x | |
| | Combined | 99.12 | 124.36 | 42 | 7 | 4.6e-11 | 1.190x | 1.152x | 1.032x |

Steps and checks of the combined solver equal Comet's, as the rule required: medians 148 and 7, 320 and 8,
42 and 7. On Light single tiles range from 318 to 322 (Comet 318 to 320), as they did locally.

Spread: on Em1-like and Charm every timing of a run is within 0.6% of its median, on Light within 0.8% for
Comet and the combined solver. Duet2 on Light has one tile that needs fewer steps and runs 3% shorter, as in
the earlier job; its median is not affected.

Where the solver time goes (profile builds, ms per tile):

| Case | Engine | Start | Hops | Last correction | 64-bit defect | Final | Hops per K |
|---|---|---|---|---|---|---|---|
| Em1-like | Duet2 | 6.3 | 241.4 | 11.2 | 35.7 | 4.1 | 1.68 |
| | Comet | 4.7 | 185.3 | 17.5 | 42.5 | 0.0 | 1.25 |
| | Combined | 4.7 | 168.0 | 17.1 | 42.5 | 0.0 | 1.14 |
| Light | Duet2 | 6.3 | 536.1 | 14.2 | 44.7 | 4.1 | 1.70 |
| | Comet | 4.7 | 423.2 | 20.9 | 47.8 | 0.0 | 1.32 |
| | Combined | 4.7 | 383.8 | 20.4 | 47.8 | 0.0 | 1.20 |
| Charm | Duet2 | 6.0 | 64.8 | 11.3 | 32.3 | 3.6 | 1.62 |
| | Comet | 4.6 | 40.9 | 17.6 | 40.1 | 0.0 | 0.97 |
| | Combined | 4.6 | 37.3 | 17.2 | 40.1 | 0.0 | 0.89 |

The gain of the step carries over to the solver in full: the hops take 9.3% less time than Comet's on Em1-like
and Light and 8.7% on Charm, against 9.3% for the step alone in Stage 1. Nothing else in the solver changes
(everything outside the hops: 64.1 ms against Comet's 64.5 on Em1-like, 72.7 against 73.1 on Light, 61.9
against 62.3 on Charm), and the 25 to 26 ms per tile for sources and projection are the same. That is why the tile
gains less than the step: the hops are 65% of the combined tile on Em1-like, 80% on Light and 30% on Charm.

## Stage 1: the step alone

Milliseconds per K for 16 inputs (chunk setting z3; z2 agrees within 1%):

| Step | ms per K | Against Duet2 | Above its memory traffic |
|---|---|---|---|
| Duet2 as raced (`base`) | 1.779 | | 0.865 |
| Lean arithmetic on Duet2's storage (`lean`) | 1.529 | 1.16x | 0.615 |
| Comet's 8-bit step | 1.444 | 1.23x | 0.901 |
| Combined step (`lean8`) | 1.310 | 1.36x | 0.767 |
| Duet2, memory traffic only (`copy`) | 0.914 | | |
| Comet and combined, memory traffic only | 0.543 | | |

- The combined step takes 9.3% less time than Comet's (1.310 against 1.444) and 26% less than Duet2's.
- The lean arithmetic saves 0.250 ms per K on Duet2's 16-bit storage and 0.134 on Comet's 8-bit storage,
  about half. The two savings do not simply add. The likely reason, not isolated by this job, is the cost of
  turning bytes into 16-bit numbers and back: 678 of the step's 1,440 instructions per site are integer
  instructions.
- Of the three scenarios written down beforehand (1.15 to 1.19, about 1.26, about 1.32 ms per K), the last
  one, "integer instructions cost more than floating-point ones", is the one that came true.
- The work above the memory traffic is still 59% of the combined step (0.767 of 1.310 ms per K).

Rows without scattered reads (`self`): combined 1.253, Comet 1.348, lean 1.396, Duet2 1.666 ms per K.

## Decision

- Duet2 stays the raced engine. A gain of 15% to 31% on tuning fields does not justify replacing it without a
  new race.
- If a faster engine is wanted, the candidate is now Comet's solver with the combined step and the FP64
  projection. What it needs before it could race is unchanged: a fallback (a stalled tile fails the run), its
  constants were tuned on one chain of fields and on the RTX, and it has to be timed on held-out fields.
- No further change of arithmetic can give much more. The bound of the earlier record stands: a Comet step
  whose arithmetic cost nothing would give 2.0 / 2.4 / 1.4 times Duet2. The combined step has moved 15% of
  the way from Comet to that bound on Em1-like (275.1 to 258.0 ms, bound about 160).
- What remains is mostly outside the step on Charm (everything but the hops is 70% of the tile) and inside
  it on Light (the hops are 80%).

## Limits

- 64 distinct inputs per case, on the tuning field only. The 12 timings per run are 4 tiles timed 3 times.
- One card, one job, one lattice size, another node than job 23720926 (gpu21004, not gpu21002).
- The tile times are not report times, and no ratio against QUDA follows from this job.
- All three solvers ran untuned at one chunk setting each.

## Checks made here

- Archive checksum equals the one the collect step verified.
- Every figure of the cluster's 18 `STAGE2` lines recomputed from the run logs with a separate script
  (`check/recompute.py`, output `check/recomputed.json`): equal to the printed digits. `stage1.txt` is
  identical to the 34 `STAGE1` lines of the job log.
- Each run loaded the library it was meant to (read from its `LOADED` lines): `duet2` and `profile2` from the
  pilot folder, the other four from the job's own folder, whose name carries the kit's checksum.
- In each of the 18 runs the largest residual the solver reported agrees with the largest one recomputed on
  the CPU, to the four digits compared.
- The job log starts with the same `module` warning as the earlier jobs; the builds succeeded.
- The job log has no private string (scanned); the run logs do, and stay out of the repository.
