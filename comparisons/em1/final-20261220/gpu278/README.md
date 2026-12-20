# GPU278: Duet against tuned QUDA on an Em1-like workload

**Question.** On one A100, does Duet finish a resident 800-input report (one distillation time slice: 200 eigenvectors
times 4 spins, 50 tiles of 16) in **less than half** the time of the fastest QUDA setting we could find, on gauge
fields and source vectors that look like those of Knechtli and collaborators?

**Bar, set before any A100 run.** For each held-out field and each surviving QUDA finalist, take Duet time / QUDA time
in the same round, then the median of three rounds. The largest of those medians must be **below 0.50**. Exactly 0.50
fails. Each case (`em1`, `light`, `charm`) gets its own verdict; only `em1` speaks to the question above.

## What is new since GPU276

| | GPU276 | GPU278 |
|---|---|---|
| Gauge field | synthetic, beta 5.8 quenched-like | `em1`: two-flavour Wilson-clover Markov chain at the published Em1 parameters (beta 5.3, kappa 0.13270, c_sw 1.9095187, 48 x 24^3, antiperiodic in time) |
| Source vectors | random orthonormal | `em1`: the 200 lowest eigenvectors of the spatial Laplacian (LapH) on 20-step APE-smeared links, residual at most 1e-11 |
| Duet | one engine | `DUET1` (GPU276 engine) and `DUET2` (new operator kernels, lattice split into 1 to 6 blocks in z) |
| QUDA | 17 multigrid settings on Light, BiCGStab on Charm | `em1`: 8 BiCGStab, 4 GCR and 9 multigrid settings. `light` gains 7 BiCGStab settings |
| Failures | stop the case | a failing QUDA setting is dropped and listed; a failing Duet engine on a held-out field loses the case |

`light` and `charm` remain on synthetic fields, new seeds, as a link to the earlier numbers.

## Fairness rules

- Tuning sees only the first field of each case. The engine, its block count and the QUDA finalists are frozen there.
  Finalists are the two fastest QUDA settings plus fixed incumbents.
- QUDA is asked for 1e-10 and judged by its own residual at 1e-10. Its solutions may reach 1.5e-10 in our stricter
  full-equation check, because its even-odd residual was up to 1.19 times smaller on LapH sources in our tests; the rest is margin. Duet must meet
  1e-10 in the full equation. **This difference favours QUDA.**
- Both write the same resident projection tables, which must agree to 1e-8.
- Multigrid setup, autotuning, program start and eigenvector generation are outside the clock for everyone.
- `QUDA_REVISION` is the revision raced in GPU276 (15 December 2026). Up to 19 December, upstream added 28 commits: indexing
  fixes for very large volumes and one MILC interface. None changes a solver. `upstream.txt` records the state at submission.

## Limits

- The `em1` fields are ours. Three fields from one short Markov chain (trajectories 30, 48 and 58), not the group's
  ensemble; they are correlated. The first is for tuning, the other two are held out.
- One GPU, one lattice size, one time slice per field, not a production campaign.
- QUDA is run through its own C interface with settings we searched. A QUDA developer may know a faster one.
- QUDA-LapH, the program built on QUDA for exactly this task, runs beside this race on `em1-t48` and is reported separately:
  its clock includes moving the eigenvectors to the GPU, so its seconds must not be divided into ours without saying so.

## Use

`bash submit.sh` once on the login node (or paste `gpu278-windows.txt`). It needs `em1-t30`, `em1-t48` and `em1-t58`
beside it, from `gpu278-fields.tar`. It may be rerun: it adds only jobs that are missing. `bash status.sh`, then
`bash collect.sh`. `bash collect.sh partial` packs what has finished.

`submit` queues one build job, a tuning job and two held-out jobs per case, and one unscored breakdown job. No other
job waits for the breakdown. `experiment.py replay CASE report` recomputes every decision from the raw logs.

Local check on 8^3: `bash build.sh local`, then `python3 experiment.py smoke em1 0` (then 1, 2) and
`python3 experiment.py read-smoke em1 report`.
