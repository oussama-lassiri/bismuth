# combolab: the combined solver step on one A100 (research, unscored)

Job 23720926 (20 December 2026) measured two candidates against the raced solver Duet2 on an A100: Comet (parallel
thread, 8-bit vectors) was 1.18 / 1.21 / 1.12 times faster per tile (Em1-like / Light / Charm), and the lean
arithmetic of Duet3 1.07 / 1.11 / 1.05. The two gains act on different parts of the solver step: Comet lowers
the memory traffic, the lean arithmetic lowers the work above it. This job measures a step with both.

- `lean8/lean8.cuh`: the combined step. Comet's storage, bit for bit (biased bytes and one float scale per site
  and input), with every product and sum in packed 16-bit floats. It takes the arguments of Comet's step.
- `lean8/device8.cu`: Comet's `device2.cu` with that step switched in. Comet's solver (`comet/solve2.cuh`) and
  its storage code (`comet/duet2.cuh`) are unchanged, byte for byte as in the earlier job.

- Stage 1 (about 3 minutes): one solver step alone on a synthetic 48 x 24^3 field. `duet` rows as before (`base`
  is Duet2 as raced). `comet` rows: `base` (Comet's step), `lean8` (the combined step), their `self` rows (no
  scattered reads) and `copy` (memory traffic only).
- Stage 2 (about 15 minutes): complete solves on the race kit's tuning inputs for Em1-like, Light and Charm.
  Three runs per case, each its own process: `duet2` (the library built in the race folder), `comet`,
  `combined`. Each run times 4 tiles of 16 inputs 3 times through the race kit's slice program, which checks
  every answer and one projection entry per input on the CPU and stops the run on a failed check. Three profile
  runs per case follow. Held-out fields are not used.

The job reads a built GPU278 folder (the finished pilot if it is still there, else the final race) and writes only
into its own folder.

## Reading the result (written before the run)

Check first, against job 23720926:

| | Expected |
|---|---|
| Stage 1 `duet` `base` | 1.765 (z2), 1.768 (z3) ms per K |
| Stage 1 `comet` `base`, `copy` | 1.424 / 1.431 and 0.540 / 0.543 ms per K |
| Stage 2 `duet2` solver, tile | 298.6 / 602.3 / 118.0 and 324.3 / 627.8 / 143.3 ms |
| Stage 2 `comet` solver, tile | 249.8 / 494.2 / 103.2 and 275.4 / 519.8 / 128.5 ms |

If these are off by more than 2%, the run is not comparable.

Then:

- Stage 1 `lean8` against `comet base` (1.431 at z3). If the two earlier savings simply add, 1.15 to 1.19 ms
  per K. The built step has 1,440 instructions against Comet's 1,776, but 678 of them are integer byte moves
  whose cost on an A100 is not known; if time above the memory floor follows the instruction count, about 1.26.
  Within 3% of Comet's (1.39 or more) counts as no gain.
- Stage 2 `combined`: the lines `STAGE2 RESULT <case> combined against comet` and `whole tile`. The estimate under
  test is a tile about 1.3 times faster than Duet2 on Em1-like (240 to 255 ms against 324; Comet 275), about 1.4
  on Light and 1.2 on Charm. A tile within 3% of Comet's counts as no gain.
- Steps and checks must stay at Comet's: 148 and 7 (Em1-like), 318 to 322 and 8 (Light), 42 and 7 (Charm), as
  they did locally. `clean` means every tile passed the CPU check; Comet's solver has no fallback, so a failed
  tile fails its run.
- `lean8` much faster in Stage 1 but `combined` not in Stage 2 would mean the step is not what limits the solve.

## Local checks (RTX 5080)

- Stage 1 row: the combined step reproduces Comet's accuracy (error against the reference 9.96e-3, Comet
  9.88e-3 at 48 x 24^3). Inputs whose size varies by 60 orders of magnitude between sites, with empty time
  slices: no non-finite value, per-site error equal to Comet's.
- Complete solver through the race's slice program, tuning inputs, every answer checked on the CPU: clean at
  16 x 8^3 and at 48 x 24^3 in all three cases, with Comet's step counts (148, 318 to 322, 42) and checks.
- Local times say nothing about the A100: the RTX is limited by memory traffic, and there the combined solver
  runs level with Comet (302 against 304 ms on Em1-like).
- Not verified: compilation with the cluster's CUDA 12.9.1 (built here with 12.0 for `sm_80`).

## Files

`hoplab/` step benchmark; `lean8/` the combined step and its engine file; `comet/` Comet's `device2.cu`,
`duet2.cuh` and `solve2.cuh`, byte for byte from the parallel thread's package; `duet3/lean.cuh` the lean step of
the earlier job (Stage 1 reference rows); `inc/` headers of the GPU278 kit; `stage2.py`, `run.sh`, `lab.sbatch`,
`submit.sh`, `status.sh`, `collect.sh`.
