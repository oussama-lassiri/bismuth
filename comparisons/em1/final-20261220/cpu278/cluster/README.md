# CPU278: Bismuth's new CPU solver against openQCD 2.4.3

Four jobs, one 64-core node each. In every job both programs solve the same 32 inputs
to an error of 1e-10 of the full equation, three rounds, in alternating order.

| Job | Field (48 x 24^3) | Mass | Inputs |
|---|---|---|---|
| `em1like` | dynamical field made with Em1's published parameters, kappa 0.13270, c_sw 1.9095187 | 0.13270 | 8 distillation vectors x 4 spins |
| `light` | the field of all earlier CPU races, c_sw 1.769 | -0.33 | same smoothed random vectors as before |
| `em1` | the same | kappa 0.13270 | as above |
| `charm` | the same | 0.15 | as above |

**What counts.** `duet`: one Bismuth process on all 64 cores, against the fastest openQCD setting of the
same round. This was fixed before any cluster run. `duet-d2` and `duet-2t` are variants to learn from.
openQCD runs with every setting that was competitive in earlier races: `sap` (5 cycles), `sap3` (3 cycles),
`deflated` (20 vectors, 3 cycles) and `deflated12` (12 vectors, 5 cycles).

**When it fails.** If `duet` is not faster than the best openQCD setting in "all 32 inputs", in a given job, then
Bismuth has not won that case. A win is claimed only for cases where all rounds agree.

**Clocks.** "All 32 inputs" includes every preparation step of the solver: for Bismuth building the matrix and
its copies, for openQCD the deflation subspace. "Per input after setup" is the rate for long runs.
"Whole process" also has reading and writing files. Reading inputs is not in the first two, for both programs.

**Checks.** Bismuth and openQCD each recompute the error of every Bismuth answer; Bismuth's reference operator
recomputes it for every openQCD answer. A single miss stops the job.

**Tuning.** Bismuth's settings come from other fields (`0x526601`, `em1-t30` and small lattices). `em1-t38` was not used before.
It comes from the same Markov chain as `em1-t30`.

**Limits.** "Light" here is a mildly conditioned test system, not a production light quark. For much lighter
quarks a deflated solver gains on a fixed iteration like this one.
