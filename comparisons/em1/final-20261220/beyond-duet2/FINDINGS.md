# Beyond Duet2: what limits it (20 December 2026)

Sections 1 and 2 are measurements. Sections 3 and 4 are estimates from operation counts and nominal card figures.
The A100 measurement they called for was made on 20 December 2026 and is in section 9. It refutes the model of
section 3 and replaces every A100 estimate in sections 3, 6 and 8. Section 10 is the combined step built afterwards;
it was timed on an A100 the same evening, and the result is at the end of that section.

Question: is there a method that beats Duet2 by a large factor on the Em1-like race (one A100, 800 inputs,
full-equation residual 1e-10)? Work folder: this one. Nothing here touches the sealed race kit or the repository.

Conventions. K = one application of the even-odd operator (two half-lattice passes). Duet2 needs 144 K on Em1-like,
314 on Light, 40 on Charm. "Decay per K" is the drop of the natural logarithm of the residual per K.
All step-count experiments below run in exact (64-bit) arithmetic on the CPU with the real field `em1-t30`
(48 x 24^3) and the real input vectors, programs in `ceiling/`, logs in `logs/`.

## 1. Step count: Duet2 is within about 8% of the best any polynomial can do

Full GMRES without restart gives the smallest residual any polynomial of a given degree can reach for one input.

| Case, input | Best possible decay per K | Duet2 decay per K | K to 1e-10, best / Duet2 |
|---|---|---|---|
| Em1-like, lowest smooth vector | 0.173 | 0.160 | about 133 / 144 |
| Em1-like, vector 199 | 0.174 | 0.160 | about 133 / 144 |
| Em1-like, random vector | 0.174 | 0.166 | |
| Light, random vector | 0.077 | 0.074 | about 300 / 314 |
| Charm, random vector | 0.59 | 0.58 | 39 / 40 |

Duet2's recurrence, rerun here in exact arithmetic, reproduces its GPU step counts (decay 0.159 to 0.166 per K on Em1).
Consequence: no change of weights, no Krylov method and no learned polynomial can save more than about 8% of the steps.
Fewer steps need a different operator, that is, a preconditioner beyond even-odd.

## 2. Removing the slow components: three tests, all negative on Em1-like

A two-level method pays off only if the slow part of the error lives in a small space that is cheap to describe.

| Test | Result | Reading |
|---|---|---|
| Share of Duet2's leftover error inside the space of the 200 smooth input vectors per time slice (all 48 slices, 4 spins) | 41% of the squared norm (59% for the solution itself) | The input vectors come from smeared links; the slow error does not live in their space |
| Block-local bases (4x4x4x4 blocks, split by chirality) learned from the leftover error of 16 inputs, applied to 3 other inputs | 66% to 71% captured; 8 vectors give 50%, the same at an early (41 K) and a late (101 K) stage | Weak local coherence at this quark mass: the slow part is a broad band, not a few modes |
| QUDA's multigrid on the A100 pilot (its best setting, `mg-k24-w8`) | 12 outer steps, 47.9 s against Duet2's 16.3 s | The strongest existing two-level solver is 3 times slower on this case. This is the result the conclusion rests on |
| The project's own CPU two-level solver (4x4x4x4 blocks, 20 test vectors) as preconditioner, supporting only | 50 cycles to 1e-10, each worth roughly 10 K of fine-lattice work | A weaker solver than QUDA's; it confirms the direction, not the size |

The quark is heavy enough that the plain hopping polynomial is already near the right tool. A lighter quark is different:
there the tip of the spectrum is sharper and a two-level method has room, but that is not the Em1-like case.

## 3. Cost per step: the two cards are limited by different things

Tool: `hoplab/` times one solver step alone on a synthetic 48 x 24^3 field (`logs/hoplab-24.txt`, `logs/cometlab-24.txt`).
Instruction counts are read from the A100 machine code of each kernel (`hoplab/sasscount.py` on `cuobjdump -sass`).

Local RTX 5080, measured, ms per K for 16 inputs:

| Step | ms per K | What it shows |
|---|---|---|
| Duet2 as raced | 2.26 | |
| Same arithmetic, no scattered reads (`self`) | 2.13 | scattered reads cost only 6% |
| Memory traffic alone (`copy`) | 1.49 | two thirds of the step is moving data |
| Comet (8-bit storage, parallel thread) | 1.43, its `copy` 0.86 | less data, so 1.58 times faster here |
| Lean step (below) | 2.14 | fewer instructions barely help here |

The RTX 5080 is memory-bound. The A100 ran the same Duet2 step in 1.76 ms per K in the pilot although its nominal
32-bit arithmetic rate is about a third of the RTX's, and its memory bandwidth is higher. So the A100 is not
limited by the same thing.

A100 machine code, instructions per output of one half-step:

| Step | Total | On the floating-point units | Integer and byte moves |
|---|---|---|---|
| Duet2 as raced | 1,776 | 1,474 | 189 |
| Comet | 1,776 | 1,322 | 336 |
| Lean | 1,192 | 560 | 563 |

Model (not a measurement): an A100 has 6,912 floating-point lanes at 1.41 GHz. Duet2's measured 0.166 ns per
output is 1,474 floating-point instructions at about 91% of that capacity. If time on the A100 follows the
floating-point instruction count, then:

- Comet's local gain of 1.58 times would shrink to about 1.1 times on the A100 (10% fewer such instructions);
- the lean step would be arithmetic-limited at about 0.67 ms per K and then limited by memory traffic at about
  0.9 to 1.0 ms per K, about 1.8 times faster than Duet2's 1.76.

The model has three assumptions that are not tested: a packed 16-bit multiply-add costs the same as a 32-bit one,
integer and byte instructions are free, and nothing else (instruction issue, register pressure) limits the step.
The local data do not support it on the RTX: `packed` has 30% fewer floating-point instructions and is 11% slower
there, and `lean` gains 5% at full size and about 12% in cache. If the total instruction count governs instead,
the lean step gains at most 1.5 times. Honest range for the lean step on the A100: no gain to about 1.8 times on
the hops. Only an A100 run can say where in that range it lands; `a100-kit/` is that run.

## 4. How much rounding the solver tolerates

`ceiling/noise.rs`: Duet2's correction loop in exact arithmetic on the CPU, with a random relative error added to
every component after every K (`logs/n-*.out`). 2.4e-4 is one rounding to a 16-bit float.

| Error per K | Em1-like: K to 9e-11, corrections | Light: K, corrections |
|---|---|---|
| 0 | 140, 4 | 313, 5 |
| 2.4e-4 | 140, 4 | |
| 1e-3 | 144, 4 | |
| 3e-3 | 154, 4 (138, 6 with shorter corrections) | 331, 5 |
| 1e-2 | 183, 5 (142, 6 with shorter corrections) | 396, 6 |

The loop absorbs errors up to about 1% per step at almost no cost in steps, as long as corrections are kept short.
This is why 8-bit storage (Comet) and all-16-bit arithmetic (lean) both work.

## 5. Duet3: the lean step as a complete solver

`duet3/`: `lean.cuh` (kernels), `solve3.cuh` (driver), `device3.cu` (entry, falls back to Duet2 and then to the old
engine). Same tables, same corrections, same 64-bit defect and acceptance as Duet2. Differences: every product and
sum of the step runs in packed 16-bit floats (two multiply-adds per instruction), operands are prepared by integer
instructions, and each correction runs in one unit per input instead of one scale per site.

Local checks (RTX 5080, real fields, each answer verified on the CPU by the test program):

| Case | Duet2: K, checks, worst residual | Duet3: K, checks, worst residual | Fallbacks |
|---|---|---|---|
| Em1-like (48 x 24^3, `em1-t30`) | 142 to 144, 5, 7.0e-11 | 145, 6, 5.3e-11 | 0 |
| Light | 315, 6, 6.5e-11 | 325, 6, 4.8e-11 | 0 |
| Charm | 40, 5, 2.7e-11 | 40, 5, 3.5e-11 | 0 |

The unit per input can be moved over three orders of magnitude without changing the result (`DUET3_TOP` 1 to 2048).
Local speed: Em1-like 3% slower than Duet2 (559 against 541 ms per tile: one more check), Light 2% faster,
Charm 2% faster. Duet3 is not a gain on the local card. No A100 number exists.

## 6. Comet and Spectrum (parallel thread), reviewed

Source and logs are in `../duet-frontier/Comet/` (not mine, read only). Comet changes three things in Duet2:
working vectors in 8 bits instead of 16 (52 to 28 bytes per site and input), the remaining error tracked in 32-bit
arithmetic between the mandatory 64-bit checks, and shorter corrections (caps 13 / 24 / 4 instead of 20 / 40 / 6).
Spectrum replaces the FP64 matrix product of the projection by a packed INT8 product.

What holds:

- Correctness. A solution is still accepted only by the 64-bit full-equation check; the 32-bit estimate can only
  schedule another correction. Its logs show 2,400 solutions verified on the CPU. I rebuilt its library against
  the GPU278 headers and ran it inside the race's own slice program (it loads there unchanged; my earlier note
  that it could not was wrong): every CPU check passed at 16 x 8^3 and at 48 x 24^3, all three cases.
- Local speed, reproduced independently (RTX 5080, 48 x 24^3, tuning inputs, race slice program): Comet's solver
  takes 304 / 547 / 162 ms per tile of 16 inputs (Em1-like / Light / Charm); its own logs say 302 / 550 / 162
  against Duet2's 487 / 904 / 266, which is the reported 1.61 to 1.65 times.

What does not carry over to the A100, measured in the GPU278 pilot logs (Duet2, ms per tile):

| | RTX 5080: solver, rest of tile | A100: solver, rest of tile | Rest as share of the A100 tile |
|---|---|---|---|
| Em1-like | 487, 279 | 299, 26 | 8% |
| Light | 904, 280 | 605, 26 | 4% |
| Charm | 266, 279 | 118, 26 | 18% |

- The rest of the tile is forming the inputs and the projection. It costs ten times less on the A100 than on the
  RTX, because the RTX is slow in 64-bit arithmetic. So Spectrum can gain at most the last column on the A100
  (measured ceiling). With Spectrum the rest of the tile is 58 ms on the RTX, forming included; whether its INT8
  product beats FP64 ZGEMM on an A100 has not been run. More than half of Comet's reported 2.12 times for the
  complete report is this local-card effect.
- The 64-bit checks: start, defect and final are 163 of 487 ms on the RTX (33%) and 46 of 299 ms on the A100
  (15%). Tracking the error in 32 bits saves 67 ms of them locally; on the A100 there is far less to save.
- The 8-bit vectors: hops fall from 311 to 183 ms locally (memory traffic). Whether they fall on the A100 is the
  open question of section 3.

Estimate for Comet's solver on the A100, Em1-like: between slightly slower and about 1.5 times faster. Not
measured. The two ends are the two scenarios of section 3. If arithmetic limits the A100 step, Comet's hop gains
about 10% (the 1.1 times of section 3) and Comet then does more work than Duet2 around it: 148 against 144 steps,
7 against 5 corrections and extra 32-bit defect kernels, so the solve can come out a little slower. If memory
traffic limits it as on the RTX, the hops gain as locally and the solve about 1.5 times.

Not race-ready as it stands: no fallback (a stalled tile fails the run), and its two refresh constants were tuned
on one short chain of fields.

## 7. The A100 run that decides it

`a100-kit/pleiades-enginelab.tar.gz` (sha256 in `a100-kit/enginelab.sha256`) with `a100-kit/enginelab-windows.txt`:
one A100 for about 30 minutes, queued behind any race job still waiting or running. It replaces the earlier
`duet3lab` kit, which is a subset. Stage 1 times the steps of section 3 on the A100 (Duet2, lean, Comet, and the
floors). Stage 2 runs four solvers per case as separate processes through the GPU278 kit's own slice program with
its CPU checks on the tuning inputs: `duet2` (the library built in the race folder), `comet`, `duet3`,
`comet+spectrum`; then profile builds of the three solvers. It reads the finished pilot folder (or the final race
folder) without writing into it.

Rehearsed locally at 16 x 8^3 three times (once from the packed archive): 21 clean runs each with cuBLAS 12.8;
with the host's cuBLAS 12.0 the three Spectrum runs fail alone with `GEMM 15` and the rest stay clean; nothing
written into the folder read. At 48 x 24^3 the Comet runs were rehearsed here; Duet2 and Duet3 do not fit on the
16 GB card in that program. Not verified: compilation with the cluster's CUDA 12.9.1, and whether its cuBLAS
accepts the INT8 product on an A100.

Reading the result is described in the kit's `README.md`: `duet2` must reproduce the pilot (1.76 ms per K;
299 / 605 / 118 ms per tile); the `STAGE2 RESULT` lines then say how many times faster each candidate is.

## 8. What is left

| Lever | Expected on Em1-like, A100 | Status |
|---|---|---|
| Better weights or Krylov | 1.08x at most | Closed by section 1 |
| Two-level or deflation | below 1x | Closed by section 2 for Em1-like |
| Lean arithmetic (Duet3) | hops between no gain and about 1.8x (model), whole solve up to about 1.5x | Measured on the A100 (section 9): step 1.16x, solver 1.08x, tile 1.07x |
| 8-bit storage and 32-bit error tracking (Comet) | solver between slightly slower and about 1.5x; projection change (Spectrum) at most 8% | Measured on the A100 (section 9): solver 1.20x, tile 1.18x; Spectrum makes the tile 12% slower |
| Lean arithmetic with 8-bit storage and cheaper checks | ~~whole solve up to about 2x if the model holds~~ withdrawn; projection from section 9: about 1.3x on the tile | Built on 20 December and timed on an A100 the same evening (section 10): 1.26 / 1.31 / 1.15x on the tile, with Comet's checks unchanged |
| Unit time links by gauge choice | another 5% to 10% of hop arithmetic | Measured on the A100 (section 9): 3% of the step, about 1.5% with the lean step; engine work not done |
| Matrix (tensor-core) instructions | little beyond the lean step, memory traffic limits first | Not pursued |

Hops are 81% of the Em1-like solve on the A100. None of the levers tested here beats Duet2 by several times on one
A100 under these rules. ~~The best case still open is about twice Duet2, and whether any of it is real is decided
by the A100 run above.~~ Decided by section 9: the best measured is 1.18 times (Comet), the best still open about
1.3 times, and twice is the bound for a Comet step whose arithmetic costs nothing.

## 9. The A100 run (job 23720926, 20 December 2026)

Full record with tables, checks and limits: `../results-enginelab-20261220/RESULTS.md`. Em1-like figures below;
the columns are Em1-like / Light / Charm where three numbers are given.

- Comparable: Stage 1 `base` 1.765 ms per K, Stage 2 `duet2` 298.6 / 602.3 / 118.0 ms solver per tile.
- Whole tile, times faster than Duet2: Comet 1.18 / 1.21 / 1.12, Duet3 1.07 / 1.11 / 1.05, Comet with Spectrum
  1.05 / 1.14 / 0.88. All 21 runs clean on the CPU check, 64 distinct inputs per case, tuning fields only.
- Spectrum is a loss on the A100: with the same solver the rest of the tile is 59 ms against 26 ms with the
  FP64 projection. The local 2.1 times for the complete report does not exist on the A100.
- Step (ms per K, z3): Duet2 1.768, lean 1.525, Comet 1.431; memory traffic alone 0.914 (Duet2 layout) and
  0.543 (Comet's). The A100 step is half memory traffic. Section 3's model (time follows the floating-point
  instruction count) is refuted: the lean step has 62% fewer such instructions and takes 14% less time; Comet's
  step gains 1.24 times where the model said 1.1.
- Still open: a lean 8-bit step. If the two savings add (0.24 and 0.34 ms per K), about 1.15 to 1.19 ms per K
  and a tile about 1.3 / 1.4 / 1.2 times Duet2. Projection, not a measurement; the test is one Stage 1 row on an
  A100.
- Bound for arithmetic savings: Comet's step with free arithmetic, at its own step count and checks, gives
  2.0 / 2.4 / 1.4 times Duet2 on the tile.
- Also seen: Comet spends more than Duet2 outside the hops on the A100 (57.3 against 64.6 ms per tile on
  Em1-like, 69.2 against 73.2 on Light, 53.2 against 62.3 on Charm; it makes 7 or 8 checks where Duet2 makes
  5 or 6). Its correction lengths were tuned on the RTX and have not been tuned on an A100.

## 10. The combined step, built (20 December 2026, evening)

Status: built and checked on the local RTX 5080, then **timed on an A100** (job 23722526, same evening): result
at the end of this section. Everything up to that heading stands as written before the run. The local card is
memory-bound and shows no gain at full size, as expected; only the A100 job could say what the step is worth.

What it is: `a100-kit/combolab/lean8/lean8.cuh`, kernel `hop8`. It keeps Comet's storage bit for bit (three
8-bit complex pairs per site and lane, one scale per site and lane) and Comet's kernel signature, so Comet's
solver (`comet/solve2.cuh`, `comet/duet2.cuh`) is used unchanged; `lean8/device8.cu` is `comet/device2.cu`
with `hop8` in place of `hop2`. Inside, every product and sum is done on pairs of 16-bit floats, as in the
lean step of section 5.

- The bytes are turned into 16-bit floats by placing them in the mantissa of 1024 (bit pattern `0x6400 | byte`),
  so the half-spinor projection (a difference of two such numbers) removes the bias without a conversion.
- Each output works in its own unit: the next power of two above the largest scale it reads. That keeps
  every intermediate inside the 16-bit range whatever the size of the vector (tested with site magnitudes
  spread over 60 decades and with empty time slices: no non-finite value, same error as Comet's step).
- The result is turned back into bytes with one multiply-add per pair and stored with a new scale.

Instructions per site in the sm_80 code: 1,440 against Comet's 1,776 (583 on 16-bit pairs, 46 single
precision, 678 integer). MIX and PLUS variants: 1,488 against 1,880 and 1,864.

Step alone, synthetic 48×24³ field: mean error against the FP32 step 9.96e-3, Comet's own step 9.88e-3.

Complete solver (RTX 5080, tuning fields `em1-t30` and `0x526601`, every answer recomputed on the CPU):

| Check | Em1-like | Light | Charm |
|---|---|---|---|
| All 800 inputs, 48×24³: steps K | 146 to 148 | 318 to 322 | 42 |
| All 800 inputs: 64-bit checks per tile | 7 | 8 | 7 |
| All 800 inputs: worst residual (limit 1e-10) | 5.9e-11 | 6.6e-11 | 4.6e-11 |
| Comet on the same 12 timed tiles: K, checks | 148, 7 | 320, 8 | 42, 7 |
| Solver ms per tile, combined against Comet (local, 48×24³) | 302.2 / 303.9 | 542.6 / 546.8 | 161.8 / 161.9 |
| Same at 16×8³, where the local card is not memory-bound | 4.44 / 5.10 | 5.33 / 6.45 | 1.86 / 1.99 |

The median step count and the number of checks equal Comet's. Single tiles differ slightly (Light 318 to 322 against
Comet's 318 to 320; one median of 324 against 323 at 16 x 8^3), so the arithmetic change costs well under 1% of
convergence, if anything.

Longer corrections do not help: with the cap raised from Comet's 13 to 16 and 20 on Em1-like, K grows from
148 to 168 and 205 while the checks stay at 7. The 8-bit rounding limits the gain per correction; Comet's cap
is already right.

What to expect on the A100 (written before the run; none of it measured):

- if the two savings of section 9 add: 1.15 to 1.19 ms per K, tile about 1.3 / 1.4 / 1.2 times Duet2;
- if the time above the memory floor follows the total instruction count: about 1.26 ms per K, Em1-like tile
  about 1.28 times Duet2;
- if integer instructions cost more than floating-point ones (the lean 8-bit step has 678 of them): about
  1.32 ms per K, only about 8% under Comet's step;
- section 9 already refuted one instruction-count model on this card, so these are ranges, not forecasts.

The job: `a100-kit/pleiades-combolab.tar.gz` (sha256 in `a100-kit/combolab.sha256`), launchers in
`../pleiades-paste/5-combined-test-submit.txt` and `6-combined-test-collect-later.txt`. One A100, about 20
minutes, unscored, tuning fields only. Stage 1 times the step alone (`lean8` row); Stage 2 runs Duet2, Comet
and the combined solver through the race's slice program, plus profile builds. The reading rule and the
sanity gates are in the kit's `README.md`. Rehearsed from the packed archive: complete run at 16×8³ and the
solver stage at 48×24³ (Duet2 does not fit on the local 16 GB card at that size, so its rows fail locally and
the job's own comparison lines are produced only on the A100). Not verified: compilation with the cluster's
CUDA 12.9.1 (built here with 12.0). Compared with the sources that already compiled there in job 23720926, the new
file uses three more intrinsics: `__habs2`, `__hmax2` and `__half2float`, all long-standing ones.

### Measured on the A100 (job 23722526, 20 December 2026, 19:54)

Record with all tables and checks: `../results-combolab-20261220/RESULTS.md`. One A100 (node gpu21004), unscored,
tuning fields only. The run passes the kit's comparability gates: every reference figure of job 23720926 is
reproduced within 0.9% (2% was allowed). Compilation with the cluster's CUDA 12.9.1 gave empty build logs.

The step alone (48×24³ synthetic field, chunk setting z3, ms per K):

| Step | ms per K | Above its memory traffic |
|---|---|---|
| Duet2 as raced | 1.779 | 0.865 |
| Lean arithmetic on Duet2's storage | 1.529 | 0.615 |
| Comet | 1.444 | 0.901 |
| Combined (`lean8`) | 1.310 | 0.767 |

Of the three scenarios above, the last one came true: 1.31 ms per K against "about 1.32". The combined step takes
9.3% less time than Comet's. The lean arithmetic saves 0.250 ms per K on Duet2's storage and 0.134 on Comet's,
about half: the savings of section 9 do not add. The likely cause is the conversion between bytes and 16-bit
numbers (678 of the 1,440 instructions per site are integer instructions); this job does not isolate it.

The complete solver (whole tile of 16 inputs, ms, medians of 12 timings; all runs clean, every answer checked on
the CPU):

| Case | Duet2 | Comet | Combined | Combined against Duet2 | Against Comet | Estimate above |
|---|---|---|---|---|---|---|
| Em1-like | 324.26 | 275.11 | 258.03 | 1.26x | 1.066x | about 1.3 (240 to 255 ms) |
| Light | 630.69 | 521.04 | 481.26 | 1.31x | 1.083x | about 1.4 |
| Charm | 143.25 | 128.35 | 124.36 | 1.15x | 1.032x | about 1.2 |

- Steps and checks equal Comet's (148 and 7, 320 and 8, 42 and 7), worst residuals 5.1, 6.6 and 4.6e-11.
- The step's gain carries over in full: the hops take 9.3% (Em1-like, Light) and 8.7% (Charm) less time than
  Comet's, and nothing else in the tile changes. The tile gains less than the step because the hops are 65%,
  80% and 30% of it.
- By the kit's rule (a tile within 3% of Comet's is no gain): Em1-like and Light are gains (6.2% and 7.6% less
  time). Charm clears the line by 0.14 ms (124.36 ms against 124.50, 3.1% less time); the 12 timings of the
  two runs do not overlap, so it counts as a gain, but a small one.
- All three are below the estimate. Em1-like at 258 ms is outside the 240 to 255 ms window.

Verdict: Comet's solver with the combined step is the fastest solver measured here on an A100, 1.15 to 1.31
times Duet2 per tile. It does not dwarf Duet2, and no further change of arithmetic can: the bound of section 9
(a step whose arithmetic is free: 2.0 / 2.4 / 1.4 times Duet2) is unchanged, and the combined step has covered
15% of the distance from Comet to it on Em1-like. Duet2 stays the raced engine. A faster engine would start
from this solver and still needs a fallback, tuning on fields other than `em1-t30`, and a timed run on held-out
fields.
