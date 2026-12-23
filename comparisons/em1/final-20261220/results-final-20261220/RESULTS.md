# GPU278 and CPU278 on PLEIADES: final results, 20 December 2026

_Corrected 23 December 2026: the raced GPU solver is called Duet2 throughout, as in the tables. Some lines said Duet,
which is the solver of 18 December. No number changed._

**Outcome.** Bismuth passed every pre-set rule in both races.

- **GPU, scored.** Duet2 finished a resident 800-input report in 33.9% (Em1-like), 33.9% (Light) and 34.4%
  (Charm) of the time of the fastest QUDA setting, on fields it had not seen. The bar was below 50%.
- **CPU, scored.** `duet` was faster than the fastest openQCD 2.4.3 setting in all four jobs and all twelve rounds:
  44%, 46%, 51% and 51% of openQCD's time for 32 inputs with setup. The rule was "faster in every round".
- **QUDA-LapH, unscored.** On the same Em1-like field its solves alone took 69.5 s or more; Duet2's whole
  report took 16.1 s. Different clocks, see section 2.

Evidence: `in/gpu278-evidence.tar.gz` (sha256 5012fd4e...), `in/cpu278-evidence.tar.gz` (sha256 a4264abd...),
unpacked in `gpu/` and `cpu/`. Both checksums are the ones the cluster printed at collection.

## 1 · GPU race (GPU278), one A100-SXM4-40GB per job

Jobs 23719615-23719625, nodes gpu21001-gpu21003, six different cards. Seconds per resident 800-input report
(one distillation time slice, 50 tiles of 16), median of three rounds. Ratios are Duet2 / QUDA in the same round,
then the median; the verdict uses the largest one over both held-out fields and all QUDA finalists.

| Case | Held-out field | Duet2 | Fastest QUDA finalist | Ratio | Other finalists (ratio) |
|---|---|---:|---:|---:|---|
| `em1` | `em1-t48` | 16.09 (z4) | 47.80 `mg-k24-w8` | 0.3366 | 0.323 to 0.330 |
| `em1` | `em1-t58` | 16.23 | 47.93 `mg-k24-w8` | **0.3385** | 0.320 to 0.327 |
| `light` | `0x527641` | 32.29 (z3) | 95.28 `bicg-h8-r18` | **0.3390** | 0.266 to 0.338 |
| `light` | `0x527642` | 32.01 | 95.14 `bicg-h16-r18` | 0.3364 | 0.255 to 0.336 |
| `charm` | `0x527641` | 7.21 (z6) | 20.97 `bicg-h8-r18` | 0.3436 | 0.338 to 0.342 |
| `charm` | `0x527642` | 7.19 | 20.91 `bicg-h8-r18` | **0.3441** | 0.340 to 0.344 |

Verdict lines, all `beats_half_time True`: `em1` 0.33851, `light` 0.33896, `charm` 0.34405. Duet2 is 2.95, 2.95
and 2.91 times faster. Only `em1` speaks to the Knechtli question; `light` and `charm` are synthetic fields.

- **Rounds agree.** The three rounds of any pair differ by at most 0.0014 in ratio.
- **The pilot predicted it.** Pilot on the tuning fields: 0.340 / 0.329 / 0.347.
- **Tuning.** Screened on the first field of each case only: 6 Bismuth settings (Duet of 18 December and five of
  Duet2) and 21 (Em1), 13 (Light), 6 (Charm) QUDA settings. Finalists were frozen there. Duet2 picked 4 blocks on Em1 (16.254 s against 16.264 s for 3).
- **One QUDA setting dropped, by the rule fixed in advance.** `mg-k24-w16` ran out of memory on the 40 GB card on
  Em1 and Light (`cudaMalloc ... out of memory`). Its narrower version `mg-k24-w8` ran and was QUDA's best on Em1.
- **Accuracy.** Each finalist first makes one untimed pass per held-out field in which all 800 answers are
  recomputed on the CPU against the full equation (32 such passes). Duet2's worst: 7.7e-11 (Em1), 6.7e-11 (Light),
  2.7e-11 (Charm); its limit is 1e-10. QUDA's worst: 1.14e-10 (Em1, BiCGStab), 7.6e-11, 7.5e-11; QUDA is judged by
  its own residual and allowed up to 1.5e-10 in this check. That difference favours QUDA.
- **Timed rounds.** The 96 timed rounds are not recomputed on the CPU. Each is tied to the checked pass through
  its 800 x 800 table, which came out identical to the checked one (difference exactly 0) in every round.
- **Same answers.** The tables of Duet2 and every QUDA finalist agree to 3.5e-10 (limit 1e-8), 586 comparisons.
- **Clock.** Solves plus projection with inputs and outputs resident on the card. Multigrid setup, autotuning,
  program start and eigenvector generation are outside the clock for everyone.

### Where Duet2's time goes (unscored breakdown job, ms per tile of 16 inputs, 3 blocks)

| Case | start | hops | last | defect checks | final | applications | corrections |
|---|---:|---:|---:|---:|---:|---:|---:|
| Em1-like | 6.3 | 241.0 | 11.2 | 35.7 | 4.1 | 144 | 4 |
| Light | 6.3 | 533.6 | 14.2 | 44.6 | 4.1 | 315 | 5 |
| Charm | 6.3 | 62.8 | 11.2 | 35.6 | 4.1 | 40 | 4 |

Operator kernel: 2.764 ms per application (old), 1.767 ms (new, 2 chunks). Same as the pilot.

## 2 · QUDA-LapH (quda_laph e74c74b on QUDA c1224c5), unscored

Jobs 23719629 (build), 23719630 and 23719631 (runs), one A100-SXM4-40GB each. Field `em1-t48` with our 200 LapH
vectors, kappa 0.13270, c_sw 1.9095187, tolerance 1e-10: the same field and vectors as the first held-out
`em1` job. Seconds per 800 solves. Source times 24 and 0; source time 12 is the autotuning warm-up and is left out.

| Setting | Solves only | Sources + solves + projection | With file writing | Iterations |
|---|---:|---:|---:|---|
| `bicgstab-s-b32` | 84.2 / 84.3 | **132.0** / 132.4 | 364 / 367 | 69-76 |
| `bicgstab-s-b16` | 83.4 / 83.6 | 148.0 / 148.4 | 387 / 386 | 68-75 |
| `mg4444-b16` | **69.5** / 70.0 | 181.9 / 182.4 | 416 / 417 | 10 |
| `mg-b16` | 74.3 / 74.5 | 182.9 / 184.5 | 516 / 426 | 12 |
| `mg-defl-b16` | 75.3 / 75.6 | 185.1 / 184.9 | 427 / 425 | 12 |
| `mg-b8` | 77.4 / 76.9 | 196.0 / 193.9 | 539 / 426 | 12 |
| `mg-b12` | 74.7 / 74.5 | 198.6 / 199.1 | 450 / 446 | 12 |
| `gcr-s-b16` | 181.3 / 182.1 | 257.4 / 258.3 | 509 / 508 | 125-130 |

On the same field Duet2's whole report (solves and projection) took 16.09 s and our QUDA arm's 47.80 s.

- **What can be said.** QUDA-LapH's solves alone take 4.3 times Duet2's whole report (69.5 s against 16.1 s).
  Its solves alone are also slower than our QUDA arm's whole report, so the scored rival was the harder one.
- **What must be said with it.** Its "projection" re-uploads all 200 eigenvectors to the card in every batch
  (42 to 118 s). With that included its best total is 132 s, 8.2 times Duet2's; that figure is not a like-for-like
  clock and must not be quoted without this sentence.
- **Settings are ours.** Modelled on CLS production inputs and adapted to this lattice. As shipped the program
  has no half-precision option, which is the likely reason our QUDA arm is faster (the same 12 multigrid iterations:
  74 s here against under 48 s there, not isolated by a test). Its authors may know faster settings.
- **Answers not cross-checked on the cluster.** The element-wise comparison with our tables needs numpy, which the
  node lacks; it failed for every setting, as the kit notes said it might. What exists: QUDA-LapH's own true
  residuals (largest 9.99e-11, no failures) and the local 32 x 16^3 match to 5.3e-12 from before.
- **Separate jobs.** The two run jobs shared node gpu21002 with each other and with race jobs, each on its own
  card. Projection and writing use the host and may have been disturbed; solves run on the card.
- **Memory.** Multigrid at batch 16 peaked at 39,331 to 39,811 MiB of the card's 40,960.

## 3 · CPU race (CPU278), one 64-core node per job (2 x AMD EPYC 7452)

Jobs 23681049-23681052. Both programs solve the same 32 inputs to 1e-10 of the full equation, three rounds in
alternating order. `duet` is the entry that counts; the rule fixed before the run is that it must be faster than the
fastest openQCD setting of the same round in "all 32 inputs", in every round.

| Job | `duet` | Fastest openQCD | Ratio, 32 inputs with setup [rounds] | Ratio per input after setup |
|---|---:|---:|---:|---:|
| `em1like` (Em1-like field, distillation inputs) | 8.82 s | 19.88 s `sap` | 0.443 [0.442, 0.449] | 0.428 |
| `em1` (synthetic field) | 8.10 s | 17.82 s `sap3` | 0.455 [0.454, 0.458] | 0.438 |
| `light` | 19.68 s | 38.84 s `deflated` | 0.507 [0.491, 0.511] | **0.680** |
| `charm` | 3.46 s | 6.75 s `sap` | 0.513 [0.512, 0.515] | 0.468 |

- **Won all four.** Every round of every job is below 1.0. Worst error 9.98e-11; every Bismuth answer was
  recomputed by openQCD and every openQCD answer by Bismuth's reference operator.
- **Not half the time everywhere.** Below 0.50 with setup in the two Em1 jobs only. Light and Charm are 0.507 and
  0.513.
- **Long runs on Light are closer.** The 32-input figure charges openQCD's 10.4 s deflation setup once. Per input
  after setup Bismuth needs 0.606 s against 0.890 s, ratio 0.68: for 800 inputs Bismuth would be about 1.5 times
  faster on Light, not 2. For the other three jobs the long-run ratio is better than the 32-input one.
- **A reversal on Light.** CPU264 (17 December) used the same field and the same 32 inputs on 64 cores of
  PLEIADES:
  Bismuth 42.37 s against openQCD 38.52 s, ratio 1.10, and 1.31 against 0.88 s per input after setup. openQCD's
  time today is 38.84 s, so the change is Bismuth's: 42.37 s to 19.68 s.
- **Local estimate.** 0.2 to 0.6 with setup; the cluster landed at 0.44 to 0.51.
- **A lead, not a result.** `duet-2t` (the 64 cores as two teams of 32) was faster again in every job: 0.356,
  0.367, 0.404 and 0.433 with setup, 0.539 per input on Light. It was declared a learning variant before the run
  and uses 14.6 GiB against 7.8 GiB. `duet-d2` was 0.6 to 2.1% slower than `duet` in all four jobs.
- **Limit.** "Light" is a mildly conditioned test system, not a production light quark.

## 4 · Checks made on the returned evidence

- Both archives match the checksums printed by the cluster. The kit manifests inside them are byte-identical to
  the sealed kits (`pleiades-gpu278.tar.gz`, `pleiades-cpu278.tar.gz`), and all 127 GPU kit files match it.
- Every log of the nine GPU jobs matches the checksum recorded when its job ended (384 files). The QUDA tune caches
  are listed there but are left out of the archive on purpose.
- **GPU replay.** The sealed kit's `experiment.py replay` was rerun here on the returned logs, for all three cases.
  Its 137 output lines are identical to the cluster's. This needs Python 3.11 or older: Python 3.12 changed how
  `sum()` rounds, so the tuning figure `proxy_ms` (a sum of four tile times) differs in the last digit
  (16362.803962499998 against 16362.803962500002, measured here with both versions on the same log) and the
  byte-exact receipt check stops with `replay mismatch`. That is rounding, not a changed log; the cluster ran 3.9.
- **CPU report.** The sealed kit's `report.py` was rerun here on the four job logs. Output identical to the
  cluster's.
- All nine GPU jobs and both QUDA-LapH jobs recorded an A100-SXM4-40GB.

## 5 · Limits

- The `em1` fields are ours: three fields from one short Markov chain at the published Em1 parameters
  (trajectories 30, 48, 58), not the group's ensemble. The held-out two are correlated with the tuning field.
- One GPU, one lattice size (48 x 24^3), one time slice per field. Not a production campaign.
- QUDA and QUDA-LapH ran with settings we searched. A developer of either may know a faster one.
- The GPU clock is the resident report. Reading fields, eigenvector generation and file writing are not in it.
- Race jobs shared nodes while they ran, each on its own card and 16 cores: `em1-1` with `light-1` on gpu21001,
  `em1-2` with `light-2` on gpu21003, `charm-1` and `charm-2` with both QUDA-LapH jobs on gpu21002. Duet2 and QUDA
  alternate inside one job, so a neighbour disturbs both; the paired rounds agree to 0.0014, so no effect is visible.

## 6 · Research job collected afterwards

Research job `enginelab` 23720926 (Duet2, Duet3 and Comet side by side on one A100, tuning fields only, unscored)
ran from 15:14 to 15:30 on 20 December and was collected the same day. It changes no verdict above. Whole tile,
times faster than Duet2: Comet 1.18 / 1.21 / 1.12 (Em1-like / Light / Charm), Duet3 1.07 / 1.11 / 1.05; Comet's
INT8 projection makes the tile slower on the A100. Record: `../results-enginelab-20261220/RESULTS.md`.
