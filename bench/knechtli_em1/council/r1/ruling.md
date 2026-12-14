Ruling: BLOCK
Unit: knechtli-bench-report
Round: 1
Blocking: 3

Judge: Claude Fable 5.2, effort high. 14 Dec 2026. Step B of round 1 (at most 3 rounds).
Candidate: `council/candidate_KNECHTLI_BENCH.md`, sha256 `004ebff9...efdc3`, equal to `/home/oussama/bismuth/KNECHTLI_BENCH.md`
at the start and at the end of this ruling. Line numbers below are the candidate's.

**In one paragraph.** No headline number is wrong. The 36 minutes, the 7.9 hours, the 1.9x CPU result, the 46-47x table
result and every cell of section 1 trace to the logs, in all four reports and in my own Step A check. Three classes of
sentence block, because each reproduces on the real files and changes what a reader would quote: a 26x / 22x speed-up
that the logs give as 15x / 19x, an accuracy pass described by a test that did not run, and a count ("every one of the
441 entries") that no file holds. Each fix is a few sentences of report text taken from files that already exist.
Nothing is re-run. Everything else is cheap or a limit and waits for a follow-up.

## Seats and evidence
- Seats: Opus (`opus.md`, 8/10), Neon (`neon.md`, 7/10), Astra on GPT-6.3 (`astra63.md`, 7/10). `astra.md` (GPT-6.2
  Astra, 7/10) is extra evidence, not a seat; its findings count only where I reproduced them.
- Scores are information. I set the grades below; the same class gets one grade whoever raised it.
- Every claim I reran reproduced (reading, grep and arithmetic only; no script, build, benchmark or GPU use). Not rerun
  by me, and marked so where used: the operator algebra behind Astra's finding 5, the host checks Opus made (`gdb`,
  `/proc`), and Neon's `cuobjdump` reading.
- Outcome read: each seat read the whole report as a user first (their focus step 1) and reported on it, so I added
  none of my own. I read the candidate once in full to rule.
- **`brief_astra63.md`.** Not seen at Step A. Its sha256 (`86f4f739...`) matches `brief_r1_v2.sha256`, and
  `brief_astra63.diff` shows 8 changed lines in 4 places, all of them the report and scratch paths
  (`astra` -> `astra63`). Accepted as equal to the passed `brief_astra.md`.

### Did the GPT-6.3 Astra report read `astra.md`? Likenesses, none decisive; not proved
- **What looks alike, and a lead will see at once:** the same opening shape (what survives, then "three conclusions"),
  the same path letters (R, B, C, H, G), the first three findings in the same order with the same P1 grade and nearly
  the same main-case tags, and the same cited lines (`dirac_gpu.cu:1297`, `ms4.c:523-530`, the harness `865-879`,
  `complex.rs:1035-1047` and `1018/1098`, 3,596,124,912 bytes).
- **Why that does not decide:** same model family, same brief, same files. A line number is a fact, and two honest
  readers cite the same one. The brief fixes the report's order (P1 first) and its tags.
- **What speaks for independence:**
  - Wording: 6 shared 8-word runs that are not quotes of the candidate or the brief. Opus and Neon, who could not
    see each other, share 6 as well. The shared runs are finding-format words ("main case 5 input real contradicted").
  - Content: `astra.md` has 7 findings that `astra63.md` lacks (the same-slice gamma-5 check, the throttle count, the
    CI campaign, the full-vector metric, the 180 s cooling time-out, the plaquette in (e), the word list). A copy would
    not drop reproducible findings. `astra63.md` has 4 the older report lacks (5, 13, 14, 15).
  - Method: different commands (`nl -ba | sed` and `grep` against `rg`), different log files for the same facts
    (`..._gpu_r2.log` against `..._bismuth_r1.log`), a different search list.
- **Timing, which does not decide either:** by file times, `astra63.md` landed about 6 minutes after its brief was
  written, `astra.md` about 10, Neon 13 and Opus 18. Both Astra runs used fast mode.
- **Limit:** I compared the two reports. I looked for the member's command log in today's Codex session folder and
  found no file that names `astra63.md`, so I have not seen its commands. The lead can settle it by reading the child
  thread for any read of `r1/astra.md`. No ruling below rests on the answer: each block was raised by Opus and Neon
  too, and I reproduced each on the files.

## Blocking findings

### B1. The 26x / 22x GPU-against-openQCD ratios use the GPU's inner solver timer (P2, block)
Raised by: Opus F1 (P2), Neon F1 (P1), Astra F1 (P1), `astra.md` 1 (P1). `INPUT: real`, contradicted. Reproduced.
- Report, lines 178-181: after giving 27.8 / 143.6 ms "of GPU time" and 48.6 / 164.2 ms "counting the host copies",
  it says "That is 26x (charm) and 22x (light...) faster than openQCD on 24 cores."
- Logs: `results/s2_bismuth_cpu_per_charm_nev200.log:7` (`ms_per_rhs_wall=48.56 ms_per_rhs_device=27.84`),
  `results/s2_bismuth_cpu_per_light_nev200.log:7` (164.24 / 143.59), openQCD 0.736 s and 3.17 s per source
  (`results/ms4/per_charm_sap/log/Em1Per_.ms4.log:49`, `results/ms4/per_light_dfl/log/Em1Per_.ms4.log:69`).
- Arithmetic: 736 / 27.84 = 26.4 and 3170 / 143.59 = 22.1; 736 / 48.56 = **15.2** and 3170 / 164.24 = **19.3**.
- What the 27.8 ms timer covers: `bismuth-4c86b70/gpu/dirac_gpu.cu:1129` to `:1272`, inside `solve_schur_dev_locked`
  only. The steps before and after it in `solve_full_dev_locked` (`:1295-1303`: right-hand-side preparation, odd-site
  reconstruction, the full 64-bit residual) and both host copies (`:1321-1323`) are outside it. openQCD's figure is
  wall time around its whole `solve_dirac` (`openqcd/openQCD-2.4.3/main/ms4.c:523-530`).
- Why it blocks: 26x is the largest speed-up in the report and a reader would quote it, where time against time gives
  15x. `owner_task.txt:17` asks for every real step in the wall time, and the brief's principle for every comparison
  to state its scope. Grade P2, not P1: the headline ratios (13x and 18x, with
  projection) are right.
- **Fix, two places (the same number read the same way):**
  - Line 180, replace the sentence "That is 26× ... on 24 cores.":

    > Against openQCD on 24 cores (deflated solver for light), the whole GPU call including those copies is 15× (charm)
    > and 19× (light) faster. The GPU-time figures alone would give 26× and 22×, but they time only the GPU's inner
    > solver: preparing the right-hand side, rebuilding the odd sites, the residual check and the transfers are outside
    > that timer, while openQCD's time covers its whole solve.

  - Lines 147-148, replace from "**The 200-vector basis costs as much as the solves.**" to "is therefore projection
    and data movement.":

    > **The 200-vector basis probably costs about as much as the solves (estimate).** On the GPU, the inner solver
    > alone takes 27.8 ms per equation for the same charm solves (Stage 2, M). The other half of the 56 ms slice is
    > source building, odd-site reconstruction, the residual check, projection and data movement.

    The line "Two causes (estimates, not measured separately):" and its two bullets stay.
- Checks that are red today (`grep -c -F` on `KNECHTLI_BENCH.md`): "That is 26×" gives 1 and
  "the same charm solves without projection take" gives 1. Both must give 0, and "15×" must appear in section 4.

### B2. The batch's accuracy pass is described by a test that did not run (P2, block)
Raised by: Opus F9 (P3), Neon F2 (P1), Astra F3 (P1), `astra.md` 3 (P1). `INPUT: real`, contradicted (the test) and
unsupported (the entries' sizes). Reproduced. The brief lists the floor as "already disclosed"; the disclosure itself is
inaccurate, which the brief keeps in scope.
- Report, lines 215-217: "These entries are pure cancellation noise, below 1e-15 of the table's largest entry. With
  that stated absolute floor, **0 failures for every engine**." Line 250 repeats "cancellation-noise entries".
- The test that ran, `bismuth-4c86b70/src/bin/bench_knechtli_em1.rs:868-877`:
  - `scale` is the largest entry of the **whole 6-table batch** (all 2,646 reference entries), logged as
    `table_scale=3.981e-4`. No log gives each batch table's own largest entry. The one per-table size on disk is the
    single table's (sink time 24, `table_scale=1.333e-7`, `results/s3_single_n800_gpu_r1.log:1`), about 3,000 times
    smaller. If the batch's sink-24 table is of that size (my inference), its allowance is about 3e-12 of its own
    largest entry, not 1e-15.
  - A failure is `d > 1e-12 * m + 1e-15 * scale`. The floor is added to the allowed **difference**. It says nothing
    about the entry being smaller than the floor.
- The entries' sizes are logged nowhere (my search over `results/`, `logs/`, the harness and both scripts: no match
  for `cancel`, `qualif`, `1e-8`). What the logs do bound: `fails_vs_mkl=0` with `max_rel_vs_mkl=4.136e-12`
  (`results/s3_batch6_n800_gpu_r1.log:1`) allows that entry to be as large as 1.27e-7, which is 3e-4 of the batch
  maximum (Neon's arithmetic, repeated: 3.981e-19 / 3.136e-12).
- My own inference, labelled as such: two engines that agree on an entry to 4e-12 of its size have both computed it.
  An entry that was rounding noise would differ between engines by about its own size.
- Second place, lines 235-236: "oneMKL returns rounding noise for those components, and both answers agree to 1e-12
  of each entry's size". The components were not logged either, and the agreement holds for the single table
  (`max_rel_vs_mkl=6.542e-14`) but not the batch: Bismuth CPU has 2 entries above it, the largest 3.432e-12
  (`results/s3_batch6_n800_bismuth_r1.log:1`).
- Why it blocks: whether the 1e-12 target was met is what a reader quotes from this section, and the report explains
  the misses away with a statement the files do not hold. The strict counts in the report (2, 3, 3-5; 4.1e-12) are
  right and stay. The owner's own requirement, all 441 entries of the single table within 1e-12, is met and stays.
- **Fix, three places:**
  - Lines 216-217, replace from "These entries are pure cancellation noise" to the end of the bullet:

    > The harness did not log how large these entries are. Its pass test allows a difference of 1e-12 of the entry
    > plus 1e-15 of the largest entry in the whole 6-table batch (3.98e-4, an absolute allowance of about 4e-19).
    > Under that combined test there are **0 failures for every engine**.

  - Line 250, replace "4.1e-12 on cancellation-noise entries of the batch (0 failures with floor)":

    > 4.1e-12 on 2 to 5 entries of the 6-table batch (0 failures under the harness's combined test, section 5)

  - Lines 235-236, replace the sentence "The precision it buys is small here: ... of each entry's size.":

    > The precision it buys looks small here: on the single table Bismuth CPU and oneMKL agree to 1e-12 of each
    > entry's size (largest difference 6.5e-14), and in the 6-table batch 2 of 2,646 entries differ by more, up to
    > 3.4e-12. The cancelled components themselves were not logged.

- Check that is red today: `grep -c -F "noise" KNECHTLI_BENCH.md` gives 3 (lines 216, 235, 250); it must give 0.

### B3. "Every one of the 441 entries has such a component" has no file, and its test is not the safeguard's (P2, block)
Raised by: Opus F2 (P2), Neon F4 (P2), Astra F4 (P2), `astra.md` 4 (P2). `INPUT: real`, unsupported, and contradicted
on the test. Reproduced.
- Report: line 16 ("in these tables every one of the 441 entries has such a component"), lines 226-227 (fact 1: "more
  than 10^8 times smaller than the largest entry ... real up to rounding by symmetry, so all 441 qualify"), line 58
  ("no cancelling components, so Bismuth's safeguard never runs"), line 59 ("data without cancellation"), line 230
  (fact 3: "have no such components").
- No file holds a count: the harness prints `max_rel`, `max_abs`, `table_scale` and counts of differences
  (`bench_knechtli_em1.rs:868-879`), no component sizes and no trigger count. Search as in B2: no match.
- The stated test is not the code's. `/home/oussama/bismuth/src/complex.rs:1041` and `:1045` re-sum a component when it
  is at most 1e-11 of **that entry's own product bound** (`bre`, `bim`, `b3`, lines 1038-1040). The report tests
  against 1e-8 of the table's largest entry. So "so all 441 qualify" would not follow even from a measured count.
- One log line speaks against "to rounding" for the single table: its reverse perambulator meets the gamma-5 relation
  only to 1.045e-8 (`results/s3_prep_nev200.log:2`). Nothing on disk shows what that leaves under the 1e-11 trigger.
- Why it blocks: it stands in the opening paragraph as a measured fact about these tables and carries the report's
  explanation of its most surprising result. The cause is labelled "inferred, not profiled"; this evidence for it is
  not labelled at all. The 46-47x result itself is measured and stays, and so do facts 2 and 4.
- **Fix: either name the file that holds the count and state the safeguard's own test, or reword the six places:**
  - Lines 16-17, end the sentence after "cancelled to almost nothing." and replace "and in these tables every one of
    the 441 entries has such a component (section 5)." with:

    > The run did not count how many of the 441 entries trigger it (section 5).

  - Lines 226-227, replace fact 1:

    > 1. We expect symmetry to make one component (real or imaginary) of these entries cancel, which is the case the
    >    safeguard re-sums. That was not checked: the run logged neither those components nor how many entries met
    >    the safeguard's trigger (a component at most 1e-11 of that entry's own product bound).

  - Line 223, replace "Four facts point to" with "Three facts and one untested expectation point to" (fact 1 is the
    expectation once reworded).
  - Lines 57-58, replace "These random inputs have no cancelling components, so Bismuth's safeguard never runs
    (section 5).":

    > We do not expect random inputs to produce cancelling components, so the safeguard should seldom re-sum
    > anything here (not counted; section 5).

  - Line 59, replace "on data without cancellation" with "on random data".
  - Line 230, replace fact 3:

    > 3. With the random 1,300 inputs, where we expect no such cancellation, Bismuth CPU is the fastest engine.

- Checks that are red today (`grep -c -F`): "every one of the 441 entries has such a component", "so all 441
  qualify", "safeguard never runs", "data without cancellation", "no such components" and "Four facts point to" give
  1 each; all must give 0. If the lead names a file instead, the round-2 members read that file.

## Every finding, one line each
Grade is mine. Class: block, limit (constructed, or outside what the files can settle), invariant, cheap (real, but
precision or polish).

| # | Finding | Raised by (their grade) | Grade | Class | Reason |
|---|---|---|---|---|---|
| 1 | 26x / 22x use the inner solver timer | Opus F1 (P2), Neon F1 (P1), Astra F1 (P1), astra.md 1 | P2 | **block** | B1; 15x / 19x on the logs |
| 2 | Batch floor and "pure cancellation noise" | Opus F9 (P3), Neon F2 (P1), Astra F3 (P1), astra.md 3 | P2 | **block** | B2; the test is batch-wide and additive, the sizes are not logged |
| 3 | "Every one of the 441 entries", "never runs" | Opus F2 (P2), Neon F4 (P2), Astra F4 (P2), astra.md 4 | P2 | **block** | B3; no file, and not the safeguard's test |
| 4 | "Real up to rounding by symmetry" is wrong for some operator pairs | Astra F5 (P2) | P3 | limit, closed by B3 | Not reproduced: I read that the three operator families differ in symmetry (`bench_knechtli_em1.rs:487-513`) and did not derive which entries are real. It cannot block alone. B3's text removes the sentence |
| 5 | "Roughly 5% margin" behind the tie | Opus F10 (P3), Astra F2 (P1), astra.md 2 | P3 | cheap | No margin was measured: rounds spread under 2% and the GPU led in all 3 (91.3-91.8 against 95.1-96.9 ms). The quoted conclusion would not change: Opus's own smallest fix still ends "treat it as a tie". The wording errs against the report's own product, and both measured figures stand beside it. Follow-up 1 |
| 6 | Stage 3 "about 40 min" is 15 min 49 s | Opus F3 (P3), Neon F3 (P2), Astra F9 (P2), astra.md 11 | P3 | cheap | `runlog.txt:96,311`; a comment in the reproduce box, not a result |
| 7 | Throttle events "in every CPU leg" | Opus F4 (P3), astra.md 7 | P3 | cheap | The 800-size Bismuth CPU table units recorded 0 (6 of 6, my subtraction); the ranges are right for Stage 2 |
| 8 | GPU cell formulas omit the set-up term | Opus F6, Neon F8, Astra F12, astra.md 14 (all P3) | P3 | cheap | `project.py:27-29`; 35.83 against the printed 35.9; "about 36 minutes" stands |
| 9 | SM clock 2,865 MHz, logs reach 2,887 | Opus F11 (P3), Neon F7 (P3), Astra F7 (P2), astra.md 13 | P3 | cheap | 3 of 4 Stage 2 logs; nobody quotes it |
| 10 | GPU build flags not in the build logs | Opus F7 (P3), Astra F11 (P2), astra.md 10, Neon (outside) | P3 | cheap | `build-dirac-gpu.log` is "rc=0", the other is empty; "recorded" needs its source |
| 11 | 16,303 MiB and 62 GiB have no log | Opus F13 (P3), Astra F10 (P2), astra.md 12, Neon (not checkable) | P3 | cheap | hardware totals; no conclusion rests on them |
| 12 | Dynamic engine's VmHWM missing | Opus F12 (P3) | P3 | cheap | 1,114 MiB is logged (`summarize.out`) and absent from line 220 |
| 13 | Same-slice gamma-5 check is a block against itself; open light 2.1e-12 left out | Neon F6 (P3), astra.md 6 | P3 | cheap | `bench_knechtli_em1.rs:310` (`&bt, &bt`); the ledger's range still holds |
| 14 | CI campaign details have no file | Neon F5 (P2), astra.md 8; Astra (not checkable) | P3 | cheap + limit | Expected at Step A. No number rests on the details; the 2.7x and the times are logged. Known limit 4, follow-up 8 |
| 15 | Stage 1 first batch not timed on its own | Astra F6 (P2), astra.md 5 | P3 | cheap | The report says "in Stage 2" as written, and gives cold and warm slices and the set-up times separately |
| 16 | "Every stage ... read these same two files" | Astra F8 (P2), astra.md 9 | P3 | cheap | Stage 3 read the periodic file only (`s3_prep_nev200.log:1`) |
| 17 | OpenBLAS 7.2e-14 is the reported mode; the other is 9.0e-14 | Astra F13 (P3) | P3 | cheap | both far inside 1e-12 |
| 18 | "Example deflation settings" were adapted | Astra F14 (P3) | P3 | cheap | kappa and a block size differ from the example file |
| 19 | "gdb is not installed", "installing ... not allowed" have no file | Astra F15 (P3) | P3 | limit | facts about the host, outside the run's logs; Opus checked `gdb` on the host |
| 20 | `data/` is 3.60 GB (3.35 GiB), not 3.4 GB | Astra F16 (P3), astra.md 17 | P3 | cheap | 3,596,124,912 bytes |
| 21 | Opening's light range "depending on which solver" | Opus F5 (P3, constructed) | P3 | limit | true as written |
| 22 | Other commits changed the table path after the 62.5 ms record | Opus F8 (P3, constructed) | P3 | limit | the cause is labelled inferred; known limit 6 |
| 23 | Full-vector "relative agreement" is the max-entry metric | astra.md 15 | P3 | cheap | the per-vector norm reaches 5.9e-10; the stated miss of 1e-12 stands |
| 24 | The 55 C wait times out after 180 s | astra.md 16 | P3 | cheap | 2 units started warmer (65 and 58 C): one discarded, one a retried first attempt |
| 25 | Box (e) gives the periodic plaquette only | astra.md 18 | P3 | cheap | line 112 gives both |
| 26 | "Plaquette" and "clover coefficient" are not in the word list | astra.md 19 | P3 | cheap | the owner asked for no unexplained jargon; section 8 has neither |
| 27 | Box (h): "each kept unit's outside load is recorded", Stage 1 has none | astra.md 8 (part) | P3 | cheap | the ledger says so itself (line 253) |

No finding is an invariant: nothing here is real only under a counterfactual.

Not findings, by the brief: the outside-world facts each seat listed under "Not checkable locally"; Opus's two
"Outside this review" notes on the runner (an `rc=127` attempt retried as contaminated; `summarize.out` not marking
kept contaminated units), which change no sentence of the report.

My Step A notes, closed: the GPU formula is row 8; the CI sentence is row 14; the combined-share table and its bullets
were recomputed by three seats (all cells match); the home-folder path in sections 2 and 9 and the other tenant's test
module name were raised by no member and are the owner's choice, listed as follow-up 8.

## Known limits (carried to the owner with the ruling)
1. Outside-world facts are not verified (the papers' counts and sizes, JUPITER's hardware, QUDA's standing).
2. The review traces the report to the logs and the harness code. It recomputes nothing from `data/`.
3. The repository gate was not run for the review; the change is one untracked Markdown file.
4. The other tenant's CI campaign (its shards, services and start times) is the lead's live observation. No file
   records it. Stage 1's quiet-host evidence on disk is its load average at start and end (1.35 and 2.49).
5. How many table entries trigger the safeguard was not measured, for the real tables or the 1,300 control.
6. The cause of Bismuth CPU's slow tables stays an inference. Other commits changed the same code after the 62.5 ms
   record, and that record used a small reconstructed lattice.
7. The device totals (16,303 MiB, 62 GiB) and the GPU build command are not in the run's logs.
8. The first 16-equation batch inside a Stage 1 slice was not timed on its own; the 1.33 / 0.78 s pair is Stage 2.
9. The "tie" between the GPU and oneMKL is a judgement: the GPU was 4.1% and 5.3% faster in this harness, and the
   suspected vendor overhead that would close the gap was not measured.
10. How the time outside the GPU's inner solver splits between reconstruction, the residual check, projection and
    transfers was not measured.

## Follow-up list (cheap; not part of this unit's repair)
Each is a text change from a file that exists. They wait for a follow-up, or for the owner's word to fold them in.
1. Lines 14, 50-52, 78: replace "margin" by what was measured (GPU 4.1% faster single, 5.3% batch, in all 3 rounds)
   and call the 5% vendor overhead suspected, not measured.
2. Line 309: "about 16 min" (plus 18 s of preparation when the inputs are missing).
3. Line 252: scope the throttle sentence to Stage 2; in Stage 3 the 800-size Bismuth CPU units recorded none.
4. Lines 30-31: print "2.2 s set-up + 48 × 44.8 s" and "2.1 s set-up + 48 × 138.8 s", as `project.out` does.
5. Line 251: 2,887 MHz. Line 315: 3.6 GB. Line 220: add the dynamic engine, 1,114 MiB.
6. Lines 196-198: the same-slice check compares a block with itself; add open light 2.1e-12. Line 112: Stage 3 read
   the periodic file only. Line 193: name the metric. Line 270: say "periodic". Line 213: OpenBLAS 9.0e-14 in its other
   mode. Lines 276-277: "based on the example".
7. Lines 87-88 and 157, 245: give the source of the build flags and of the device totals, or drop "recorded" and the
   exact totals.
8. Lines 104-107 and 253: mark the CI details as seen live and not logged. The owner decides whether a report meant
   for others names another tenant's test module and prints the home-folder path.
9. Section 8: add "plaquette" and "clover coefficient". Line 99: the wait is at most 180 s. Line 280: except Stage 1.

## Round 2 scope (for the lead to paste into the members' brief)
Round 2 reviews only the repair of B1, B2 and B3: the changed sentences at lines 16-17, 57-59, 147-148, 178-181,
215-217, 223-230, 235-236 and 250 of `KNECHTLI_BENCH.md` (round-1 line numbers), and nothing else in the report. For each changed sentence,
check it against the log or code line the round-1 ruling cites, and check that no other sentence of the report now
contradicts it. Your own open round-1 findings may be restated only if the repair made them worse. Findings outside
those sentences are cheap or limits unless the repair caused them. Nothing is re-run; the rules for this server are
unchanged. Report: score, round 2, findings on the changed text only.

## Member notes (information)
- Opus: its grades held on 12 of 13; it graded the batch-floor class one step low (P3, ruled P2 and blocking).
- Neon: one step high on 4 of 8 (F1, F2, F3, F5); every citation I opened exists; it alone among the seats read the
  same-slice gamma-5 call.
- Astra (GPT-6.3): three P1, two of them one step high and the margin finding two steps high; six P2 that I grade P3;
  it alone read the operator construction (finding 5) and the Stage 3 input (finding 8).
- GPT-6.2 Astra (extra evidence): 19 findings, the same three P1; 7 reproducible findings the newer report lacks.
