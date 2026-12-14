Ruling: PASS
Unit: knechtli-bench-report
Round: 2
Blocking: 0

Judge: Claude Fable 5.2, effort high. 14 Dec 2026. Step B of round 2 (at most 3 rounds). This is the pass round.
Candidate: `council/candidate_r2_KNECHTLI_BENCH.md`, sha256 `0e7b50e8...dbd04`, equal to
`/home/oussama/bismuth/KNECHTLI_BENCH.md` at the start and at the end of this ruling. Line numbers below are the
round-2 candidate's unless marked.

**In one paragraph.** The repairs of B1, B2 and B3 hold. Every number in the repaired sentences matches the logs and
the code, in all three reports and in my own reruns, and no other sentence of the report contradicts them. Four
findings came back, all P3, and none blocks. The report is frozen as it stands: the lead changes nothing in it. One
cell stays less exact than it could be, and it is my own round-1 text: the ledger's "4.1e-12 on 2 to 5 entries"
(line 258). Read it as section 5 states it (lines 219-220): 4.1e-12 is the largest difference in the batch, and 2 to 5
is how many entries exceed 1e-12, depending on the engine. The better wording is follow-up 10.

## Council review
Rounds: 2 · Judge: PASS (round 2)
| Member | Round 1 | Round 2 |
| --- | --- | --- |
| Claude Opus | 8/10 | 9/10 |
| Gemini Neon | 7/10 | 9/10 |
| GPT Astra | 7/10 | 9/10 |

Judge by round: round 1 BLOCK (3 blocking), round 2 PASS (0 blocking). Scores are information.

## Seats and evidence
| Seat | Model | Report | sha256 | Score | Findings |
|---|---|---|---|---|---|
| Opus | Claude Opus 5.5, effort high | `council/r2/opus.md` | `4209bfb1...18241` | 9/10 | 3 P3 |
| Neon | Gemini 4 Neon, thought_level high | `council/r2/neon.md` | `2ac365c4...78c64` | 9/10 | none |
| Astra | GPT-6.3 Astra, reasoningEffort high, priority | `council/r2/astra.md` | `baaf053a...eaf43` | 9/10 | 1 P3 |

- The four briefs still carry the hashes of my Step A re-check PASS (`brief_r2_v2.sha256`, recomputed now).
- The repair is still 40 changed lines (16 removed, 24 added, plain `diff`): ten diff hunks, all inside the line
  map's eight ranges.
- The repository is at `e7d156f` with the one untracked file. `src/complex.rs` is the same at the run's commit
  `4c86b70` and at HEAD (`git diff --quiet`, exit 0), so the safeguard read below is the one that ran.
- I read, grepped and did arithmetic. Nothing was run, built or benchmarked, and no GPU was used.

## Every finding, one line each
Grade is mine. One class gets one grade and one label, whoever raised it.

| # | Finding | Raised by (their grade, label) | Grade | Label | Class | Reason |
|---|---|---|---|---|---|---|
| 1 | Line 258: "4.1e-12 on 2 to 5 entries" ties the count to the maximum | Opus F1 (P3, constructed), Astra 1 (P3, real, contradicted) | P3 | real, contradicted; reproduced | cheap | Both numbers are right and no conclusion moves. Follow-up 10 |
| 2 | Line 234: the trigger wording is exact for the real part only | Opus F2 (P3, constructed) | P3 | constructed | cheap | The sentence is not false: both bounds are the entry's own. Follow-up 11 |
| 3 | Line 147: the bold lead is not derived from the sentence after it | Opus F3 (P3, constructed) | P3 | constructed | limit | Labelled an estimate; no file splits that half. Known limit 10. Follow-up 12 |
| 4 | Lines 142-143 and 180 keep the older names "GPU compute" and "of GPU time" | Opus (a note, not a finding) | P3 | not in scope | cheap | Unchanged lines; line 182 explains the timer in place. Follow-up 13 |

No finding is a block or an invariant.

### 1. Line 258, my own round-1 text (B2's replacement for the ledger cell)
- **Reproduced.** `rel_gt_1e-12_no_floor` and `max_rel_vs_mkl` in all 22 `results/s3_batch6_n800_*.log` files
  (18 compared, 4 of the reference against itself), the same in every round:

  | Engine and mode | Entries above 1e-12 | Largest difference |
  |---|---:|---:|
  | Bismuth CPU | 2 | 3.432e-12 |
  | Bismuth GPU | 2 | 4.136e-12 |
  | Bismuth dynamic | 2 | 4.136e-12 |
  | oneMKL, other threading mode | 3 | 2.404e-12 |
  | OpenBLAS, one mode | 3 | 3.538e-12 |
  | OpenBLAS, other mode | 5 | 3.914e-12 |

  All have `fails_vs_mkl=0`, `nonfinite=0` and `table_scale=3.981e-4`.
- **The label is `real`, contradicted.** As written, the cell puts 4.1e-12 on the entries of every run it counts,
  and the five-entry run reached 3.914e-12. That is a conflict with a file on disk, by the definition in the brief.
  Astra's label holds. Opus's `constructed` is one step soft on the label; its grade, P3, holds. The cell's heading
  ("Largest ... difference") makes the intended reading likely, which is why the grade is P3.
- **Why it does not block.** A finding the repair caused and that reproduces still needs a changed result to block.
  Here the maximum, the counts and the pass result all stand, and lines 219-220 state the same facts exactly. The
  strict reading gives 4.1e-12 where three of the six rows have 3.9e-12, 3.5e-12 and 3.4e-12 and one has 2.4e-12:
  the same order of magnitude, and no conclusion of the report rests on the difference.
- **What I did wrong.** My replacement joined two things that section 5 keeps apart, a maximum and a count, in one
  phrase. Both seats that read the logs per engine saw it.

### 2. Line 234, also my own round-1 text (B3's fact 1)
`/home/oussama/bismuth/src/complex.rs:1041` re-sums the real part when it is at most 1e-11 of `bre`. Line 1045
re-sums the imaginary part when it is at most 1e-11 of `bim` or of `b3`, the larger of the two (`:1040`). Both are
bounds of that entry, so "that entry's own product bound" is true and less exact. The sentence says nothing was
counted, so no number rests on it.

### 3. Line 147, ruled once as promised at Step A
- The repair made the claim weaker than round 1's, not stronger: "costs as much" became "probably costs about as
  much ... (estimate)", and the body now names five steps where it named two. The finding is not caused by the repair.
- No file contradicts the lead. 55.98 ms per equation (Stage 1, `results/s1_gpu_per_charm_nev200.log:6`) less
  27.84 ms (Stage 2 inner solver, `results/s2_bismuth_cpu_per_charm_nev200.log:7`) leaves 28.1 ms for the five steps.
- Opus's bound of 20.7 ms (48.56 less 27.84) is a subtraction inside Stage 2, whose whole call copies full solution
  vectors to the host. Stage 1 copies only the compact perambulators. The two are different pipelines, so the
  20.7 ms does not carry over to Stage 1 and does not bound the basis share there.
- The split was not measured. That is known limit 10, unchanged.

## What held, and whose run each line is
"Mine" is read or computed by me in this round unless marked round 1.

| Round-2 lines | Repair | Held on | Whose run |
|---|---|---|---|
| 16-17 | B3 | The harness prints no trigger count and no component size (`bench_knechtli_em1.rs:868-879`) | mine; all three seats |
| 57-59 | B3 | Expectations, marked "not counted". The 1,300 timings and the HANDOFF record are round-1 numbers the repair did not touch | Neon and Astra (the timings and `HANDOFF.md:60`); I opened one of the 19 logs of that size |
| 147-149 | B1 | 27.84 ms and 55.98 ms per equation | mine; all three seats |
| 179-185 | B1 | 736 / 48.56 = 15.2 and 3170 / 164.24 = 19.3; 26.4 and 22.1 on the inner timer alone | the two Stage 2 lines and the arithmetic are mine; the openQCD lines and the timer's reach in `dirac_gpu.cu` are mine from round 1, and all three seats this round |
| 219-223 | B2 | `d > 1e-12 * m + 1e-15 * scale`, `scale` the largest of the whole reference batch; 1e-15 × 3.981e-4 = 3.98e-19; 0 failures | mine (all 22 batch logs); all three seats |
| 229-237 | B3 | The trigger at `complex.rs:1038-1045`; "three facts and one expectation" matches the four items | mine; all three seats. Fact 3's ranking: the seats |
| 242-244 | B2 | Single table, Bismuth CPU 6.542e-14 with 0 above 1e-12; batch, 2 of 2,646 up to 3.432e-12 | mine (single: round 1 of 3 only; batch: all rounds); Opus and Neon read all three single rounds |
| 258 | B2 | GPU 1.229e-13 on the single table; batch as in the table above | mine (single: round 1 of 3 only); finding 1 |

- **No other sentence contradicts the repair.** My sweep of the whole candidate for the repaired ideas (floor,
  cancel, safeguard, inner solver, GPU time, the six ratios, the five repaired numbers) finds them only in the
  repaired sentences and in lines that agree: 15, 70, 73, 185, 216, 230, 241 and the word list at 302. Line 281
  ("The 1,300 × 1,300 row uses random matrices") agrees with lines 57-59 and 237.
- **Neon found nothing, and I give that no weight alone.** Its report says "15 removed lines, 23 added lines"; the
  plain diff gives 16 and 24, as its brief states. Its citations I opened exist. "Held" above rests on my reruns and
  on the other two seats.

## Not verified by me
- The openQCD log lines and the `dirac_gpu.cu` timer lines were not opened again this round. I read them in round 1.
- When the members started. The reports landed 2 to 4 minutes after my Step A re-check PASS. The briefs carry the
  passed hashes, and Opus states its own brief's hash, so the answer cannot change the ruling.
- The members' own probes beyond the greps I repeated.

## Known limits (carried to the owner with the ruling; the same ten as round 1, with 5 and 10 reworded)
1. Outside-world facts are not verified (the papers' counts and sizes, JUPITER's hardware, QUDA's standing).
2. The review traces the report to the logs and the harness code. It recomputes nothing from `data/`.
3. The repository gate was not run for the review; the change is one untracked Markdown file.
4. The other tenant's CI campaign (its shards, services and start times) is the lead's live observation. No file
   records it. Stage 1's quiet-host evidence on disk is its load average at start and end (1.35 and 2.49).
5. How many table entries trigger the safeguard was not measured, for the real tables or the 1,300 control. The
   report now says so itself (lines 16, 58, 233).
6. The cause of Bismuth CPU's slow tables stays an inference. Other commits changed the same code after the 62.5 ms
   record, and that record used a small reconstructed lattice.
7. The device totals (16,303 MiB, 62 GiB) and the GPU build command are not in the run's logs.
8. The first 16-equation batch inside a Stage 1 slice was not timed on its own; the 1.33 / 0.78 s pair is Stage 2.
9. The "tie" between the GPU and oneMKL is a judgement: the GPU was 4.1% and 5.3% faster in this harness, and the
   suspected vendor overhead that would close the gap was not measured.
10. How the time outside the GPU's inner solver splits between source building, reconstruction, the residual check,
    projection and transfers was not measured. The lead sentence at line 147 is an estimate and says so.

## Follow-up list (cheap; not part of this unit)
Nothing here is applied now. Each is a text change from a file that exists, for a follow-up unit or the owner's word.
Items 1 to 9 are round 1's, with their lines moved to the round-2 candidate (each of the 32 lines checked equal in
both candidates by script). Items 10 to 13 are new.

1. Lines 14, 50-52, 78: replace "margin" by what was measured (GPU 4.1% faster single, 5.3% batch, in all 3 rounds)
   and call the 5% vendor overhead suspected, not measured.
2. Line 317: "about 16 min" (plus 18 s of preparation when the inputs are missing).
3. Line 260: scope the throttle sentence to Stage 2; in Stage 3 the 800-size Bismuth CPU units recorded none.
4. Lines 30-31: print "2.2 s set-up + 48 × 44.8 s" and "2.1 s set-up + 48 × 138.8 s", as `project.out` does.
5. Line 259: 2,887 MHz. Line 323: 3.6 GB. Line 226: add the dynamic engine, 1,114 MiB.
6. Lines 200-202: the same-slice check compares a block with itself; add open light 2.1e-12. Line 112: Stage 3 read
   the periodic file only. Line 197: name the metric. Line 278: say "periodic". Line 217: OpenBLAS 9.0e-14 in its other
   mode. Lines 284-285: "based on the example".
7. Lines 87-88 and 158, 253: give the source of the build flags and of the device totals, or drop "recorded" and the
   exact totals.
8. Lines 104-107 and 261: mark the CI details as seen live and not logged. The owner decides whether a report meant
   for others names another tenant's test module and prints the home-folder path.
9. Section 8: add "plaquette" and "clover coefficient". Line 99: the wait is at most 180 s. Line 288: except Stage 1.
10. **Line 258 (finding 1).** Replace "4.1e-12 on 2 to 5 entries of the 6-table batch" with:

    > largest 4.1e-12 in the 6-table batch, where 2 to 5 entries exceed 1e-12 depending on the engine and its
    > threading mode

    Checked against the six rows of the table above: the largest is 4.136e-12, and every compared engine and mode has
    between 2 and 5. The bracket after it stays. Opus's and Astra's own wordings say the same and would also do.
11. **Line 234 (finding 2).** Opus's text: "(a component at most 1e-11 of that entry's own product bound; for the
    imaginary part, of the larger of its two bounds)". Checked against `complex.rs:1040-1045`: with `bim` no larger
    than `b3`, the two imaginary tests reduce to the one against `b3`.
12. **Line 149 (finding 3).** Optional, Opus's text: add "(the split of the other half was not measured)" after
    "data movement".
13. **Lines 142-143 and 180.** Optional: call the 0.445 s and the 27.8 / 143.6 ms "the inner solver's timer", as
    line 182 does.

## What happens now
- The unit is finished. The lead changes nothing in `KNECHTLI_BENCH.md` and starts no round 3.
- The owner gets this ruling with the ten known limits and the follow-up list. Folding any follow-up item into the
  report is the owner's word, and a new small unit.
- If the report changes for any other reason, this PASS covers sha256 `0e7b50e8...dbd04` only.

## Member notes (information)
- Opus: three P3, all grades held. It labelled all three `constructed`; on the line-258 cell that label is one step
  soft. It alone read the trigger's second clause and checked that the safeguard file is unchanged since the run's
  commit.
- Astra (GPT-6.3): one finding, P3; grade and label both held, and no grade a step high this round.
- Neon: no finding; a wrong line count (15 and 23 for 16 and 24), the same slip as the lead's first count; every
  range it lists as true is true by my reruns.
