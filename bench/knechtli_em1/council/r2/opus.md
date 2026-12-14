Score: 9/10
Round: 2

Reviewer: Opus 5.5. This review is read-only: I re-ran nothing and ran no cargo, benchmark, GPU or openQCD.
- **Brief:** `council/r2/brief_opus.md`, sha256 `7dcdacc8…2e2ea` (verified).
- **Candidate:** `council/candidate_r2_KNECHTLI_BENCH.md`, sha256 `0e7b50e8…9dbd04` (verified). It is identical to
  `/home/oussama/bismuth/KNECHTLI_BENCH.md`.

**Verdict: no blocking finding.** All three repairs (B1, B2, B3) hold:
- Each one is the judge's replacement text, word for word.
- Every number in the repaired text traces to the log or code line the ruling cites.
- No other sentence in the report now contradicts them.

There are three P3 wording findings. None of them can change a conclusion, and none blocks.

## Measure (the judge's red checks)
- **The nine phrases:** `grep -c -F` on the candidate gives 0 for each of "That is 26×", "the same charm solves without
  projection take", "noise", "every one of the 441 entries has such a component", "so all 441 qualify", "safeguard
  never runs", "data without cancellation", "no such components" and "Four facts point to".
- **"15×":** it appears once, at line 181, in section 4.
- **The diff:** `diff candidate_KNECHTLI_BENCH.md candidate_r2_KNECHTLI_BENCH.md` gives 16 removed lines and 24 added
  lines, 40 in all. Every hunk is inside the eight mapped ranges.

## Findings (changed text only)

### F1. P3: the ledger's "4.1e-12 on 2 to 5 entries" reads as if every one of those entries differs by 4.1e-12
- **The changed sentence it hits:** line 258.
- **What it says:** "4.1e-12 on 2 to 5 entries of the 6-table batch".
- **What the logs hold:** 4.1e-12 is the largest difference, from the GPU and dynamic engines. The counts of entries
  above 1e-12 are per engine:
  - Bismuth CPU 2, GPU 2 and dynamic 2;
  - oneMKL's other threading mode 3;
  - OpenBLAS 3 or 5, depending on its mode.

  Section 5, lines 218-219, states the same facts correctly.
- **INPUT: constructed.** This is a reading the sentence allows but does not state. The numbers themselves are right.
  Every round agrees: r1, r2 and r3 of every `s3_batch6_n800_*` log give `fails_vs_mkl=0`, and the counts and maxima
  above.
- **Evidence:** `grep -o -E 'fails_vs_mkl=[^ ]+|rel_gt_1e-12_no_floor=[^ ]+|max_rel_vs_mkl=[^ ]+'` over
  `/home/oussama/bismuth-knechtli-em1/results/s3_batch6_n800_*.log` (all rounds).
- **Smallest fix:** "up to 4.1e-12, on 2 to 5 entries per engine of the 6-table batch".

### F2. P3: the safeguard trigger in fact 1 is exact only for the real part
- **The changed sentence it hits:** line 234.
- **What it says:** "(a component at most 1e-11 of that entry's own product bound)".
- **What the code does:** the real part matches that description; it is re-summed when `|re| <= 1e-11·bre`
  (`/home/oussama/bismuth/src/complex.rs:1041`). The imaginary part is re-summed when `|im| <= 1e-11·bim` **or**
  `|im| <= 1e-11·max(bre, bim)` (`:1045`, with `b3` set at `:1040`). Both bounds belong to the same entry, so the
  sentence is not false, only less exact.
- **The run's code is the same:** `git -C /home/oussama/bismuth diff --stat 4c86b70 HEAD -- src/complex.rs` prints
  nothing, so the run's commit has this same safeguard.
- **INPUT: constructed.** It cannot change a conclusion, because the sentence already says that nothing was counted.
- **Smallest fix (optional):** "(a component at most 1e-11 of that entry's own product bound; for the imaginary part,
  of the larger of its two bounds)".

### F3. P3: the bold lead at line 147 is not derived from the sentence that follows it
- **The changed sentence it hits:** lines 147-149.
- **What the lead says:** "The 200-vector basis probably costs about as much as the solves (estimate)".
- **What follows it:** the next sentence gives the other half of the 56 ms slice (28.2 ms) to five steps. Three of them
  are not the basis: source building, odd-site reconstruction and the residual check.
- **Why it is not unsupported:** the lead is labelled an estimate, and no file splits that half. That is ruling known
  limit 10.
- **What the logs bound:**
  - The Stage 2 whole-call figure, 48.56 ms, includes reconstruction, the residual check and both full-vector copies.
    It bounds those non-basis steps plus the copies at 48.56 − 27.84 = 20.7 ms.
  - Stage 1 copies only the compact perambulators back to the host (line 128).
  - So a large basis share stays plausible, but no file confirms it.
- **INPUT: constructed.**
- **Smallest fix (optional):** keep the lead, and add "(the split of the other half was not measured)" after "data
  movement".

## Each changed range (round-2 lines)
- **16-17: checked and true.** The harness prints no trigger count: `bench_knechtli_em1.rs:879` prints only `max_rel`,
  `max_abs`, `table_scale` and the difference counts. The opening's "most likely cause" (line 15, unchanged) stays
  hedged and is consistent with section 5.
- **57-59: checked and true.** These are expectations, labelled "not counted". "Confirms the harness on random data"
  matches the generated 1,300 inputs (section 7(e)).
- **147-149: checked and true** as an estimate. The 27.8 ms is `ms_per_rhs_device=27.84`
  (`results/s2_bismuth_cpu_per_charm_nev200.log:7`), and 56.0 − 27.84 = 28.2 ms ≈ half. Wording: F3.
- **179-185: checked and true.**
  - **15× and 19×:** 736 / 48.56 = 15.2 and 3170 / 164.24 = 19.3. The sources are the s2 log line 7 for each quark,
    `ms4/per_charm_sap/.../Em1Per_.ms4.log:49` and `ms4/per_light_dfl/.../Em1Per_.ms4.log:69`.
  - **26× and 22×:** 736 / 27.84 = 26.4 and 3170 / 143.59 = 22.1.
  - **The inner-solver timer:** it runs from `dirac_gpu.cu:1129` to `:1272`, inside `solve_schur_dev_locked`.
    Right-hand-side preparation, odd-site reconstruction and the residual check (`:1295-1303`) are outside it, and so
    are both host copies (`:1319-1323`).
  - **"The whole GPU call including those copies":** the harness's wall timer brackets only `gpu.solve_full`
    (`bench_knechtli_em1.rs:406-409`).
  - **openQCD's time:** `MPI_Wtime` around `solve_dirac` (`ms4.c:523-530`).
  - **The ratios that follow:** 13× and 18× (736 / 56.0 = 13.1 and 3170 / 173.5 = 18.3) follow in a consistent order.
    The 13× in section 1 (line 70) agrees.
- **219-223: checked and true.** The pass test is `d > 1e-12·m + 1e-15·scale`, and `scale` is the largest entry over
  the whole reference batch (`bench_knechtli_em1.rs:868` and `:877`). `table_scale=3.981e-4` in every round, and
  1e-15 × 3.981e-4 = 3.98e-19. `fails_vs_mkl=0` holds for all 7 batch engines in r1-r3 (plus `mkl-inner` r0).
- **229-237: checked and true.**
  - The "three facts and one expectation" count matches the four numbered items.
  - Fact 1 is an expectation, labelled "not checked".
  - Fact 3's measured part holds: Bismuth CPU is the fastest engine on the 1,300 table, at line 57.
  - Trigger wording: F2.
- **242-244: checked and true.** On the single table, Bismuth CPU's `max_rel_vs_mkl` is 6.542e-14 in r1-r3. In the
  batch, Bismuth CPU has `rel_gt_1e-12_no_floor=2` and `max_rel_vs_mkl=3.432e-12` in r1-r3, out of 2,646 entries
  (6 × 441).
- **258: checked and true.** The single table's 1.2e-13 is the GPU's 1.229e-13. Wording: F1.

## Note (not a finding)
Lines 142-143 ("GPU compute") and 180 ("of GPU time") still use the older name for what the repair now calls the inner
solver's timer. Line 182 explains it in place, so a reader is not misled. Neither line was changed by the repair.
