# Rulings: knechtli-bench-report

## Round 1, Step A (14 Dec 2026): FIX, five fixes
Record: `council/r1/judge_stepA.md`. Candidate sha256 `004ebff9...efdc3` (equal to the repository's untracked
`KNECHTLI_BENCH.md`; repository HEAD `e7d156f`).
Brief sha256 at this check: common `cddf51c0...`, opus `e3f11f1d...`, neon `daee682f...`, astra `4413dc54...`.

Fixes asked, each with its replacement text and line:
1. Live-server rules: absolute paths, the one allowed script command, limits on `data/`, `cnfg/`, `target/`, nothing
   about other tenants.
2. `INPUT: real` split into contradicted and unsupported (search shown); the report itself counts as a source; a
   number need not repeat the section 7 caveats (the owner's task makes that box their place). My first draft said the
   opposite ("a caveat elsewhere does not rescue a sentence"); the advisor showed it would turn about 40 cells into
   findings against the owner's own design. Check a reading rule against the owner's task before writing it.
3. An out-of-scope list, including outside-world facts ("Not checkable locally").
4. Measure counts (41 of 41 section 1 values; formulas and the combined-share table untraced) and the missing sources.
5. Main case 7 for sections 2, 8 and 9; sections 8 and 9 assigned to Neon.

Accepted: the outcome sentence; the gate left out (one untracked `.md`, `gate.sh` lines 58 and 63); "trace every
number exhaustively" as the bounded measure; the budget; the "already disclosed" list.

My own evidence at Step A:
- Re-ran `summarize.py` and `project.py` on a scratch copy: exit 0, four outputs byte-identical, real `results/`
  untouched (mtime).
- 41 of 41 section 1 values match `project.out` and the projection JSON after rounding.

## Round 1, Step A re-check (14 Dec 2026): PASS
Record: `council/r1/judge_stepA_recheck.md`. All 14 texts found once in each brief (script); nothing else added except
the filled F4b placeholder ("no file in the run folder records it; the lead saw it live"), accepted.
Brief sha256 the PASS is tied to: common `ef786daa...`, opus `42dc8945...`, neon `2315e5ab...`, astra `feffa832...`.
Candidate unchanged (`004ebff9...efdc3`). Not checked: the lead's "no Codex filter words" claim (no list given to me).
Expected at Step B by the brief's own text: the CI-campaign sentence as `real`, unsupported; rule on it once.

## To verify at Step B: CLOSED at Step B, 14 Dec 2026 (do not re-run)
All four were ruled in `council/r1/ruling.md`: the formula is row 8 (cheap), the CI sentence row 14 (cheap + limit), the
path and module name follow-up 8 (owner's choice), the combined-share table recomputed by three seats (matches).
The notes as written at Step A:
- Section 1 GPU cells print "X = 48 x 44.8 s" for 35.9 min; 48 x 44.8 s is 35.84 min. `project.py:27-29` adds a
  2.2 s set-up term the cell does not show. Open charm: 48 x 44.9 s is 35.92 min against the printed 36.0.
  Consequence looks small (last digit); grade by what a reader would quote.
- Section 2's CI-campaign sentence (8 shards of `tests.ci_sharding`, 11:15 to 11:26) has no file on disk: 0 hits in
  the checkout and in HANDOFF, BENCHLOG, DECISIONS. The 2.7x slowdown itself has logs in `results/stage2_contaminated/`.
- A report meant for others to quote prints a home-folder path (sections 2 and 9) and names another tenant's test
  module. Decide whether that is a finding or the owner's choice.
- The combined-share table and its bullets (7.25 h, 92%, 13x, 18x, 1.9x) are in neither JSON; arithmetic only.

## Round 1, Step B (14 Dec 2026): BLOCK, 3 blocking
Record: `council/r1/ruling.md`. Candidate unchanged (`004ebff9...efdc3`). Seats: Opus 8/10, Neon 7/10, Astra on GPT-6.3
7/10; `astra.md` (GPT-6.2 Astra, the seat before the owner's "newest version" rule) kept as extra evidence.
`brief_astra63.md` accepted by diff (8 path lines) and hash (`86f4f739...`).

Blocks, all text fixes from existing files, each raised by every seat and reproduced by me:
- B1 (P2): "26x / 22x faster than openQCD" divides openQCD's wall time by the GPU's inner solver timer
  (`dirac_gpu.cu:1129-1272`); the whole call gives 15.2x / 19.3x. Second place: line 148 ("solves without projection").
- B2 (P2): the batch's "0 failures with floor" is `d > 1e-12*m + 1e-15*scale` with `scale` the maximum of all six
  tables (3.981e-4); "pure cancellation noise, below 1e-15" is logged nowhere. Places: 216-217, 250, 235-236.
- B3 (P2): "every one of the 441 entries has such a component" has no file, and tests against 1e-8 of the table
  maximum where the code uses 1e-11 of the entry's own bound. Places: 16-17, 57-59, 223, 226-227, 230.

Ruled cheap: the "5% margin" tie wording (errs against the report's own product; Opus's fix keeps "tie"), the 40-min
comment, throttle scope, set-up term in the formulas, SM clock, build flags, device totals, and 15 smaller ones.
Limits: two constructed (Opus F5, F8), host facts, the CI campaign details. Astra's finding 5 (operator symmetry) not
reproduced; closed by B3's text.

What the advisor caught in my draft:
- My replacement for fact 1 restated the uncounted claim in softer words ("by symmetry, each entry is expected...").
  A fix for an unsupported claim removes the claim or attributes it; it does not rephrase it.
- I grepped two of the three "noise" sentences and missed line 148 as a reader of B1's number. Grep the retired word
  over the whole candidate, not only the lines the members cite.
- I used `max_abs` (largest difference over all entries) as evidence about the flagged entries' sizes.
- Two counts were off (6 units, not 9; 12 of 13, not 11). Recount from the output before writing a number.

Independence of the re-run seat: 6 shared 8-word runs, the same as Opus against Neon; 7 findings the older report has
and the newer lacks. Shape and cited lines look alike (same family, same brief). Not proved: no command log seen.

Round 2 scope written into the ruling: the changed sentences only.

## Round 2, Step A (14 Dec 2026): FIX, four fixes
Record: `council/r2/judge_stepA.md`. Round-2 candidate sha256 `0e7b50e8...dbd04` (equal to the repository's file;
HEAD `e7d156f`). Brief sha256 at this check: common `ab593852...`, opus `d6d9545e...`, neon `8b21dfbe...`,
astra `3a6bc82e...`.

Fixes asked, each with its text and line:
1. `brief_astra.md:20` named `r1/astra.md` (the GPT-6.2 report) as the seat's own; the seat's is `r1/astra63.md`.
   The Astra brief also names `r1/astra.md` as not to be read. Line 65 stays as the lead wrote it.
2. A line map from round-1 to round-2 lines, and where the ruling's relative paths are, by prefix, with
   `owner_task.txt` and the bare harness name spelled out.
3. "38 changed lines" is 40 (16 removed, 24 added): the count's pattern skipped two lines that start with a list dash.
4. Grades and the two-part `INPUT: real` pasted in place of "as in round 1" and "constructed means anything else".

Accepted, by my own runs: the scope paragraph equals `ruling.md:259-264` in all four briefs; each of the 11 ruled
texts stands once in the candidate; the nine retired strings give 0 and "15×" stands once in section 4; the retired
ideas appear nowhere else; the three seats are the highest catalogue versions (Opus 5.5, Gemini 4 Neon, GPT-6.3 Astra).

Closed: Astra's round-1 independence, by the lead's reading of the child thread (58 items, no read of `r1/astra.md`).
The lead's reading, not mine.

Expected at Step B, rule once: my own heading at line 147 ("the basis probably costs about as much as the solves
(estimate)") over a body that lists five things, beside section 4's 48.6 ms without projection and section 3's
56.0 ms with it. Different pipelines, labelled an estimate, known limit 10: by what I read, not a contradiction.

What the advisor caught in my draft: a read list for `council/` that left out `council/owner_task.txt`, which B1 cites,
and a path sentence ("every relative path is under the benchmark folder") tested on 6 of 16 paths and false for 2.
A text I prescribe that points into a file is dry-run against every path that file cites.


### Round 2, Step A re-check: PASS (14 Dec 2026)
`council/r2/judge_stepA_recheck.md`. All four fixes in place; 57 scripted checks, exit 0. `brief_common.md` equals
v1 plus my three pastes byte for byte (rebuilt and compared whole), the member briefs equal it with `<M>` filled in,
and Astra's adds only the two Fix 1 lines. Briefs: common `f69771b8`, opus `7dcdacc8`, neon `2842894e`, astra
`9238c3bb`. Candidate unchanged (`0e7b50e8`). Members may start. Next: Step B on `council/r2/{opus,neon,astra}.md`.

## Round 2, Step B (14 Dec 2026): PASS, 0 blocking. The unit is finished
Record: `council/r2/ruling.md`. Candidate unchanged (`0e7b50e8...dbd04`), the pass covers that hash only.
Seats: Opus 9/10 (3 P3), Neon 9/10 (none), Astra on GPT-6.3 9/10 (1 P3). Reports sha256: opus `4209bfb1`,
neon `2ac365c4`, astra `baaf053a`.

Findings, all P3, none blocking:
- Line 258 (Opus F1 constructed, Astra 1 real-contradicted; one finding, ruled real-contradicted, cheap): my own B2 text "4.1e-12 on 2 to 5
  entries" joined a maximum and a count. Reproduced on all 22 batch logs: the 5-entry mode tops at 3.914e-12, the
  4.136e-12 belongs to two 2-entry modes. Both numbers right, section 5 states it exactly. Follow-up 10.
- Line 234 (Opus F2, cheap): my own B3 text gives the real part's trigger; the imaginary part also tests against the
  larger bound (`complex.rs:1045`). Not false. Follow-up 11.
- Line 147 heading (Opus F3, limit): ruled once as promised. The repair weakened the claim, so not repair-caused;
  known limit 10. Opus's 20.7 ms is a Stage 2 subtraction and does not carry to Stage 1.
- Opus's note on "GPU compute" at 142-143 and 180: unchanged lines, follow-up 13.

Follow-up list: items 1 to 9 remapped to round-2 lines (32 lines, script, all equal in both candidates), 10 to 13 new.
Known limits: the same ten, with 5 and 10 reworded.

What the advisor caught before I wrote: the follow-up list still carried round-1 line numbers (everything below 147
had moved by 1 to 8); a row with two labels (I had written "real under one reading"; by the brief's definition the
cell as written is contradicted); and "errs against the report's own product", which the logs do not show (the
five-entry mode is OpenBLAS). Counts: 22 batch logs, 18 compared. My first draft also said 25 logs and "one of 38 logs" (38 files, 19 logs): recounted with `ls | wc -l`.
