Step A: FIX
Unit: knechtli-bench-report
Round: 2 (of at most 3)
Fixes: 4

Judge: Claude Fable 5.2, effort high. 14 Dec 2026. Step A for the round-2 brief, before the members start.

**In one paragraph.** The repair is in as ruled and the brief's scope is my text word for word. Four things in the
brief need a text change before the members start. One matters: the Astra brief names the older model's report as the
seat's own. The other three are a wrong count, a missing line map and a finding format that leans on a round-1 brief
the new sessions do not have. All four are pastes. The candidate does not change.

## What this check is tied to
| File | sha256 |
|---|---|
| `council/r2/brief_common.md` | `ab5938522019a5cff324a67d60fa801b705be8f40532966f42210b428d34b123` |
| `council/r2/brief_opus.md` | `d6d9545ec5975195af72f0f7c2ed192d66b8d65dae951c0d3973bc61733ead73` |
| `council/r2/brief_neon.md` | `8b21dfbeb311691eae7fba1cd27efeb83f336b3b24c4f76b0494e1f78edad004` |
| `council/r2/brief_astra.md` | `3a6bc82e94abd959a260caf8a85a269a86123c175667aa33c71a57215f807964` |
| `council/candidate_r2_KNECHTLI_BENCH.md` | `0e7b50e837f8316eed4339966ed207ecb511ffd9601502a3ea9a5f83239dbd04` |

All five match `brief_r2.sha256` and `candidate_r2.sha256`. The candidate equals `/home/oussama/bismuth/KNECHTLI_BENCH.md`
(same hash). The repository is at `e7d156f` with that one untracked file. These hashes change with the fixes; the
re-check is tied to the new ones.

## Fixes (each is a paste; line numbers are `brief_common.md`'s)

### Fix 1. The Astra brief names the wrong report as the seat's own (`brief_astra.md` only)
`brief_astra.md:20` gives `council/r1/astra.md` as "your own round-1 report". That file is the GPT-6.2 Astra report.
The seat (GPT-6.3 Astra) wrote `council/r1/astra63.md`. As written, the brief sends the seat to the one file whose
separation from it the lead has just established, and line 65 then makes its real report "another member's file".

- `brief_astra.md`, line 20, replace the line with:

  ```
  - Your own round-1 report: `/home/oussama/bismuth-knechtli-em1/council/r1/astra63.md`.
  ```

- `brief_astra.md`, after line 65, add (two leading spaces, as the line above it):

  ```
    - Do not read `council/r1/astra.md`. An older model wrote it; it is not your report.
  ```

Line 65 itself stays as the lead wrote it, in all four briefs.

`brief_astra.md` keeps `council/r2/astra.md` as its report path.

### Fix 2. The scope gives round-1 lines and the finding format asks for round-2 lines
Add the map, so every member cites the same line. After line 28 (the end of the scope paragraph), add a blank line
and then, as a paragraph of its own:

```
Line map (added at Step A). Round-1 lines and where they stand in the round-2 candidate:
16-17 -> 16-17 · 57-59 -> 57-59 · 147-148 -> 147-149 · 178-181 -> 179-185 · 215-217 -> 219-223 ·
223-230 -> 229-237 · 235-236 -> 242-244 · 250 -> 258.
In the ruling, paths that start with `results/`, `bismuth-4c86b70/` or `openqcd/` are under
`/home/oussama/bismuth-knechtli-em1/`. `owner_task.txt` is `/home/oussama/bismuth-knechtli-em1/council/owner_task.txt`,
and a bare `bench_knechtli_em1.rs` is `/home/oussama/bismuth-knechtli-em1/bismuth-4c86b70/src/bin/bench_knechtli_em1.rs`.
```

Source: `diff` of the two candidates (`16c16`, `57,59c57,59`, `147,148c147,149`, `180c181,184`, `216,217c220,223`,
`223c229`, `226,227c232,234`, `230c237`, `235,236c242,244`, `250c258`). Paths: I took every file path from
`ruling.md:54-179` (16) and tested each. The 11 with one of those three prefixes exist under that folder, and one is
absolute. The path sentence names the two that have no prefix (`owner_task.txt:17`,
`bench_knechtli_em1.rs:868-879`); the other two are `astra.md`, which Fix 1 covers, and the report's own name.
`/home/oussama/bismuth` has no `results/` folder, so a relative path fails there instead of reading a wrong file.

### Fix 3. "38 changed lines" is 40
Line 42, replace "The diff has 38 changed lines, all inside the line ranges above." with:

```
The diff has 40 changed lines (16 removed, 24 added), all inside the line ranges above.
```

Evidence: `diff council/candidate_KNECHTLI_BENCH.md council/candidate_r2_KNECHTLI_BENCH.md` gives 16 lines starting
`<` and 24 starting `>`. `grep -c -E '^[-+][^-+]'` over `repair.diff` gives 38 (run by me), because round-1 line 147 and its
replacement start with a list dash and so read `-- **` and `+- **`. The lead's own list of removed lines (16, 57-59,
147-148, 180, 216-217, 223, 226-227, 230, 235-236, 250) is 16 lines and is right.

### Fix 4. The finding format leans on a round-1 brief the new sessions do not have
"As in round 1" has nothing behind it for a fresh session, and "constructed means anything else" would label as
`constructed` the class that made part of two round-1 blocks (a claim about this run that no file holds). Lines 45 to
50, replace with the round-1 definitions, cut to this round:

```
- **Grade:**
  - P1: a headline number or conclusion is wrong, or its scope is misstated, so a reader would quote a different result.
  - P2: a secondary number or claim is wrong or unsupported.
  - P3: minor precision or wording that cannot change a conclusion.
- **The changed sentence it hits:** give the round-2 line.
- **Input:**
  - `INPUT: real` means one of two things. Say which.
    - **Contradicted:** the changed sentence conflicts with a file on disk, or with another sentence of the report.
      Quote both sides with `path:line`.
    - **Unsupported:** the changed sentence states a measured number, or a fact about this run, that no file holds.
      Give the grep you ran and the folders it covered.
  - `INPUT: constructed` means anything else: a reading the sentence does not state as written, or anything that
    would need a new run.
  - A sentence that says "we expect", "estimate" or "not counted" claims no measurement. It is not unsupported; a
    file can still contradict it.
```

## Checked and accepted
- **Outcome, in one sentence:** present ("an honest benchmark report that other people will quote, where every number
  traces to a measured file and every comparison states its scope").
- **Main cases on real input:** the eight changed ranges of the real report, each checked against the log or code line
  the ruling cites.
- **Scope:** the brief's scope paragraph equals `ruling.md:259-264` word for word in all four briefs (script,
  whitespace folded: found once in each). It limits the members to the repairs and their own open findings. There is
  no merge: the candidate equals the repository's file.
- **The repair is the ruled text:** each of the 9 quoted replacement texts of the ruling, plus "Three facts and one
  untested expectation point to" and "on random data", is found exactly once in the round-2 candidate (my script).
  `repair.diff` reproduces from the two candidates, and it changes nothing outside the ruled ranges.
- **The measure, re-run by me:** `grep -c -F` gives 0 for all nine retired strings, and "15×" appears once, at line
  181, in section 4. A sweep of the whole candidate for the retired ideas (26×, 22×, floor, cancel, qualif, "never
  runs", "without projection", "all 441", symmetry) finds them only inside the repaired sentences, plus three places
  that say something else (line 194 "Every one is below 1e-12", line 216 "all 441 entries within 1e-12", the word list
  at 302).
- **No other measure is owed.** The change is 40 lines of report text taken from files that exist. Nothing was re-run,
  so no result file can have moved. The repository gate cannot reach an untracked `.md` (`gate.sh` lines 58 and 63,
  as in round 1).
- **Budget and out of scope:** present (10 to 25 tool calls, 15 minutes soft; nothing outside the changed sentences).
- **No invitation to expand:** none of the refused phrases; the brief asks for findings on the changed text only.
- **Server rules:** absolute paths, nothing run, `data/`, `cnfg/` and `target/` kept out of greps, nothing about other
  tenants.
- **Seats:** I searched the live catalogue myself. `claude-opus-5-5`, `gemini-4-neon` and `gpt-6.3-astra` are the
  highest versions listed for their families, and the planned options (effort high, thought_level high,
  reasoningEffort high with serviceTier priority) exist for each.
- **Scratch folders:** `council/r1/` holds no `*-scratch` folder now.

## Not verified by me
- **Astra's independence in round 1.** The lead read the GPT-6.3 Astra child thread (58 items) and reports no read of
  `council/r1/astra.md`. That is the lead's reading; I did not open the thread. I accept it as the answer to my open
  question. No round-1 ruling rested on it.
- The lead's script that asserted each old text "found exactly once" before the paste. I checked the result (each new
  text once, each retired text 0), not the script.

## Expected at Step B (not a fix; rule on it once)
The heading I wrote for line 147, "The 200-vector basis probably costs about as much as the solves (estimate)", now
stands over a body that lists five things in the other half of the slice, only two of them the basis. Section 4 gives
48.6 ms for the whole GPU call without projection and section 3 gives 56.0 ms with it. A member may set those beside
the heading. The two figures are not the same pipeline (Stage 2 copies full solution vectors to the host; Stage 1 does
not), so by what I have read the files do not contradict the heading, and it is labelled an estimate. Known limit 10
already says the split was not measured. If it is raised, I rule on it once.

## Re-check
Send the four briefs after the pastes with their new hashes. The re-check is a script: each text above found once in
each brief it belongs to, "38 changed lines", "as in round 1" and "anything else." at 0, and the candidate hash
unchanged. (Today "as in round 1" and "anything else." each give 1 in `brief_common.md`, and "38 changed lines" 1.) The members start after that PASS.
