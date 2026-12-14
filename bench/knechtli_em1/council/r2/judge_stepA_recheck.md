Step A: PASS

Unit: knechtli-bench-report · Round: 2 (of at most 3) · Step A re-check · Judge: Claude Fable 5.2 · 14 Dec 2026
The three members can start with the briefs hashed below. The candidate stays frozen until the round is ruled on.

## What this PASS is tied to (sha256, mine equal the lead's `brief_r2_v2.sha256`)
- `council/r2/brief_common.md` `f69771b88ee301e5545c7a56ea8d972d932a7cd4b7a45bcb7be2c57537c0e50b`
- `council/r2/brief_opus.md` `7dcdacc8b7ba793399d6d90ede9c9599d29e61aee4508d5aa8e726070652e2ea`
- `council/r2/brief_neon.md` `2842894eaa22bc105d92bb594308d6fcf59ae79fc118596b54c21c1fcc5c0549`
- `council/r2/brief_astra.md` `9238c3bb880ca59776fa8f298f3116f9dc72cec96bf33c14107ac75f6a286dc1`
- candidate `council/candidate_r2_KNECHTLI_BENCH.md` `0e7b50e837f8316eed4339966ed207ecb511ffd9601502a3ea9a5f83239dbd04`,
  unchanged, and still equal to the repository's untracked `KNECHTLI_BENCH.md`.
- `council/r2/brief_common.v1.md` is the version I checked at Step A (`ab593852...4b123`).

## Checks (one script, texts taken from the five fenced blocks of `judge_stepA.md`; 57 checks, all passed, exit 0)
1. **The four fixes are in place.**
   - Fix 1: `brief_astra.md` line 20 is my line, naming `council/r1/astra63.md`. The "Do not read `council/r1/astra.md`"
     line stands once, directly after the "other members' files" line, with the same indent. The report path is still
     `council/r2/astra.md` (3 places). Neither Fix 1 line is in the common, Opus or Neon brief, and `r1/astra.md` is
     named nowhere in them.
   - Fix 2: the line map and the path sentence stand once in each of the four briefs, as a paragraph of their own
     between the scope paragraph and "## Measure for this round".
   - Fix 3: "The diff has 40 changed lines (16 removed, 24 added), all inside the line ranges above." stands once in
     each brief. A plain `diff` of the two candidates gives 16 and 24 again.
   - Fix 4: the grade and input definitions stand once in each brief, as a whole block.
   - Retired texts: "38 changed lines", "as in round 1" and "anything else." each give 0 in all four briefs.
2. **Nothing else changed.**
   - `brief_common.md` equals `brief_common.v1.md` plus my three pastes, byte for byte: I rebuilt it from v1 and the
     record's blocks and compared the whole file. `diff` shows the same four hunks (7 lines added after 29; line 42;
     line 45; lines 48 to 50).
   - `brief_opus.md` and `brief_neon.md` equal `brief_common.md` with `<M>` filled in, byte for byte.
     `brief_astra.md` equals it with `<M>` filled in plus the two Fix 1 lines, byte for byte.
   - The scope paragraph is still `ruling.md:259-264` word for word, once in each brief (whitespace folded).
   - `judge_stepA.md` (15:51:06) was not written after the pastes (15:51:41). `repair.diff` and `ruling.md` have not
     been written since before Step A.

## Not verified by me
- The lead's paste script. I checked its result, the whole files, not the script.
- The seats and their options. Checked at Step A against the live catalogue; a brief text change cannot reach them.

## Carried to Step B (unchanged from Step A, not a fix)
If a member sets section 4's 48.6 ms and section 3's 56.0 ms beside the heading at line 147, I rule on it once.
