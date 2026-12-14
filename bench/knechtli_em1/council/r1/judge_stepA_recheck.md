Step A: PASS

Unit: knechtli-bench-report · Round: 1 · Step A re-check · Judge: Claude Fable 5.2 · 14 Dec 2026
The three members can start with the briefs hashed below. The candidate stays frozen until the round is ruled on.

## What this PASS is tied to (sha256, mine equal the lead's `brief_r1_v2.sha256`)
- `brief_common.md` `ef786daaf6da5a02165b17d0de3acb0f706c9568f8976f78f173097ad5415c07`
- `brief_opus.md` `42dc89455651477dba9faabe04c7faad8ba2538afacbd210711b308d38bb120e`
- `brief_neon.md` `2315e5ab04b3ca7653bbce2ed00681fd5b4843eae002dd0d327a922abf44e9a0`
- `brief_astra.md` `feffa83263427cbb9e6b15d4167958a3ff1a3430b6e6cbe7a0a1cea8de25fd98`
- candidate `004ebff92df760381165bd394647a4722f12d520f735cf706c6760c6c73efdc3`, still equal to the repository's
  untracked `KNECHTLI_BENCH.md`.
- `brief_common.v1.md` is the version I checked at Step A (`cddf51c0...`).

## Checks (script, texts taken from the fenced blocks of `judge_stepA.md`)
1. **Texts in place.** 14 blocks (F1a-F1d, F2, F3a, F3b, F4a-F4d, F5a, F5b, F5c). Each is found exactly once in
   `brief_common.md` and, with `<M>` filled in, exactly once in each member brief. F5c is found once in
   `brief_neon.md`. For F4b the text up to the placeholder is found once.
2. **Nothing else changed.** Against `brief_common.v1.md`: 13 lines removed, all of them the old texts the fixes
   replace; 70 lines added, all of them lines of the F texts except the three lines of the filled F4b placeholder and
   one blank line before the new "Out of scope" heading.
3. **Member briefs.** Each differs from `brief_common.md` only by `<M>` and line 119 (the focus line). The three focus
   lines together cover the opening paragraph and sections 1 to 9, plus main case 6: Opus the opening and sections 1
   and 2; Neon 3, 4, 8 and 9; Astra 5, 6, 7 and the owner's task.
4. **Placeholders.** `<M>`, `<SECTIONS>` and `<LEAD` occur 0 times in each member brief.

## The filled F4b placeholder: accepted
- It is the second option my text offered ("no file on disk; the lead saw it live"), said more exactly.
- Its added sentence agrees with the "Other tenants" rule of F1b, and the two places it sends members to exist:
  `results/runlog.txt` and `results/stage2_contaminated/` (with the openQCD logs of the discarded attempt).
- My own search agrees with "no file records it": a grep for `ci_sharding` and `shard` over the run folder (without
  `data`, `target`, `cnfg`, `gpu`, `openqcd`, `council` and the library snapshot) listed 0 files; at Step A the same
  search over the snapshot and over HANDOFF, BENCHLOG and DECISIONS gave 0 hits.

## For the lead (not fixes)
- **Expect one finding by the brief's own text.** Under F2, the CI-campaign details in section 2 (candidate lines
  104-107) are a claim about this run with no source file, so a member, most likely Opus, will return them as
  `INPUT: real`, unsupported. You cannot close it by naming a file. I will rule on it once at Step B, however many
  members report it. Do not repair the sentence before then.
- **Not checked by me:** the "no Codex filter words" claim for `brief_astra.md`. I do not have that word list. The
  brief is plain ASCII.
- The limits and the round-1 outcome read stand as written in `judge_stepA.md`.

## Closing check
Made just before this record was finished: the four brief hashes and the candidate hash are as above; the repository
HEAD is `e7d156f` and its only change is the untracked `KNECHTLI_BENCH.md`.
