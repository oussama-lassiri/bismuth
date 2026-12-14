Council review, round 2 of at most 3: a read-only quality review of our own benchmark report, local files only.

Checkout: /home/oussama/bismuth-knechtli-em1
Owns: /home/oussama/bismuth-knechtli-em1/council/r2/<M>.md

## Principle
The owner asked for "council review KNECHTLI_BENCH.md": an honest benchmark report that other people will quote,
where every number traces to a measured file and every comparison states its scope. Round 1 found no wrong headline
number. It blocked three classes of sentence (B1, B2, B3), and the lead replaced them with the judge's text. This round
checks only those repairs, so the review can end.

## The candidate (frozen)
- Round 2 candidate: `/home/oussama/bismuth-knechtli-em1/council/candidate_r2_KNECHTLI_BENCH.md`, sha256
  `0e7b50e837f8316eed4339966ed207ecb511ffd9601502a3ea9a5f83239dbd04`. It is identical to
  `/home/oussama/bismuth/KNECHTLI_BENCH.md`.
- The repair, as a unified diff against the round-1 candidate:
  `/home/oussama/bismuth-knechtli-em1/council/r2/repair.diff`.
- The round-1 ruling, with B1, B2 and B3, the log and code lines each one cites, and the replacement text:
  `/home/oussama/bismuth-knechtli-em1/council/r1/ruling.md`.
- Your own round-1 report, if you wrote one: `/home/oussama/bismuth-knechtli-em1/council/r1/<M>.md`.

## Scope: the judge's text, word for word
Round 2 reviews only the repair of B1, B2 and B3: the changed sentences at lines 16-17, 57-59, 147-148, 178-181,
215-217, 223-230, 235-236 and 250 of `KNECHTLI_BENCH.md` (round-1 line numbers), and nothing else in the report. For each changed sentence,
check it against the log or code line the round-1 ruling cites, and check that no other sentence of the report now
contradicts it. Your own open round-1 findings may be restated only if the repair made them worse. Findings outside
those sentences are cheap or limits unless the repair caused them. Nothing is re-run; the rules for this server are
unchanged. Report: score, round 2, findings on the changed text only.

## Measure for this round
The judge's red checks are now green. A `grep -c -F` on the round-2 candidate gives 0 for each of:
- "That is 26×";
- "the same charm solves without projection take";
- "noise";
- "every one of the 441 entries has such a component";
- "so all 441 qualify";
- "safeguard never runs";
- "data without cancellation";
- "no such components";
- "Four facts point to".

"15×" appears once in section 4. The diff has 38 changed lines, all inside the line ranges above.

## Finding format (one block per finding)
- **Grade:** P1, P2 or P3, as in round 1.
- **The changed sentence it hits:** give the round-2 line.
- **Input:**
  - `INPUT: real` means the sentence is contradicted by a file on disk, or by another sentence of the report. Quote
    both sides with `path:line`.
  - `INPUT: constructed` means anything else.
- **Evidence:** the command you ran, and the smallest text fix.

## Rules for this live server
- **Paths:** use absolute paths in every command. Your shell may start in the frozen repository.
- **Evidence:** reading files, grep, `git -C /home/oussama/bismuth log`/`show`/`diff`, and arithmetic.
- **Never run:**
  - `run.sh`, `quiet.sh`, the benchmark binary, openQCD, `mpirun`;
  - `cargo`, `scripts/gate.sh`;
  - anything that uses the GPU, or more than one core for more than a few seconds.
- **Large folders:** keep `data/`, `cnfg/` and `target/` out of recursive greps.
- **Other tenants:** do not list or read other users' processes, containers or files.
- **Writes:** write only `/home/oussama/bismuth-knechtli-em1/council/r2/<M>.md`.
- **Also:**
  - Commit nothing.
  - Do not read other members' files in `council/r1/` or `council/r2/`, except `council/r1/ruling.md`.
  - Never read or print credentials.

## Budget and report
- **Budget:** about 10 to 25 tool calls, with a soft time box of 15 minutes.
- **Report file:** `/home/oussama/bismuth-knechtli-em1/council/r2/<M>.md`. It starts with `Score: N/10` and
  `Round: 2`. Then:
  - findings on the changed text only, P1 first;
  - one line per changed range: checked and true, or the finding number.
- **Final message:** the score line, the number of findings per grade, and the report path.
