Council judge, Step A (check the brief), unit `knechtli-bench-report`, round 1. A read-only quality review of our own
benchmark report, local files only.

Checkout: /home/oussama/bismuth-knechtli-em1
Owns: council/r1/judge_stepA.md, council/judge/**

## Principle
The owner asked for an honest, reproducible measurement of the Bismuth library at the full Em1 scale of the Wuppertal
charmonium pipeline, written up as `KNECHTLI_BENCH.md` for others to quote. He then asked: "council review
KNECHTLI_BENCH.md". The review exists so that nobody quoting the report is misled, and then it ends.

## Read first
1. `/home/oussama/.claude/skills/council/JUDGE.md` and `SKILL.md` in the same folder (protocol v2).
2. Your global memory: `/home/oussama/.claude/judge/INDEX.md` and `LESSONS.md`.
3. Local memory for the Bismuth project: none exists yet. This is the first council on Bismuth. Create it at
   `/home/oussama/bismuth-knechtli-em1/council/judge/`, outside the repository, because the repository's frozen gate
   counts untracked files. Use `INDEX.md`, `rulings/knechtli-bench-report.md` and
   `known-limits/knechtli-bench-report.md`.
4. The brief to check: `council/r1/brief_common.md`. The three member briefs `brief_opus.md`, `brief_neon.md` and
   `brief_astra.md` are this brief with only the member name and the "Your focus" sections filled in.
5. The candidate: `council/candidate_KNECHTLI_BENCH.md`, with its sha in `council/candidate.sha256`. The owner's task
   is in `council/owner_task.txt`. The measure's output is in `council/measure/`.

## Facts the lead verified
- The candidate's sha256 is `004ebff9...efdc3` (from `sha256sum`). It is the only change in the Bismuth repository
  (`git status`: `?? KNECHTLI_BENCH.md`, HEAD `e7d156f`). Nothing is committed.
- `summarize.py` and `project.py` were re-run on the logs: exit 0, and both JSON files byte-identical (`cmp`).
- The section 1 Step A and Step B numbers match `council/measure/project.out` after rounding. The lead checked this by
  eye, row by row.

## Planned members
- Claude Opus 5.5, effort high (claudeAgent).
- Gemini 4 Neon, thought_level high (antigravity).
- GPT-6.2 Astra, reasoningEffort high, serviceTier priority (codex).

## Step A
Return PASS, or at most five fixes, by JUDGE.md Step A. Pay attention to whether the measure and the
`INPUT: real` / `INPUT: constructed` definitions fit a document review, and whether the live-server rules are enough.

## Rules
- Read-only on the candidate, the repository and `results/`.
- Do not start agents.
- Do not run benchmarks, `run.sh`, `cargo`, `scripts/gate.sh` or anything that uses the GPU or many cores.
- Commit nothing. Never read or print credentials.

## Output
Write the result to `council/r1/judge_stepA.md`. Its first line is `Step A: PASS` or `Step A: FIX`, followed by the
fixes, one line each. Update your memory. Your final message gives the Step A line and the path.
