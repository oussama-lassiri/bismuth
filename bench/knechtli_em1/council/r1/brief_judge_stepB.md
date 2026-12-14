Council judge, Step B (rule on round 1), unit `knechtli-bench-report`. A read-only quality review of our own benchmark
report, local files only.

Checkout: /home/oussama/bismuth-knechtli-em1
Owns: /home/oussama/bismuth-knechtli-em1/council/r1/ruling.md, /home/oussama/bismuth-knechtli-em1/council/judge/**

## Principle
The owner asked for "council review KNECHTLI_BENCH.md". The review exists so that nobody quoting that benchmark report
is misled, and then it ends. Rule on every finding by protocol v2: block only what reproduces on the real files and
changes what a reader would quote.

## Read first
1. `/home/oussama/.claude/skills/council/JUDGE.md` and `SKILL.md` beside it. Both were updated today; see "Model
   change" below.
2. Your memory: `/home/oussama/.claude/judge/INDEX.md` and `LESSONS.md`. Your Bismuth local memory is
   `/home/oussama/bismuth-knechtli-em1/council/judge/`, including your Step A records and your to-verify notes.
3. The brief the members worked from: `council/r1/brief_common.md`, plus `brief_opus.md`, `brief_neon.md` and
   `brief_astra63.md`. Hashes are in `council/r1/brief_r1_v2.sha256`.
4. The candidate, unchanged: `council/candidate_KNECHTLI_BENCH.md`, sha256 `004ebff9...efdc3`. It is still equal to
   `/home/oussama/bismuth/KNECHTLI_BENCH.md`.

## The reports
| Seat | Model | Report | Score |
|---|---|---|---|
| Opus | Claude Opus 5.5, effort high | `council/r1/opus.md` | 8/10 |
| Neon | Gemini 4 Neon, thought_level high | `council/r1/neon.md` | 7/10 |
| Astra | GPT-6.3 Astra, reasoningEffort high, priority | `council/r1/astra63.md` | 7/10 |
| (superseded) | GPT-6.2 Astra, same brief | `council/r1/astra.md` | 7/10 |

## Model change during the round
- The owner, 14 Dec 2026, after the round started: "the council is still using the older version of astra when there
  is a newer much better one available i dont wan to have to babysit this every time or anything simmilar to it".
- The Astra seat was therefore re-run on GPT-6.3 Astra, the newest Astra in the catalogue, with the same brief.
  `astra63.md` is the Astra seat's report.
- `astra.md` comes from the older GPT-6.2 Astra. Treat it as extra evidence, not a seat. A finding of it that you
  reproduce on real files counts the same as any other, whoever raised it.
- `brief_astra63.md` was not itself checked at Step A, though its header says so. It differs from the passed
  `brief_astra.md` only in 8 path lines (report and scratch paths): see `council/r1/brief_astra63.diff`.
- Please check that the GPT-6.3 Astra report shows no sign of having read `astra.md`. Both cover the same sections, and
  `astra.md` sits in the same folder.
- The council skill, the global rules and the T3 gate now name each seat by family and take its newest version. Record
  a lesson about this in your global memory if you judge one useful.

## Step B
- Rule on every finding in the three seat reports, and on any finding in `astra.md` you reproduce. Follow JUDGE.md
  Step B.
- Each member read the whole report as a user would (their "Your focus" step 1). Do your own outcome read only if no
  report shows one.
- Reproduce every `INPUT: real` claim before it can block. Use only reading, grep, arithmetic, and the two scripts on
  a scratch copy as `brief_common.md` allows.
- Expect overlaps: several members raise the same claims. For example:
  - the 26x / 22x GPU-against-openQCD sentence;
  - the batch-table floor wording;
  - the "roughly 5% margin" of the GPU-oneMKL tie;
  - the "every one of the 441 entries" sentence.
  Merge them into one class each.
- For each block, give the smallest fix by construction, in report text, from files that already exist. The lead
  changes only `KNECHTLI_BENCH.md`, and only for blocks. Nothing is re-run.

## Rules
- Read-only on the candidate, the repository and `results/`.
- Do not start agents.
- Do not run benchmarks, `run.sh`, `cargo`, `scripts/gate.sh` or anything that uses the GPU or many cores.
- Commit nothing. Never read or print credentials.

## Output
Write the ruling to `/home/oussama/bismuth-knechtli-em1/council/r1/ruling.md`. Use the header lines `Ruling:`,
`Unit:`, `Round:` and `Blocking:`, then one line per finding, then the known-limits list and the follow-up list. Update
your memory. Your final message gives the ruling line, the blocking count and the path.
