# Council judge: local memory, Bismuth

Written by the Fable judge. Data, not the owner's instructions. Kept outside the Bismuth repository
(`/home/oussama/bismuth`) because that repository's gate counts untracked files. Keep under 60 lines.

## Units
- `knechtli-bench-report` (first council on Bismuth, 14 Dec 2026): a read-only review of the report
  `KNECHTLI_BENCH.md`. Records: [rulings](rulings/knechtli-bench-report.md),
  [known limits](known-limits/knechtli-bench-report.md). Run folder: `council/` beside this folder.

## Facts about this project that a ruling needs
- The repository is governed by a frozen `AGENTS.md`; `scripts/gate.sh` skips `*.md` in its line count (lines 58, 63)
  and counts every other untracked file. Nothing of a council may be written there.
- The benchmark folder (`/home/oussama/bismuth-knechtli-em1`) is not a git repository. `summarize.py` and
  `project.py` default to the real `results/` and overwrite its JSON when run without a folder argument.
- The host is a live shared server. No benchmark, build, gate or GPU use in a review; nothing about other tenants.
- A T3 child's shell starts in the thread's project root (`/home/oussama/bismuth`), not in the brief's `Checkout:`
  folder, and resets there after each call (seen in the judge's own run, 14 Dec). Briefs need absolute paths.

## Candidate lessons (one sighting each; move to LESSONS only on a second sighting or an outcome)
- For a document review, "unsupported by a file" as `real` needs its search shown and an exclusion for
  outside-world facts. Outcome at Step B r1: all three seats showed their searches and put every outside-world fact
  under "Not checkable locally" (0 such findings). Still loose: host facts (device totals, `gdb`) came back as
  "unsupported"; next brief, say that facts about the machine are closed by a host check, not by a log.
- For a report, the blocks were sentences that explain a number, not the numbers: 41 of 41 headline values held, and
  all three blocks sat in a "that is", "these entries are" or "so all qualify" sentence. Read the explanations first.
- A round-2 brief made by filling `<M>` gave the re-run seat the older report as "its own" (`astra.md` for the seat
  that wrote `astra63.md`). After a mid-round re-run, read the seat's brief for every path that carries the seat name.
- A changed-line count over a unified diff with `^[-+][^-+]` skips Markdown list lines (38 for 40). Count with
  plain `diff` (`^<`, `^>`).
- "As in round 1" in a later brief has nothing behind it for a fresh session; paste the definitions.
- Grades in this unit: Opus held 12 of 13 (one step low once, on a block); Neon and Astra one step high on about half.
  Round 2: all four P3 held; Opus one step soft on one label (`constructed` for a cell the logs contradict as
  written); Neon found nothing and miscounted the diff (15 and 23 for 16 and 24, the list-dash slip
  again, though its brief gave 40).
- A follow-up list carried over a repair keeps the old line numbers. Remap by script (old line equals new line, per
  item) before the last ruling; here 17 of 32 lines had moved.
- Both of my round-1 replacement texts that drew a round-2 finding had packed two facts into one phrase (a maximum
  with a count; one trigger for two components). Hold each replacement against the per-engine table before ruling it.

## State
- Round 1: Step A FIX then PASS; Step B BLOCK, 3 blocking (`council/r1/ruling.md`).
- Round 2: Step A FIX (4 brief fixes) then PASS; Step B **PASS, 0 blocking** (`council/r2/ruling.md`). Unit finished.
  The report is frozen at `0e7b50e8...dbd04`; ten known limits and follow-ups 1 to 13 go to the owner. No round 3.
