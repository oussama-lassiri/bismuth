Step A: FIX
1. Live-server rules (lines 4, 105-119, 126): make every path absolute, give the one allowed script command, limit `data/`, `cnfg/` and `target/`, and forbid looking at other tenants. Text F1.
2. `INPUT` definitions (lines 98-101): split `real` into contradicted and unsupported, count the report itself as a source, and say that a number need not repeat the section 7 caveats. Text F2.
3. Out of scope (new section after line 84, one line after 128): there is no out-of-scope list; add one that also covers outside-world facts. Texts F3a and F3b.
4. Measure and sources (lines 38-50 and 55-70): put the counts in, name what is still untraced, and add the source files the brief leaves out. Text F4.
5. Main cases and focus (lines 26-34, 97, member line 88): sections 2, 8 and 9 have no main case, and no member has sections 8 and 9. Text F5.

Unit: knechtli-bench-report · Round: 1 · Judge: Claude Fable 5.2 · 14 Dec 2026
The fixes go into `brief_common.md` and the same lines of `brief_opus.md`, `brief_neon.md` and `brief_astra.md`
(with `<M>` filled in). Line numbers are those of `brief_common.md` as checked. Paste each text word for word; I will
re-check with a script (each replacement found once).

## What was checked (sha256)
- `brief_common.md` `cddf51c01a431c26b1f6fcc3f012291689afb3e9d740f60c23a5ea63bc25bd88`
- `brief_opus.md` `e3f11f1d134df3741483082015348339db79ada4258414ae5a717432ad3903fa`
- `brief_neon.md` `daee682f5501ea059f0b1f588abe98b9e5a365acc0e796e290b0757a7ea1f846`
- `brief_astra.md` `4413dc54454036ac3ff0e35d08a5086e45e37df5e60fbd9f29252bcf508c786c`
- `brief_judge_stepA.md` `4115b9256a47fe35d754c63f366e3511b959c7e26050c15eb6c7a2bb2573f6cf` (hashed, not read: my
  task came in the lead's message)
- candidate `004ebff92df760381165bd394647a4722f12d520f735cf706c6760c6c73efdc3`, equal to the repository's
  `KNECHTLI_BENCH.md` (`sha256sum`, both files).
- The three member briefs differ from `brief_common.md` only in lines 4, 88, 108 and 126 (`diff`).
- Closing check before this record was sent: the four brief hashes are unchanged, the repository HEAD is `e7d156f`
  and its only change is the untracked `KNECHTLI_BENCH.md`.

## Why each fix (evidence)
1. **Paths.** This judge run was given the same `Checkout:` line and its shell started, and reset after every call,
   in `/home/oussama/bismuth`. From there the brief's `cp -r results council/r1/<M>-scratch/results` fails or writes
   into the frozen repository, whose gate counts untracked non-Markdown lines. And `summarize.py:7` and `project.py:7`
   default to the real `results/` when run without a folder argument, then write their JSON there (`summarize.py:89`,
   `project.py:59`). The brief gives no command. `data/` is 3.4 GB and `cnfg/` 730 MB; a recursive grep from the
   checkout root reads both. Section 2 of the report names another user's CI campaign; nothing in the brief stops a
   member from listing other users' processes to check it.
2. **`real`.** By line 99 every claim "unsupported by a file on disk" is `real`. The report states outside-world
   facts no local file can settle (4,080 configurations, JUPITER's GH200 nodes, QUDA's standing, how the real study
   runs); each would come back as a `real` finding (global lesson of 18 Nov: 12 of 17 findings were `real` by a brief's
   own text). An "unsupported" finding has only one side to quote, and zero matches is not absence, so it must show
   its search. The list of sources leaves out the report itself, so a contradiction between two sections has no label.
   The owner's task (`owner_task.txt` lines 41-43) makes the section 7 box the place for caveats (a) to (e), and the
   box opens "Read this before quoting any number above" (candidate line 257). Without a line on that, each of about
   40 section 1 cells that does not repeat a caveat can come back as a finding.
3. **Out of scope.** JUDGE.md Step A requires the list. The brief has one sentence ("not a style review and not a
   re-run"). The harness is 895 lines and the library is in reach; without a line on them a member can review code
   instead of the report.
4. **Measure and sources.** The brief says "every number matches" with no count, and "by eye". I re-ran both scripts
   on a scratch copy: exit 0, and both JSON files, `summarize.out` and `project.out` are byte-identical (`cmp`); the
   real `results/` kept its mtime. I compared 41 section 1 values with `project.out` and the projection JSON: 41 of 41
   match after rounding. Only values were compared. `project.py:27-29` adds a set-up term the report's GPU cells do
   not print, and my grep found no line for the combined-share table in `project.py` or its JSON (0 hits for share,
   combined, saving). Sources the report rests on but the brief does not name: the openQCD import check (no file in
   `results/` contains 4.7e-14), `results/smoke/`, the three `stage*_console.txt`, `logs/build-*.log`, the `ms4.in`
   files, `meson_sched.h`, and the files behind the cited sizes and checksums. The CI-campaign sentence has no file:
   a count-only grep for `ci_sharding` and `shard` over the checkout (without `data`, `target`, `cnfg`, `gpu`,
   `openqcd`, `council`) and over HANDOFF, BENCHLOG and DECISIONS gave 0 hits.
5. **Main cases.** The finding format asks for a main case from 1 to 6. Section 2 is in Opus's focus but in no main
   case. Sections 8 and 9 are in nobody's focus. Section 9 is the "reproducible" half of the owner's request, and
   section 8 carries a number (about 70 s of deflation set-up).

## Accepted as written
- Outcome: one sentence, and it is what a reader gets.
- The gate is left out: the line holds. The only change is one untracked `.md` (`git status`), and `scripts/gate.sh`
  lines 58 and 63 skip `*.md` in both the diff and the untracked count.
- "Trace every number ... exhaustively" is not an invitation to expand: it is the measure, bounded by named sections
  of one 316-line file. "Ask what a reader would hit on this real report" is the right question.
- Budget: 40 to 80 tool calls and 40 minutes. "Already disclosed" list: keep it.
- Members and settings as planned.

## Replacement texts

### F1a: line 4 (member briefs: `<M>` filled in)
```
Owns: /home/oussama/bismuth-knechtli-em1/council/r1/<M>.md, /home/oussama/bismuth-knechtli-em1/council/r1/<M>-scratch/**
```

### F1b: replace lines 106-108 (the "Evidence means" bullet)
```
- **Paths:** your shell may start in `/home/oussama/bismuth`, the frozen repository (the judge's did). Use absolute
  paths in every command. A relative path can write into the repository.
- **Evidence means:** reading files, grep, `git log`/`show`/`diff`, arithmetic, and `summarize.py` or `project.py` run
  only on a copy of the results, with exactly these commands:
  `mkdir -p /home/oussama/bismuth-knechtli-em1/council/r1/<M>-scratch`
  `cp -r /home/oussama/bismuth-knechtli-em1/results /home/oussama/bismuth-knechtli-em1/council/r1/<M>-scratch/results`
  `python3 -I /home/oussama/bismuth-knechtli-em1/summarize.py /home/oussama/bismuth-knechtli-em1/council/r1/<M>-scratch/results 200`
  `python3 -I /home/oussama/bismuth-knechtli-em1/project.py /home/oussama/bismuth-knechtli-em1/council/r1/<M>-scratch/results`
  Never run either script without the folder argument: its default is the real `results/`, and it would overwrite the
  frozen JSON files.
- **Large folders:** `data/` (3.4 GB), `cnfg/` (730 MB) and `target/` are for `ls -l` and, where the report cites a
  checksum, one `sha256sum`. Leave them out of recursive greps (`--exclude-dir`). Recompute nothing from them: the
  accuracy numbers are traced to the logs.
- **Other tenants:** do not run `docker`, and do not list, read or quote other users' processes, containers or files,
  even to check the report's outside-load or CI-campaign sentences. Check those against `results/runlog.txt` and the
  discarded-attempt logs only.
```

### F1c: replace lines 114-115 (the "Writes" bullet)
```
- **Writes:** only `/home/oussama/bismuth-knechtli-em1/council/r1/<M>.md` and
  `/home/oussama/bismuth-knechtli-em1/council/r1/<M>-scratch/`. Never write under `/home/oussama/bismuth`,
  `/home/oussama/bismuth-knechtli-em1/results`, `/home/oussama/bismuth-knechtli-em1/data` or the candidate. You may
  read any file in the repository. The only git commands allowed there are `git -C /home/oussama/bismuth log`,
  `show` and `diff`; no checkout, stash or switch.
```

### F1d: line 126, first line of the "Report file" bullet
```
- **Report file:** `/home/oussama/bismuth-knechtli-em1/council/r1/<M>.md`. It starts with `Score: N/10` and `Round: 1`. Then:
```

### F2: replace lines 98-101 (the "Input" bullet)
```
- **Input:**
  - `INPUT: real` means one of two things. Say which.
    - **Contradicted:** a sentence, number or table cell of the report conflicts with a file on disk (logs, JSON,
      harness code, git history, HANDOFF, `owner_task.txt`) or with another place in the report itself. Quote both
      sides with `path:line`.
    - **Unsupported:** a measured number, or a claim about this run, has no source in any file under "Sources". Give
      the grep you ran and the folders it covered. The empty search is your evidence, and the lead may close the
      finding by naming the file.
  - `INPUT: constructed` means a reading the sentence does not state as written, or anything that would need a new
    run or a new computation to show.
  - Read each sentence, table row or bullet as written, with its own caption or cell text. Section 7 is the owner's
    required place for the caveats (a) to (e), so a number is not a finding because it does not repeat them. A
    sentence that is true as written is not a finding because it could carry more caveats.
```

### F3a: new section, inserted after line 84 (before "## Your focus")
```
## Out of scope
- Style, tone, length and layout.
- New measurements. Nothing is re-run, and a result that would need a new run is `INPUT: constructed`.
- The quality or design of the Bismuth library and of the harness. Read their code only to test a sentence of the
  report (for example "the wall time includes ..."). A defect that changes no sentence of the report goes on one line
  under "Outside this review" at the end of your report.
- Facts about the outside world that no local file can settle: the counts and sizes in the Wuppertal papers (such as
  the 4,080 configurations), JUPITER's hardware, QUDA's standing, how the real study is run. Do not look them up and
  do not report them as unsupported. List them once under "Not checkable locally". They are findings only where
  `owner_task.txt` or a repository file contradicts the report.
- The items under "Already disclosed in the report", except where the disclosure itself is inaccurate.
```

### F3b: add to the "Report file" list, after line 128
```
  - "Not checkable locally" and "Outside this review": one line per item, if any;
```

### F4a: replace lines 38-40 (the "Already traced by the lead" bullet)
```
- **Already traced by the lead, and re-run by the judge at Step A.** `summarize.py` and `project.py`, run on a copy of
  the logs, exit 0 and give byte-identical `summary_nev200.json`, `projection_nev200.json`, `summarize.out` and
  `project.out`. In section 1, 41 of 41 values match `project.out` and the projection JSON after rounding: 13 Step A
  totals, 8 Step A rates, 12 Step B cells, 4 batch rates and the 4 values of the 1,300 row. Only the values were
  compared. Not compared: the formulas printed in the cells (`project.py` lines 27-29 add a set-up term to the GPU
  lines), the combined-share table and its three bullets (no line for them in `project.py` or its JSON).
```

### F4b: add to the "Not yet traced" list, after line 50
```
  - the formulas printed in the section 1 cells, and the combined-share table with its three bullets;
  - the other tenant's CI campaign in section 2 (8 shards of `tests.ci_sharding`, browsers and API servers, started
    11:15 to 11:26): <LEAD: name the file and line that records it, or write "no file on disk; the lead saw it live">.
```

### F4c: add to "Sources", inside the "Raw logs" list, after line 64
```
  - `results/stage1_console.txt`, `stage2_console.txt`, `stage3_console.txt` and `results/smoke/` (the first run after
    the GPU library was rebuilt).
  - `results/ms4/*/ms4.in`: the openQCD solver and deflation settings.
  - `logs/build-dirac-gpu.log`, `build-meson-gpu.log`, `build-ms4.log`: the compiler flags the report cites.
```

### F4d: add to "Sources", after line 67 (the "Harness" bullet)
```
- Other code and inputs:
  - `openqcd/openQCD-2.4.3/modules/archive/archive.c`: the import check behind the 4.7e-14 plaquette bound. No log
    contains that number.
  - `bismuth-4c86b70/gpu/meson_sched.h`: the cost rule the harness reimplements.
  - `cnfg/Em1Per_n1`, `cnfg/Em1Opn_n1` and `data/`: sizes and checksums only.
```

### F5a: add main case 7, after line 34
```
7. How it was measured, the word list and the reproduce commands (sections 2, 8 and 9). Check commands and durations
   by reading `run.sh` and the timestamps in `results/runlog.txt`, never by running them.
```

### F5b: line 97
```
- **Main case** it hits (1 to 7 above).
```

### F5c: `brief_neon.md` line 88 (sections 8 and 9 go to Neon, whose sections are the shortest and who already reads the ms4 logs and `runlog.txt`)
```
2. Then trace every number and claim in your sections to its source, exhaustively: section 3 (Stage 1), section 4 (Stage 2, including the openQCD ms4 logs and every check), section 8 (the word list) and section 9 (the reproduce commands and their durations, by reading only).
```

## For the lead (not fixes)
- A re-check is needed only for the five texts. Send the four new sha256s with it. F4b holds one placeholder
  (`<LEAD: ...>`) that you fill in; every other text goes in word for word.
- Limits I will carry into the ruling whatever the round finds: outside-world facts are not verified by this review;
  the review traces the report to the logs and the harness code and does not recompute any logged result.
- The round-1 outcome read is mine at Step B if no member's report shows one. Do not repair the candidate before
  the three reports are in and ruled on.
