Council review, round 1 of at most 3: a read-only quality review of our own benchmark report, local files only.

Checkout: /home/oussama/bismuth-knechtli-em1
Owns: /home/oussama/bismuth-knechtli-em1/council/r1/astra63.md, /home/oussama/bismuth-knechtli-em1/council/r1/astra63-scratch/**

## Principle
The owner asked for an honest, reproducible measurement of the Bismuth library at the full scale of the Wuppertal Em1
charmonium pipeline (48 x 24^3 lattice, 800 equations per source time, 441-entry tables), written up as a plain-English
report, `KNECHTLI_BENCH.md`, that other people will quote. This review exists so that nobody quoting that report is
misled. Every number must trace to a measured file on disk. Every comparison must state its scope: hardware against
software, solves only against solves plus projection, measured against extrapolated. The owner's required parts must be
present and true. This is not a style review and not a re-run of the benchmark.

Protected: this is a live shared server, and other tenants' services run on it. The Bismuth repository
(`/home/oussama/bismuth`) and the measured results are frozen for this review.

## The candidate (frozen)
- `council/candidate_KNECHTLI_BENCH.md`, sha256 `004ebff92df760381165bd394647a4722f12d520f735cf706c6760c6c73efdc3`.
  It is a byte-identical copy of `/home/oussama/bismuth/KNECHTLI_BENCH.md` (untracked, not committed). Review the copy.
- The owner's task, verbatim: `council/owner_task.txt`.

## Outcome
A reader who quotes any number or conclusion in the report gets one that is true to the measured data and correctly
scoped.

## Main cases on real input
1. The opening paragraph: what most readers will quote.
2. The bottom line (section 1). This covers the Step A table, the Step B table, the 1,300 row, the combined-share table
   and its three bullets (fresh run, CPU against CPU, re-analysis).
3. The CPU-against-CPU and GPU-against-CPU claims and the accuracy checks (sections 3 and 4).
4. The 441-table accuracy and memory figures, and the inferred cause of Bismuth CPU's slow tables (section 5).
5. The resource and accuracy ledger (section 6) and the mandatory "What this does NOT prove yet" box (section 7),
   checked against the owner's items (a) to (e).
6. Fidelity to the owner's task: anything the task required that the report omits or misstates.
7. How it was measured, the word list and the reproduce commands (sections 2, 8 and 9). Check commands and durations
   by reading `run.sh` and the timestamps in `results/runlog.txt`, never by running them.

## Measure and its latest numbers
The measure is a claim-to-source trace.
- **Already traced by the lead, and re-run by the judge at Step A.** `summarize.py` and `project.py`, run on a copy of
  the logs, exit 0 and give byte-identical `summary_nev200.json`, `projection_nev200.json`, `summarize.out` and
  `project.out`. In section 1, 41 of 41 values match `project.out` and the projection JSON after rounding: 13 Step A
  totals, 8 Step A rates, 12 Step B cells, 4 batch rates and the 4 values of the 1,300 row. Only the values were
  compared. Not compared: the formulas printed in the cells (`project.py` lines 27-29 add a set-up term to the GPU
  lines), the combined-share table and its three bullets (no line for them in `project.py` or its JSON).
- **Not yet traced (your job).** Everything else, especially numbers that are in neither JSON:
  - the 4.7e-14 plaquette bound;
  - thermal-throttle counts;
  - outside-load figures and attempt counts, and the load averages of 1.5 to 22.4;
  - the 27 s wall time against 38 s of CPU time;
  - commit dates;
  - the HANDOFF quotes (62.5 ms, 251.14 / 337.34 ms, 91.2 / 98.2 ms);
  - VmHWM, VRAM and temperatures;
  - the gamma-5 numbers and the GPU-against-CPU differences;
  - every ratio and percentage.
  - the formulas printed in the section 1 cells, and the combined-share table with its three bullets;
  - the other tenant's CI campaign in section 2 (8 shards of `tests.ci_sharding`, browsers and API servers, started
    11:15 to 11:26): no file in the run folder records it; the lead saw it live in a process listing during the run.
    Treat its details as the lead's unverified claim, and check only what `results/runlog.txt` and
    `results/stage2_contaminated/` show (timestamps, outside load, the slower openQCD rate).
- **The repository gate is left out of this round.** A Markdown-only untracked file cannot reach `scripts/gate.sh`'s
  correctness, frozen-file, spill or bench checks, and its line cap excludes `.md`. It passed (`GATE PASS loc=0/120`) at
  the end of the run.

## Sources
- Raw logs:
  - `results/*.log`: RESULT lines.
  - `results/*.rusage`.
  - `results/runlog.txt`: unit START and END lines with load, temperatures and throttle counters, plus the outside-load
    accounting and retries.
  - `results/ms4/*/log/*.ms4.log`: openQCD's own logs.
  - `results/s2_openqcd_*.log`: GNU time -v output.
  - Discarded attempts: `results/contaminated/` and `results/stage2_contaminated/`.
  - `results/inputs.sha256`, `results/artifacts.sha256`.
  - `results/stage1_console.txt`, `stage2_console.txt`, `stage3_console.txt` and `results/smoke/` (the first run after
    the GPU library was rebuilt).
  - `results/ms4/*/ms4.in`: the openQCD solver and deflation settings.
  - `logs/build-dirac-gpu.log`, `build-meson-gpu.log`, `build-ms4.log`: the compiler flags the report cites.
- Derived: `results/summary_nev200.json`, `results/projection_nev200.json`, `council/measure/summarize.out`,
  `council/measure/project.out`.
- Harness: `bismuth-4c86b70/src/bin/bench_knechtli_em1.rs` (895 lines), `run.sh`, `summarize.py`, `project.py`.
- Other code and inputs:
  - `openqcd/openQCD-2.4.3/modules/archive/archive.c`: the import check behind the 4.7e-14 plaquette bound. No log
    contains that number.
  - `bismuth-4c86b70/gpu/meson_sched.h`: the cost rule the harness reimplements.
  - `cnfg/Em1Per_n1`, `cnfg/Em1Opn_n1` and `data/`: sizes and checksums only.
- The Bismuth repository, read-only: `/home/oussama/bismuth/HANDOFF.md`, `BENCHLOG.md`, `DECISIONS.md`, `git log`,
  and `src/complex.rs` (`verify_cancelled`).
- Treat the report, and anything else the lead wrote, as claims, not facts.

## Already disclosed in the report
Check these for accuracy; do not re-report them as new.
- The load-average test was replaced by per-unit outside-load accounting (section 2).
- GPU-against-CPU perambulator entries for periodic light miss 1e-12 relative (2.0e-12). Full solution vectors agree
  only to about 1e-10.
- Batch-table entries pass only with the stated absolute floor (1e-15 of the table's largest entry).
- The 1,300 row uses generated inputs.
- openQCD's and Bismuth's 16-equation samples are matched in kind, not bit-identical sources.
- The open-boundary GPU Step A lines are extrapolated from an interior slice.
- AGENTS.md section 7 (benchmark only through `bench_openblas`) was set aside on the owner's request.
- Stage 1 ran before the outside-load accounting existed.
- The cause of Bismuth CPU's slow tables is inferred, not profiled.
- openQCD's lines are solves only; the GPU lines include projection.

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

## Your focus
1. Read the whole report once the way a user would. Would a physicist, or the owner, quoting it be misled anywhere?
2. Then trace every number and claim in your sections to its source, exhaustively: section 5 (Stage 3), section 6 (the ledger), section 7 (the box, against the owner's items (a) to (e)) and main case 6 (the owner's task in council/owner_task.txt against the whole report).
Ask "what would a reader hit on this real report?", not what could be imagined.

## Finding format (one block per finding)
- **Grade:**
  - P1: a headline number or conclusion is wrong, or its scope is misstated, so a reader would quote a different result
    (who is faster, by how much, whether an accuracy target passed).
  - P2: a secondary number or claim is wrong or unsupported, or a required element is missing or misstated.
  - P3: minor precision or wording that cannot change a conclusion.
- **Main case** it hits (1 to 7 above).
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
- **Evidence:** the candidate's `path:line`, the source `path:line` it conflicts with, the command you ran, and the
  smallest text fix.

## Rules for this live server
- **Paths:** your shell may start in `/home/oussama/bismuth`, the frozen repository (the judge's did). Use absolute
  paths in every command. A relative path can write into the repository.
- **Evidence means:** reading files, grep, `git log`/`show`/`diff`, arithmetic, and `summarize.py` or `project.py` run
  only on a copy of the results, with exactly these commands:
  `mkdir -p /home/oussama/bismuth-knechtli-em1/council/r1/astra63-scratch`
  `cp -r /home/oussama/bismuth-knechtli-em1/results /home/oussama/bismuth-knechtli-em1/council/r1/astra63-scratch/results`
  `python3 -I /home/oussama/bismuth-knechtli-em1/summarize.py /home/oussama/bismuth-knechtli-em1/council/r1/astra63-scratch/results 200`
  `python3 -I /home/oussama/bismuth-knechtli-em1/project.py /home/oussama/bismuth-knechtli-em1/council/r1/astra63-scratch/results`
  Never run either script without the folder argument: its default is the real `results/`, and it would overwrite the
  frozen JSON files.
- **Large folders:** `data/` (3.4 GB), `cnfg/` (730 MB) and `target/` are for `ls -l` and, where the report cites a
  checksum, one `sha256sum`. Leave them out of recursive greps (`--exclude-dir`). Recompute nothing from them: the
  accuracy numbers are traced to the logs.
- **Other tenants:** do not run `docker`, and do not list, read or quote other users' processes, containers or files,
  even to check the report's outside-load or CI-campaign sentences. Check those against `results/runlog.txt` and the
  discarded-attempt logs only.
- **Never run:**
  - `run.sh`, `quiet.sh`, the `bench_knechtli_em1` binary, openQCD `ms4`, `mpirun`;
  - `cargo build`, `test` or `bench`, or `scripts/gate.sh`;
  - `nvidia-smi` loops;
  - anything that uses the GPU, or more than one core for more than a few seconds.
- **Writes:** only `/home/oussama/bismuth-knechtli-em1/council/r1/astra63.md` and
  `/home/oussama/bismuth-knechtli-em1/council/r1/astra63-scratch/`. Never write under `/home/oussama/bismuth`,
  `/home/oussama/bismuth-knechtli-em1/results`, `/home/oussama/bismuth-knechtli-em1/data` or the candidate. You may
  read any file in the repository. The only git commands allowed there are `git -C /home/oussama/bismuth log`,
  `show` and `diff`; no checkout, stash or switch.
- **Also:**
  - Commit nothing.
  - Do not read other members' files in `council/r1/`.
  - Never read or print credentials.
  - Stop only processes you started.
- **Missing tool:** end your report with
  `Tool: <name> - unavailable: <cause>; tried: <what>; fallback: <what>`.

## Budget and report
- **Budget:** about 40 to 80 tool calls, with a soft time box of 40 minutes.
- **Report file:** `/home/oussama/bismuth-knechtli-em1/council/r1/astra63.md`. It starts with `Score: N/10` and `Round: 1`. Then:
  - the findings, P1 first;
  - "Checked and true": one line per section, with how many claims you traced;
  - "Not checkable locally" and "Outside this review": one line per item, if any;
  - your token count, if you can see it.
- **Final message:** the score line, the number of findings per grade, and the report path.
