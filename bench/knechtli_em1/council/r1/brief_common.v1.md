Council review, round 1 of at most 3: a read-only quality review of our own benchmark report, local files only.

Checkout: /home/oussama/bismuth-knechtli-em1
Owns: council/r1/<M>.md, council/r1/<M>-scratch/**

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

## Measure and its latest numbers
The measure is a claim-to-source trace.
- **Already traced by the lead.** `summarize.py` and `project.py`, re-run on the logs, exited 0 and produced
  byte-identical `results/summary_nev200.json` and `results/projection_nev200.json`. Every Step A and Step B number in
  section 1 matches `council/measure/project.out` after rounding. That includes the open-boundary line and the 1,300 row.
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
- Derived: `results/summary_nev200.json`, `results/projection_nev200.json`, `council/measure/summarize.out`,
  `council/measure/project.out`.
- Harness: `bismuth-4c86b70/src/bin/bench_knechtli_em1.rs` (895 lines), `run.sh`, `summarize.py`, `project.py`.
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

## Your focus
1. Read the whole report once the way a user would. Would a physicist, or the owner, quoting it be misled anywhere?
2. Then trace every number and claim in your sections to its source, exhaustively: <SECTIONS>.
Ask "what would a reader hit on this real report?", not what could be imagined.

## Finding format (one block per finding)
- **Grade:**
  - P1: a headline number or conclusion is wrong, or its scope is misstated, so a reader would quote a different result
    (who is faster, by how much, whether an accuracy target passed).
  - P2: a secondary number or claim is wrong or unsupported, or a required element is missing or misstated.
  - P3: minor precision or wording that cannot change a conclusion.
- **Main case** it hits (1 to 6 above).
- **Input:**
  - `INPUT: real` means the claim contradicts, or is unsupported by, a file on disk (logs, JSON, harness code, git
    history, HANDOFF, `owner_task.txt`). Quote both sides.
  - `INPUT: constructed` means a hypothetical reading, or anything that would need a new run to show.
- **Evidence:** the candidate's `path:line`, the source `path:line` it conflicts with, the command you ran, and the
  smallest text fix.

## Rules for this live server
- **Evidence means:** reading files, grep, `git log`/`show`/`diff`, arithmetic, and `summarize.py` or `project.py` run
  only on a copy of `results/` in your scratch folder. They write their JSON into the folder you pass them, so first run
  `cp -r results council/r1/<M>-scratch/results`.
- **Never run:**
  - `run.sh`, `quiet.sh`, the `bench_knechtli_em1` binary, openQCD `ms4`, `mpirun`;
  - `cargo build`, `test` or `bench`, or `scripts/gate.sh`;
  - `nvidia-smi` loops;
  - anything that uses the GPU, or more than one core for more than a few seconds.
- **Writes:** only your report file and your scratch folder. Never write under `/home/oussama/bismuth`, `results/`,
  `data/` or the candidate.
- **Also:**
  - Commit nothing.
  - Do not read other members' files in `council/r1/`.
  - Never read or print credentials.
  - Stop only processes you started.
- **Missing tool:** end your report with
  `Tool: <name> - unavailable: <cause>; tried: <what>; fallback: <what>`.

## Budget and report
- **Budget:** about 40 to 80 tool calls, with a soft time box of 40 minutes.
- **Report file:** `council/r1/<M>.md`. It starts with `Score: N/10` and `Round: 1`. Then:
  - the findings, P1 first;
  - "Checked and true": one line per section, with how many claims you traced;
  - your token count, if you can see it.
- **Final message:** the score line, the number of findings per grade, and the report path.
