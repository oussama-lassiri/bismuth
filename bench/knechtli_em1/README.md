# Em1 benchmark harness, logs and council records

This branch keeps everything behind `KNECHTLI_BENCH.md`, the measured run of Bismuth at the scale of the Wuppertal
Em1 charmonium study (14 December 2026). The library code is unchanged: this branch adds files only.

It is a separate branch because the repository's frozen gate (`scripts/gate.sh`) allows at most 120 changed
non-Markdown lines per branch. The harness alone is about 1,100 lines, so it cannot sit on `astra-interim`.

| Path | What it is |
|---|---|
| `src/bin/bench_knechtli_em1.rs` | The benchmark program (`gpu`, `cpu`, `prep` and `tables` subcommands). |
| `bench/knechtli_em1/run.sh` | The runner used for the measured run, as it ran: `smoke`, `stage1`, `stage2`, `stage3`. |
| `bench/knechtli_em1/summarize.py`, `project.py` | Turn the logs into `results/summary_nev200.json` and the full-configuration projection. |
| `bench/knechtli_em1/results/` | Every raw log, the run log with outside-load accounting, openQCD's own logs and inputs, discarded attempts, checksums. |
| `bench/knechtli_em1/logs/` | Build logs. |
| `bench/knechtli_em1/council/` | The council review of the report: briefs, member reports, the judge's rulings and its memory. |

**Not included**
- The 3.6 GB of perambulators and table inputs (`data/`) and the two 382 MB gauge files (`cnfg/`): too large for git.
  `results/inputs.sha256` and `results/artifacts.sha256` record their checksums.
- The openQCD 2.4.3 sources and build, and the rebuilt GPU libraries.

**Reproducing**
`run.sh` was run from `/home/oussama/bismuth-knechtli-em1`. That folder holds a `git archive 4c86b70` export with
this benchmark program added, plus `gpu/`, `cnfg/`, `data/` and `openqcd/`. It uses absolute paths for the vendor
libraries and the host's quiet-check script. Read it before running: it uses up to 24 cores and the GPU.
