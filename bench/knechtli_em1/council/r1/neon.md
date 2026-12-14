Score: 7/10
Round: 1

# Council Review (Round 1) — `candidate_KNECHTLI_BENCH.md`

Candidate reviewed: `/home/oussama/bismuth-knechtli-em1/council/candidate_KNECHTLI_BENCH.md` (sha256 `004ebff92df760381165bd394647a4722f12d520f735cf706c6760c6c73efdc3`).

---

## Findings

### Finding 1 — GPU-vs-openQCD speedup ratios (`26×` / `22×`) attach to host-copy wall times (`48.6 ms` / `164.2 ms`), whose true ratios are `15×` / `19×`
- **Grade:** P1
- **Main case:** 3 (CPU-against-CPU and GPU-against-CPU claims, section 4)
- **Input:** `INPUT: real` — **Contradicted**
- **Evidence:**
  - Candidate (`council/candidate_KNECHTLI_BENCH.md:178-181`):
    > the RTX 5080 solved the same 16 sources at 27.8 ms (charm) and 143.6 ms (light, periodic) per equation of GPU time. Counting the host copies of full solution vectors, that is 48.6 ms and 164.2 ms. That is 26× (charm) and 22× (light, against openQCD's deflated solver) faster than openQCD on 24 cores.
  - Sources:
    - `/home/oussama/bismuth-knechtli-em1/results/s2_bismuth_cpu_per_charm_nev200.log:7`: `pass=warm nrhs=16 wall_ms=777.0 device_ms=445.5 ms_per_rhs_wall=48.56 ms_per_rhs_device=27.84`
    - `/home/oussama/bismuth-knechtli-em1/results/s2_bismuth_cpu_per_light_nev200.log:7`: `pass=warm nrhs=16 wall_ms=2627.9 device_ms=2297.5 ms_per_rhs_wall=164.24 ms_per_rhs_device=143.59`
    - `/home/oussama/bismuth-knechtli-em1/results/ms4/per_charm_sap/log/Em1Per_.ms4.log:49`: `Dirac equation solved in 7.36e-01 sec per source field`
    - `/home/oussama/bismuth-knechtli-em1/results/ms4/per_light_dfl/log/Em1Per_.ms4.log:69`: `Dirac equation solved in 3.17e+00 sec per source field`
  - Command / arithmetic (`python3 -I` on raw log values):
    - Device time only: `736 / 27.84 = 26.44×` (`26×`), `3170 / 143.59 = 22.08×` (`22×`).
    - Counting host copies (`48.56 ms` and `164.24 ms`, the immediate antecedent of `"That"`): `736 / 48.56 = 15.16×` (`15×`), `3170 / 164.24 = 19.30×` (`19×`).
  - Smallest text fix: Replace `"That is 26× (charm) and 22× (light, against openQCD's deflated solver) faster than openQCD on 24 cores."` with `"Against openQCD on 24 cores (deflated for light), GPU solve time alone is 26× (charm) and 22× (light) faster; counting the host copies, it is 15× and 19× faster."`

### Finding 2 — 6-table batch accuracy disclosure misstates the absolute floor (`batch max` vs `table max`, difference floor vs entry magnitude) and asserts without log evidence that the 2–5 entries are `"pure cancellation noise, below 1e-15 of the table's largest entry"`
- **Grade:** P1
- **Main case:** 4 and 5 (441-table accuracy in section 5 and ledger in section 6)
- **Input:** `INPUT: real` — **Contradicted** (against harness code and logs) and **Unsupported** (entry magnitudes not logged)
- **Evidence:**
  - Candidate:
    - `council/candidate_KNECHTLI_BENCH.md:215-217`:
      > 6-table batch (2,646 entries): 2 entries exceed 1e-12 relative for Bismuth CPU and for the GPU. oneMKL's own other threading mode has 3, OpenBLAS 3–5; the largest is 4.1e-12. These entries are pure cancellation noise, below 1e-15 of the table's largest entry. With that stated absolute floor, **0 failures for every engine**.
    - `council/candidate_KNECHTLI_BENCH.md:250`:
      > `| Largest 441-table difference from oneMKL | 1.2e-13 on the single real table; 4.1e-12 on cancellation-noise entries of the batch (0 failures with floor) |`
  - Sources contradicting the floor description:
    - `/home/oussama/bismuth-knechtli-em1/bismuth-4c86b70/src/bin/bench_knechtli_em1.rs:868`: `let scale = rf.iter().map(|z| z[0].hypot(z[1])).fold(0f64, f64::max);` — `rf` holds all `6 × 441 = 2,646` entries of the 6-table batch, so `scale` is the **6-table batch maximum** (`table_scale=3.981e-4` in `results/s3_batch6_n800_mkl-inner_r0.log:1`), which is `2,986×` larger than the `t = 24` single table's own largest entry (`table_scale=1.333e-7` in `results/s3_single_n800_mkl-inner_r0.log:1`).
    - `/home/oussama/bismuth-knechtli-em1/bismuth-4c86b70/src/bin/bench_knechtli_em1.rs:876-877`:
      `if d > 1e-12 * m { over_rel += 1; }`
      `if d > 1e-12 * m + 1e-15 * scale { fails += 1; }`
      The check puts an absolute floor of `1e-15 * scale` on the **difference** `d`, not on the **entry magnitude** `m`. For an entry with `d / m = 4.136e-12` (`results/s3_batch6_n800_gpu_r1.log:1`), `fails == 0` only constrains `m <= (1e-15 * 3.981e-4) / 3.136e-12 = 1.27e-7` (up to `3.2e-4` of the batch max, or the full scale of the `t = 24` table), not `m < 1e-15 * scale`.
  - Unsupported grep (`grep -rnE "10\^8|1e-8|1e8|cancel|noise|ci_sharding|real up to|qualify" /home/oussama/bismuth-knechtli-em1/results /home/oussama/bismuth-knechtli-em1/logs`): zero matches. No file in `results/` or `logs/` records the magnitudes `m` of those 2–5 entries.
  - Smallest text fix: Replace lines 216–217 with `"With the harness's absolute difference floor (1e-15 of the 6-table batch's largest entry, 3.98e-4; i.e. d ≤ 1e-12·|ref| + 1e-15·batch_max), **0 failures for every engine** (the magnitudes of those 2–5 entries are not logged separately)."` and in line 250 replace `"on cancellation-noise entries of the batch"` with `"on 2–5 entries of the 6-table batch (0 failures with the 1e-15 × batch-max difference floor)"`.

### Finding 3 — Section 9 overstates Stage 3's reproduce runtime as `about 40 min` vs the logged `16 min` (`2.5×` too high)
- **Grade:** P2
- **Main case:** 7 (Reproduce commands and durations, section 9)
- **Input:** `INPUT: real` — **Contradicted**
- **Evidence:**
  - Candidate (`council/candidate_KNECHTLI_BENCH.md:308-309`):
    > `./run.sh stage2      # Bismuth CPU + openQCD 2.4.3 samples (about 15 min on a quiet host)`
    > `./run.sh stage3      # tables: 3 rotated rounds, fresh process per engine (about 40 min)`
  - Sources:
    - `/home/oussama/bismuth-knechtli-em1/results/runlog.txt:96`: `== 2026-12-14T12:01:44+01:00 idle check: 22.36 19.71 17.10` (start of Stage 3)
    - `/home/oussama/bismuth-knechtli-em1/results/runlog.txt:311`: `== 2026-12-14T12:17:33+01:00 END   s3_single_n1300_mkl-outer_r3 ...` (end of Stage 3)
    - Elapsed Stage 3 rounds: **15 min 49 s** (even including the 10 contaminated `mkl-inner` batch6 retries).
    - `/home/oussama/bismuth-knechtli-em1/results/s3_prep_nev200.log:6`: `18.24 s 2847292 KiB` (`run.sh:190` runs `prep` only if `data/s3_nev200/F_single.bin` is absent). Total with `prep`: **16 min 7 s**.
    - (Secondary note on line 308: kept Stage 2 ran from `results/runlog.txt:63` `11:48:54` to `results/runlog.txt:95` `12:01:43` = `12 min 49 s` with one 71 s retry, or `11 min 13 s` from `11:50:30` without retry.)
  - Command run: read `results/runlog.txt` lines 63, 95, 96, 311 and `results/s3_prep_nev200.log` line 6.
  - Smallest text fix: Change `(about 40 min)` on line 309 to `(about 16 min)` (and optionally `(about 15 min on a quiet host)` on line 308 to `(about 12 min on a quiet host)`).

### Finding 4 — Claim that one component of every one of the 441 entries is `> 10⁸` times smaller than the largest entry ("all 441 qualify") has no source on disk
- **Grade:** P2
- **Main case:** 4 and 1 (inferred cause of slow Bismuth CPU tables, opening paragraph and section 5)
- **Input:** `INPUT: real` — **Unsupported**
- **Evidence:**
  - Candidate:
    - `council/candidate_KNECHTLI_BENCH.md:16`: `in these tables every one of the 441 entries has such a component (section 5).`
    - `council/candidate_KNECHTLI_BENCH.md:226-227`: `1. In every one of these tables, one component (real or imaginary) of each of the 441 entries is more than 10⁸ times smaller than the largest entry. These correlators are real up to rounding by symmetry, so all 441 qualify.`
  - Grep run (`grep -rnE "10\^8|1e-8|1e8|cancel|noise|ci_sharding|real up to|qualify" /home/oussama/bismuth-knechtli-em1/results /home/oussama/bismuth-knechtli-em1/logs`): zero matches. Neither `bench_knechtli_em1.rs`, `summarize.py`, `results/s3_*.log`, `results/s3_prep_nev200.log`, nor `results/summary_nev200.json` computes or logs the per-component ratios of the 441 entries or how many entries trigger `verify_cancelled`.
  - Code check (`/home/oussama/bismuth/src/complex.rs:1035-1048`): `verify_cancelled` triggers per entry against `1e-11` of that entry's own inner-product bound (`bre`, `bim`, `b3`), not `1e-8` of the table's largest entry. Also, saying `"one component (real or imaginary)"` does not align with `"These correlators are real up to rounding by symmetry"` (if all were real, only the imaginary part would vanish).
  - Smallest text fix: Replace fact 1 on lines 226–227 with an unquantified statement of the symmetry mechanism (or log a saved check file outside this frozen review), and soften line 16 from `"every one of the 441 entries has such a component"` to `"symmetry makes one component of these correlators cancel to rounding noise"`.

### Finding 5 — Specific CI-campaign attribution (`8 shards of tests.ci_sharding`, browsers/API servers, `started between 11:15 and 11:26`) has no source on disk, and is used in Section 6 to defend Stage 1
- **Grade:** P2
- **Main case:** 5 and 7 (host quietness / contamination disclosure, sections 2 and 6)
- **Input:** `INPUT: real` — **Unsupported**
- **Evidence:**
  - Candidate:
    - `council/candidate_KNECHTLI_BENCH.md:104-107`: `Another user's CI test campaign (8 shards of tests.ci_sharding, plus browsers and API servers, started between 11:15 and 11:26) ran during it, and openQCD ran 2.7× slow (1.99 s per charm equation instead of 0.74 s). ... Stage 1 had finished at 11:12, before that campaign started.`
    - `council/candidate_KNECHTLI_BENCH.md:253`: `Stage 1 ran before the accounting existed; it finished at 11:12, before the other tenant's CI started (11:15–11:26).`
  - Grep run (`grep -rnE "ci_sharding" /home/oussama/bismuth-knechtli-em1/results /home/oussama/bismuth-knechtli-em1/logs`): zero matches.
  - What the logs do verify: `results/runlog.txt:1-10` confirms Stage 1 finished at `11:12:19` (without outside-load accounting); `results/runlog.txt:11-25` and `results/stage2_contaminated/ms4/per_charm_sap/log/Em1Per_.ms4.log:49` confirm heavy host load during the first Stage 2 run (load climbing to `50.40`, openQCD charm `1.99 s` vs `0.736 s` = `2.70×` slower). No saved file records the process names, shard count, or `11:15–11:26` start timestamps.
  - Smallest text fix: Report only what the saved logs show (heavy external CPU load during the first Stage 2 attempt between `11:15` and `11:31`, slowing openQCD charm by `2.7×`; Stage 1 ended at `11:12` before outside-load accounting was added), or mark the process details and start times as live observations not saved in the run logs.

### Finding 6 — Section 4 same-slice γ₅-Hermiticity omits open-boundary light (`2.1e-12`) and describes same-slice checks as comparing two independently computed blocks
- **Grade:** P3
- **Main case:** 3 (accuracy checks, section 4)
- **Input:** `INPUT: real` — **Contradicted**
- **Evidence:**
  - Candidate (`council/candidate_KNECHTLI_BENCH.md:196-198`):
    > - **γ₅-Hermiticity of the 800 × 800 perambulators.** This compares a block with the conjugate transpose, sign-flipped by γ₅, of an independently computed block.
    >   - Same-slice blocks (t = 16 → 16 and 24 → 24): 1.1e-12 (charm) and 4.5–4.6e-12 (light), relative.
  - Sources:
    - `/home/oussama/bismuth-knechtli-em1/results/s1_gpu_opn_light_nev200.log:6`: `RESULT what=g5 bc=opn quark=light pair=16<-16 g5_err=2.078e-12 block_frob=7.684e0` (`2.1e-12` for open light; `4.5–4.6e-12` is periodic light only, `results/s1_gpu_per_light_nev200.log:8-9`).
    - `/home/oussama/bismuth-knechtli-em1/bismuth-4c86b70/src/bin/bench_knechtli_em1.rs:308-311`: `perambulator_g5_error(&bt, &bt, n_ev)` — same-slice checks compare a block with itself, not an independently computed block (only lines 313–318 compare two independently solved slices).
  - Command run: read `results/s1_gpu_opn_light_nev200.log:6`, `results/s1_gpu_per_light_nev200.log:8-9`, and `bismuth-4c86b70/src/bin/bench_knechtli_em1.rs:308-319`.
  - Smallest text fix: Change line 196–198 to `"This compares a block with its γ₅-sign-flipped conjugate transpose (the same block for t → t, or an independently computed block for 24 ← 16 against 16 ← 24)."` and `"Same-slice blocks (t = 16 → 16 and 24 → 24): 1.1e-12 (charm), 4.5–4.6e-12 (light, periodic), and 2.1e-12 (light, open), relative."`

### Finding 7 — Section 6 reports GPU SM clock `up to 2,865 MHz`, contradicting Stage 2 logs (`2,887 MHz`)
- **Grade:** P3
- **Main case:** 5 (Resource and accuracy ledger, section 6)
- **Input:** `INPUT: real` — **Contradicted**
- **Evidence:**
  - Candidate (`council/candidate_KNECHTLI_BENCH.md:251`):
    > `| GPU temperature / power | up to 70 °C, 355 W; SM clock up to 2,865 MHz |`
  - Sources:
    - `/home/oussama/bismuth-knechtli-em1/results/s2_bismuth_cpu_per_light_nev200.log:9`: `gpu_sm_clock_mhz=202..2887`
    - `/home/oussama/bismuth-knechtli-em1/results/s2_bismuth_cpu_opn_charm_nev200.log:9`: `gpu_sm_clock_mhz=202..2887`
    - `/home/oussama/bismuth-knechtli-em1/results/s2_bismuth_cpu_opn_light_nev200.log:9`: `gpu_sm_clock_mhz=202..2887`
    - `/home/oussama/bismuth-knechtli-em1/results/s2_bismuth_cpu_per_charm_nev200.log:9`: `gpu_sm_clock_mhz=202..2880`
    (`2,865 MHz` was the Stage 1 maximum only.)
  - Command run: `grep -n "gpu_sm_clock_mhz" /home/oussama/bismuth-knechtli-em1/results/s2_bismuth_cpu_*_nev200.log`.
  - Smallest text fix: Change `2,865 MHz` on line 251 to `2,887 MHz`.

### Finding 8 — Section 1 Step A GPU formula omits `+ 2.2 s setup` from `project.py`, so the printed cell formula gives `35.8 min` rather than `35.9 min`
- **Grade:** P3
- **Main case:** 2 (The bottom line, Step A table, section 1)
- **Input:** `INPUT: real` — **Contradicted**
- **Evidence:**
  - Candidate (`council/candidate_KNECHTLI_BENCH.md:30`):
    > `| **Charm** (m0 = +0.15) | ... | **35.9 min** X = 48 × 44.8 s (one full 800-equation slice M) |`
    (Similarly line 37 `36.0 min` for open charm includes `2.2 s` setup; `48 × 44.9337 s = 35.95 min -> 35.9 min` without it.)
  - Sources:
    - `/home/oussama/bismuth-knechtli-em1/project.py:27-29`: `setup_s = s1["gpu_ctx"][0]["ctx_setup_ms"] / 1e3 + s1["gpu_setup"][0]["op_build_ms"] / 1e3`, `per_config_s = setup_s + SLICES * slice_s`.
    - `/home/oussama/bismuth-knechtli-em1/council/measure/project.out:1`: `A_gpu_per_charm 35.9 min X = 2.2 s setup + 48 x 44.8 s measured warm slice`.
    - Without setup, `48 × 44.7824 s = 2149.56 s = 35.83 min` (and `48 × 44.8 s = 35.84 min`), both rounding to `35.8 min`, not `35.9 min`.
  - Command run: read `project.py:27-29`, `council/measure/project.out:1`, and arithmetic in `python3 -I`.
  - Smallest text fix: Print `X = 2.2 s setup + 48 × 44.8 s` on line 30 (and `X = 2.1 s setup + 48 × 138.8 s` on line 31).

---

## Checked and true

- **Header & opening paragraph (lines 1–17):** 15 claims traced (`4c86b70` library code identical to `e7d156f`, CPU/RAM specs, ~36 min vs ~7.9 h charm solves, CPU solver ratios 1.9× / 1.5× / 2% faster, GPU vs oneMKL 91.7 vs 95.6 ms, Bismuth CPU 46–47× slower, commit `2934ee7`, tables ~1% of fresh run) — all match sources except Finding 4.
- **Section 1 (lines 21–80):** 41 projection values verified against `project.out`/`projection_nev200.json` plus 17 additional claims traced (CPU/openQCD Step A formulas, all 16 combined-share table cells, all three bullets: 7.25 h / 92% / 13× charm, 32 h / 18× light, 1.9× CPU-vs-CPU, 26.5 s vs 28.0 s, 21.7 min, 491.5 MB / 0.13 s write, HANDOFF `91.2 / 98.2 ms` and `251.14 / 337.34 ms` quotes, `meson_sched.h` cost rule & `552.5 vs 552.2 ms`, vendor 2× thread spawn per table) — all match sources except Finding 8.
- **Section 2 (lines 84–119):** 18 claims traced (`4c86b70` export, `sm_90` cubin + PTX via `cuobjdump`, 895-line harness with 4 subcommands, `artifacts.sha256`, loadavg 1.49–22.36 -> 1.5–22.4, quiet/cool/lock/1.0-core retry rules in `run.sh`, Stage 1 end 11:12, contaminated openQCD 1.99 vs 0.74 s = 2.7×, 3 rotated rounds / 5 reps + 1 warm-up, `Em1Per_n1`/`Em1Opn_n1` 382,205,976 B, sha256 `1a0286f2`/`7711efeb`, plaquettes `0.554589`/`0.548816`, `c_sw=1.769`, `tol=1e-10`, MKL/OpenBLAS libraries & inner-thread times `141.9`/`146.8 ms` & thread read-back) — all match sources except Finding 5.
- **Section 3 (lines 123–158):** 32 claims traced (all 6 table rows = 18 measured values, wall-time inclusions in `dirac_gpu.cu:1288-1312,1355-1393`, load 0.6 s / op build 1.9 s / GPU upload 0.24 s / 0.13 s cold-vs-warm charm delta, Stage 2 16-RHS cold 1.33 s vs warm 0.78 s & 0.445 s device, smoke test 3.25 s upload, 27.8 ms solve-only, 5.93 GiB basis > 512 MiB limit, 127 MiB slice, ~318 GB transfer, ~10 TFLOP projection, `dirac_gpu_alloc_pinned`, peak VRAM 12,548 MiB, peak RAM 9,885 MiB, 491.5 MB output) — all match sources.
- **Section 4 (lines 160–202):** 36 claims traced (24-core mask, 24 MPI ranks `6×2×2×1`, AVX/FMA3 flags in `build-ms4.log`/`openQCD/README`, outside load 0.18–0.58 cores, all 4 CPU-vs-CPU rows & ratios & 70 s deflation setup, CPU projection 327–342 ms, GPU solve-only times & Stage 1 ratios 13×/18×, Bismuth plaquette diff 0 & openQCD `archive.c:968-974` bound 4.7e-14 / 1.6e-14 per colour, all 4 GPU-vs-CPU perambulator abs/rel diffs & max entry 0.25–0.27, full-vector count 7,962,624 & rel diffs 1.3e-10 to 4.0e-10, off-diagonal γ₅-Hermiticity 1.0e-8 / 2.3e-9 and 5.5e-13 / 4.5e-12 and ~19,030× decay) — all match sources except Findings 1 and 6.
- **Section 5 (lines 204–237):** 27 claims traced (inputs F/R, 21 operators, 6-table sinks 19–24 with `R = γ₅F†γ₅`, single-table diffs 6.5e-14 / 1.2e-13 / 7.2e-14, 6-entry dense check 4.4e-13, batch6 over-`1e-12` counts 2 / 3 / 3–5 & max 4.1e-12, all 12 VmHWM numbers, `perf_event_paranoid = 4` & missing `gdb`, `verify_cancelled` 1e-11 bound & 640,000 products, 27 s wall vs 38 s CPU = 1.4 cores, random 1,300 order, commits `2934ee7` 13 Dec 20:38 & `dcd4b7e` 13 Dec 16:07 & HANDOFF 62.5 ms) — all match sources except Findings 2 and 4.
- **Section 6 (lines 239–253):** 19 claims traced (Stage 1 RAM 9,885 MiB, Stage 2 RAM 21,065 MiB, VRAM 12,548 / 12,585 MiB, max residuals 2.93e-11 / 2.34e-11, γ₅-Hermiticity ranges, GPU-vs-CPU perambulator bounds, single-table 1.2e-13, GPU temp 70 °C & power 355 W, CPU temp 100 °C, Bismuth CPU throttles 350–923 & openQCD throttles 758–5,138, outside load ≤ 0.58 Stage 2 / ≤ 0.97 Stage 3, `mkl-inner` batch6 0.85–1.53 cores across 11 attempts / 4 runs with 10 over limit) — all match sources except Findings 2, 5, and 7.
- **Section 7 (lines 255–281):** 12 claims traced (all five mandatory `owner_task.txt` items (a)–(e) accurately covered, missing `cmake` confirmed, x86-only CPU kernels, openQCD `ms4.in` example deflation settings verified against `openQCD-2.4.3/main/ms4.in`, `ms4.c` Gaussian random sources on `x0=16`, contaminated 2.7× slowdown) — all match sources.
- **Section 8 (lines 283–301):** 15 glossary entries traced (`24³ = 13,824`, `200 × 4 = 800`, `−Tr(A·F·B·R)`, `‖b − D x‖ / ‖b‖`, `70 s` deflation setup, 24 MPI ranks, etc.) — all match code and logs.
- **Section 9 (lines 303–315):** 8 claims traced (directory path, `./run.sh stage1|stage2|stage3` subcommands, Stage 1 ~11 min [10m 44s], `summarize.py`/`project.py` CLI invocations, raw/contaminated/checksums paths, `data/` 3.4 GiB) — all match sources except Finding 3.

---

## Not checkable locally

- External facts about Professor Knechtli's 2026 Wuppertal study (4,080 saved Em1 configurations, exact operator basis, multi-node cluster workflow), JUPITER Booster hardware (NVIDIA GH200 Arm Grace / Hopper), and NVIDIA QUDA's standing as the standard GPU code.
- Total RTX 5080 VRAM figure `16,303 MiB` (lines 157, 245): not recorded in any saved log file under `results/` or `logs/`, and GPU queries were not run during this review.
- Smoke-test `3.25 s` upload cause (PTX JIT compilation/caching, lines 145–146): explicitly marked unverified in the report.

## Outside this review

- `logs/build-dirac-gpu.log` contains only `rc=0` and `logs/build-meson-gpu.log` is 0 bytes, so the `-O3` flag in line 88 is not preserved in `logs/` (though `cuobjdump` confirms `sm_90` cubin + `sm_90` PTX in both `.so` files and `/home/oussama/bismuth/APEX_VERDICT.md:89` records `-arch=compute_90 -code=sm_90,compute_90`).
- `bismuth-4c86b70/gpu/dirac_gpu.cu:1297` times `out_gpu_ms` around `solve_schur_dev_locked` only (excluding `apply_cl_inv_t_k`, odd-site reconstruction, and the final FP64 residual check inside `solve_full_dev_locked`).
