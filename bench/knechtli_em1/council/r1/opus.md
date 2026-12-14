Score: 8/10
Round: 1

Reviewer: Opus 5.5 (high). Candidate `council/candidate_KNECHTLI_BENCH.md`, sha256 `004ebff9…73efdc3` (verified).
Brief `council/r1/brief_opus.md`, sha256 `42dc8945…38bb120e` (verified). Read-only; nothing was re-run. The only
scripts I ran were `python3 -I -c` arithmetic over numbers copied from the logs.

No headline number is wrong. Every Step A, Step B, combined-share and bullet value I recomputed matches the logs.
There are two P2 findings: a speed-up ratio whose scope is misstated, and a measured-sounding cancellation claim with
no source. The rest are P3.

---

## Findings

### F1. P2: "26× and 22× faster than openQCD" uses GPU compute time only, but reads as wall time
- **Main case:** 3 (GPU-against-CPU claims).
- **Input:** `INPUT: real`, Contradicted. The report contradicts its own preceding sentence and the Stage 2 logs.
- **Evidence:**
  - Candidate `council/candidate_KNECHTLI_BENCH.md:178-180`:
    > "the RTX 5080 solved the same 16 sources at 27.8 ms (charm) and 143.6 ms (light, periodic) per equation of GPU
    > time. Counting the host copies of full solution vectors, that is 48.6 ms and 164.2 ms. That is 26× (charm) and 22×
    > (light, against openQCD's deflated solver) faster than openQCD on 24 cores."
  - The ratio sentence comes straight after the wall-time figures, so a reader takes 26× and 22× as wall time. They are
    device-only:
    - 736 / 27.84 = 26.4 and 3170 / 143.59 = 22.1 (device);
    - 736 / 48.56 = **15.2** and 3170 / 164.24 = **19.3** (wall, including the host copies).
  - Sources, the `gpu_solve_only … pass=warm` lines:
    - `results/s2_bismuth_cpu_per_charm_nev200.log:7` (`ms_per_rhs_wall=48.56 ms_per_rhs_device=27.84`);
    - `results/s2_bismuth_cpu_per_light_nev200.log:7` (164.24 / 143.59).
  - openQCD's figure is the wall time of its solve: `results/ms4/per_charm_sap/log/Em1Per_.ms4.log:49` ("Dirac equation
    solved in 7.36e-01 sec per source field"). The 26× therefore sets GPU kernel time against openQCD wall time.
  - This is the scope mixing the owner ruled out. A reader would quote "26× faster" where the wall-to-wall figure is 15×.
- **Command:** `python3 -I -c "print(736/27.84, 3170/143.59, 736/48.56, 3170/164.24)"` gives 26.4, 22.1, 15.2, 19.3.
- **Fix:** "That is 15× (charm) and 19× (light, against openQCD's deflated solver) faster than openQCD on 24 cores in
  wall time, or 26× and 22× counting GPU compute time alone."

### F2. P2: "every one of the 441 entries has such a component" has no source in any file
- **Main case:** 1 (opening paragraph) and 4 (§5, the inferred cause).
- **Input:** `INPUT: real`, Unsupported.
- **Evidence:**
  - The claim appears in three places:
    - `:15-17`: "in these tables every one of the 441 entries has such a component";
    - `:226-227`, fact 1: "one component (real or imaginary) of each of the 441 entries is more than 10⁸ times smaller
      than the largest entry … so all 441 qualify";
    - `:57-58`: "These random inputs have no cancelling components, so Bismuth's safeguard never runs".
  - All three are stated as measured facts, separately from the disclosed "cause inferred, not profiled". No file
    records them:
    `grep -rlE "cancel|imag.*1e-?8|component" results logs summarize.py project.py bismuth-4c86b70/src/bin/bench_knechtli_em1.rs`
    returns exit 1, no match. The harness prints only per-run `max_rel`, `max_abs`, `table_scale` and counts
    (`bench_knechtli_em1.rs:868-879`). Neither a per-component magnitude nor a trigger count is logged.
  - The stated test also differs from the code, so even a measured count would not establish "so all 441 qualify":
    - fact 1 tests against 1e-8 of the table's largest entry;
    - `src/complex.rs:1041` and `:1045` recompute a component only when `|component| <= 1e-11` of that entry's own
      L1 × max product bound (`bre`, `bim`, `b3`; `:1038-1039`).
- **Fix:**
  - Say where the count comes from (file and line), or reword:
    - at `:16`: "in these tables most or all entries probably have such a component (not counted)";
    - fact 1: "These correlators are real up to rounding by symmetry, so their imaginary parts should fall below the
      safeguard's trigger (1e-11 of each entry's own product bound); the number of entries that trigger was not logged."
  - At `:58`: "so the safeguard should rarely trigger".

### F3. P3: the Stage 3 reproduce time "about 40 min" is about 16 min in the run log
- **Main case:** 7.
- **Input:** `INPUT: real`, Contradicted.
- **Evidence:**
  - `:309`: `./run.sh stage3 … (about 40 min)`.
  - `results/runlog.txt:96` gives `12:01:44 idle check`. The last Stage 3 END, `s3_single_n1300_mkl-outer_r3`, is at
    `12:17:33`. That is 15 min 49 s, including the 11 mkl-inner batch attempts (7 of them retries).
  - The prep step did not run in that pass (`data/s3_nev200` already existed, `run.sh:190`), and
    `results/s3_prep_nev200.log` records 18.24 s.
  - The other two durations hold: Stage 1 took 11:01:35 to 11:12:19 (about 11 min), and the kept Stage 2 took 11:48:36
    to 12:01:43 (about 13 min).
- **Fix:** "(about 16 min, plus a short prep step when `data/s3_nev200` is missing)".

### F4. P3: "thermal-throttle events in every CPU leg" is false for the 800-size Bismuth CPU table units
- **Main case:** 5 (ledger).
- **Input:** `INPUT: real`, Contradicted.
- **Evidence:**
  - `:252`: "The package recorded thermal-throttle events in every CPU leg: 350–923 per Bismuth CPU unit and 758–5,138
    per openQCD unit."
  - Those ranges are exact for the kept Stage 2 units, from the `pkg_throttle` START/END deltas in
    `results/runlog.txt:70-95`:
    - Bismuth: 354, 923, 350, 658;
    - openQCD: 758, 4,140, 843, 3,501, 5,138.
  - Every 800-size Stage 3 Bismuth CPU table unit recorded **0**:
    - `runlog.txt:112-113`: `s3_single_n800_bismuth_r1`, 1574736 → 1574736;
    - `:130-131`: `s3_batch6_n800_bismuth_r1`, 1574758 → 1574758;
    - the r2 and r3 units are likewise 0.
  - The 1,300-size Bismuth units recorded 81–96, and vendor table units up to about 170 (for example
    `s3_batch6_n800_mkl-outer_r2`, 1575520 → 1575671).
  - Command: `grep -E "START|END" results/runlog.txt`, then the difference of the `pkg_throttle=` values per pair.
  - The 46× conclusion is unaffected. The 800-size vendor units were the ones throttled.
- **Fix:** "…in every Stage 2 unit: 350–923 per Bismuth CPU unit and 758–5,138 per openQCD unit. In Stage 3, the
  800-size Bismuth CPU table units recorded none, and the other table units up to about 170."

### F5. P3: the opening's light-quark range is scoped to the solver, not the boundary
- **Main case:** 1.
- **Input:** `INPUT: constructed`. The sentence is true as written: open-boundary light is 1.04× slower, which lies
  inside "1.5× slower to 2% faster".
- **Evidence:**
  - `:12`: "between 1.5× slower and 2% faster for light quarks depending on which openQCD solver is used".
  - The "2% faster" end exists only for periodic boundaries, against SAP+GCR (4,689 against 4,770).
  - With open boundaries and the same SAP+GCR solver, Bismuth is 4% slower (`:174`, 4,051 against 3,910).
  - So "depending on which solver" points the reader to the wrong variable.
- **Fix:** "…between 1.5× slower and 2% faster for light quarks, depending on solver and boundary".

### F6. P3: the Step A GPU cell formulas omit the set-up term, so the printed arithmetic gives a different number
- **Main case:** 2.
- **Input:** `INPUT: real`, Contradicted.
- **Evidence:**
  - `:30` prints "**35.9 min** X = 48 × 44.8 s", but 48 × 44.7824 s = 35.83 min, which rounds to **35.8**.
  - `:37` gives open charm as "36.0 min", but 48 × 44.9337 s = 35.95 min, which rounds to **35.9**.
  - The reported values include a 2.1 to 2.2 s set-up term that the cells do not print. It comes from
    `project.py:27-29` (`ctx_setup_ms + op_build_ms`), and `council/measure/project.out:1` prints it as
    "X = 2.2 s setup + 48 x 44.8 s".
- **Fix:** print "X = 2.2 s set-up + 48 × 44.8 s" in each GPU cell (2.1 s for light).

### F7. P3: the GPU build flags are not recorded in the cited build logs
- **Main case:** 7.
- **Input:** `INPUT: real`, Unsupported.
- **Evidence:**
  - `:87-88`: "rebuilt from that export with the recorded flags (`nvcc -O3 -arch=compute_90 -code=sm_90,compute_90`)".
  - `logs/build-dirac-gpu.log` is one line, `rc=0`, and `logs/build-meson-gpu.log` is empty (0 lines).
  - `grep -rlE "compute_90|sm_90"` over the run folder, excluding data, cnfg, target and council, finds only the
    exported docs. The flags appear only in the repository's `APEX_VERDICT.md:89` as the project's usual flags.
  - No file records the command used for this rebuild.
- **Fix:** "rebuilt … with the repository's recorded flags (`APEX_VERDICT.md:89`); the build command itself was not
  logged", or save the command in the build logs.

### F8. P3: blaming commit `2934ee7` alone skips other changes in the same window
- **Main case:** 1 and 4.
- **Input:** `INPUT: constructed`. The dates, the 62.49 ms (`HANDOFF.md:96,102`) and "the safeguard arrived in
  `2934ee7`" are all true. The finding concerns what fact 4 can discriminate.
- **Evidence:**
  - `:15` and `:231-232`: fact 4.
  - `git -C /home/oussama/bismuth log dcd4b7e..4c86b70 -- src/complex.rs` lists other changes to the same table path in
    that window:
    - `9c05412` (D06: generalised `meson_fast` and compact);
    - `b7a8367` (D07a: a structural 4M guard);
    - `023ac50` (D11b: adjusts the `verify_cancelled` trigger and the fold);
    - `8d970d3` and `b7c500b`.
  - Fact 4's timing evidence fits all of them equally. A reader would quote "commit 2934ee7 made the tables 46× slower".
  - HANDOFF's 62.5 ms row is "Reconstructed" data from "a public 8⁴ sample, a simpler Wilson calculation and adjusted
    profile widths" (`HANDOFF.md:102,106`), so "of the same kind" is generous.
- **Fix:** "The safeguard (`verify_cancelled`, added in `2934ee7`/D07b and adjusted in D11b) is the most likely cause.
  D06 and D07a also changed this path after the 62.5 ms measurement, which used a small reconstructed lattice."

### F9. P3: "below 1e-15 of the table's largest entry" is not what was measured
- **Main case:** 4 and 5.
- **Input:** `INPUT: real`, Unsupported.
- **Evidence:**
  - `:216-217`: "These entries are pure cancellation noise, below 1e-15 of the table's largest entry."
  - The magnitudes of the entries above 1e-12 relative are not logged. The harness's pass rule
    (`bench_knechtli_em1.rs:877`) is `d > 1e-12*|ref| + 1e-15*scale`, so `fails=0` shows only that each difference fits
    that combined bound.
  - The largest absolute batch difference is `max_abs_vs_mkl=8.132e-19` against `table_scale=3.981e-4`, which is
    **2.0e-15** of the largest entry (`results/s3_batch6_n800_gpu_r1.log:1`).
  - So "below 1e-15" holds neither for the entries (not logged) nor for every difference.
  - The ledger, `:250` ("cancellation-noise entries"), inherits the same wording.
- **Fix:** "These entries are small, cancellation-dominated values; every difference fits within 1e-12 of the entry plus
  an absolute floor of 1e-15 of the table's largest entry."

### F10. P3: the "roughly 5% margin" behind the "tie" is not a measured margin
- **Main case:** 1 and 2.
- **Input:** `INPUT: real`, Unsupported.
- **Evidence:**
  - `:13-14`: "**tie** (91.7 against 95.6 ms, inside this harness's roughly 5% margin)".
  - No measured margin exists. The run-to-run spread is under 2%, and the GPU is faster in every paired round
    (`council/measure/summarize.out`):
    - single table: GPU 91.27 / 91.83 / 91.70 ms against oneMKL 95.11 / 96.87 / 95.64 ms;
    - batch: GPU 92.03 ms against oneMKL 97.16 ms per table.
  - The "5%" is the gap to HANDOFF's generated-data vendor row (`HANDOFF.md:103`, 91.236 / 98.230), which `:50-52`
    offers as a possible overhead.
  - Against HANDOFF's reconstructed row (`HANDOFF.md:102`, 93.298 / 100.420), the gap is only 2.5% and 4.1%.
- **Fix:** "…the Bismuth GPU was 4–6% faster than Intel oneMKL in every round (91.7 against 95.6 ms). That is about the
  size of a suspected overhead in this harness's vendor runs, so treat it as a tie."

### F11. P3: the ledger's SM clock maximum is too low
- **Main case:** 5.
- **Input:** `INPUT: real`, Contradicted.
- **Evidence:** `:251` gives "SM clock up to 2,865 MHz". The Stage 2 processes recorded up to 2,887 MHz
  (`results/s2_bismuth_cpu_opn_charm_nev200.log:9`, `gpu_sm_clock_mhz=202..2887`).
- **Fix:** "up to 2,887 MHz".

### F12. P3: VmHWM for the dynamic CPU+GPU engine is missing
- **Main case:** 6.
- **Input:** `INPUT: real`, missing element.
- **Evidence:**
  - The owner's Stage 3 race includes "Bismuth Dynamic CPU+GPU" and asks for VmHWM "for every vendor"
    (`owner_task.txt:29,31`).
  - `:220` lists the 6-table VmHWM for four engines only. Dynamic's figure is 1,114 MiB
    (`council/measure/summarize.out`, line `batch6_n800_dynamic … VmHWM=1114 MiB`).
- **Fix:** add "dynamic 1,114 MiB" at `:220`.

### F13. P3: "16,303 MiB" has no file source
- **Main case:** 5.
- **Input:** `INPUT: real`, Unsupported.
- **Evidence:** `:157` and `:245` give the device total as 16,303 MiB. `grep -rhoE "16303|16,303"` over `results/` and
  the harness found nothing. I did not query the device, to keep the GPU untouched.
- **Fix:** cite the source of 16,303 MiB, or write "16 GiB".

---

## Checked and true

Each line gives the claims traced in that section. Values match after rounding, except where a finding says otherwise.
- **Header and opening, 16 claims.**
  - Same library code: `git diff --stat 4c86b70 e7d156f` shows only `.md` files.
  - Host: i9-14900KF and 62.6 GiB (`/proc`).
  - Values: 36 min, 7.9 h, 1.89×, 1.48×, 1.7%, 46.5–47.3×; tables 0.1–2.4% of a fresh run.
- **§1, about 45 claims.**
  - Every Step A, Step B and 1,300-row cell, and every combined-share cell.
  - The bullets: 7.25 h, 92%, 13.0×, 32.0 h, 18.2×, 1.94×, 0.13 s.
  - Dynamic engine: `splits=6g+0c` every call.
  - Vendor runs spawn threads twice per table (`vendor_table`).
  - HANDOFF quotes: `:60` and `:103`.
- **§2, about 25 claims.**
  - Gate rule: `gate.sh:13,58,63`.
  - Export identical to `4c86b70`: 41 of 42 files in `src/`, `gpu/`, `build.rs`, `Cargo.toml` and `.cargo` match. The
    one that differs is the added harness `src/bin/bench_knechtli_em1.rs`.
  - Harness length 895 lines; load average 1.49–22.36.
  - `run.sh`: the quiet, temperature and lock rules, the 1.0-core limit and 3 attempts. Every kept unit started at
    ≤ 50 °C.
  - Contaminated openQCD charm run: 1.99 s, which is 2.70×. Stage 1 ended at 11:12:19.
  - Stage 3 rounds and reps; the files' sizes, sha256 values and plaquettes.
  - Vendor thread read-back is asserted; inner times 141.9 / 146.8 ms.
- **§3, about 20 claims.**
  - Table rows; set-up times; the cold penalty; the first batch; the 3.25 s smoke-test upload.
  - Basis and transfer: 5.93 GiB, 126.6 MiB, 318 GB; the 512 MiB rule (`dirac_gpu.cu:1360`).
  - 10.2 TFLOP; 491.52 MB; peaks 12,548 MiB and 9,885 MiB.
- **§4, about 25 claims.**
  - The ratio table; projection 327–342 ms; outside load 0.18–0.58.
  - Process grid 6×2×2×1; AVX and FMA3 in `build-ms4.log`; deflation set-up 70 s.
  - Plaquette bound 4.73e-14 / 1.58e-14 (`archive.c` import_cnfg lines 49-55).
  - Every GPU-against-CPU figure and every γ₅ figure; 1/5.255e-5 = 19,030 (the "20,000×").
  - 13× and 18×.
- **§5, about 15 claims.**
  - Sink times 19–24 and R = γ₅F†γ₅; single-table maxima; dense check 4.35e-13.
  - Batch counts over 1e-12: 2 / 2 / 3 / 3–5, largest 4.14e-12; the VmHWM figures.
  - CPU use 27 / 38 s and 1.4 cores; `verify_cancelled` is a sequential loop over 640,000 products.
  - Commit dates; `perf_event_paranoid=4` and `gdb` absent (host).
- **§6, about 12 claims.**
  - Peak RAM and VRAM; residuals; GPU at 70 °C and 354.8 W; CPU at 100 °C.
  - Outside load ≤ 0.58 (S2) and ≤ 0.97 (S3).
  - mkl-inner batch: 11 attempts, 10 over the limit, 0.85–1.53 cores, 4 runs.
- **§7, owner items (a) to (e), 6 claims.** All present and matching `owner_task.txt:43`; `cmake` absent; (f) matches
  `project.py`.
- **§8 and §9, 6 claims.** The word list is consistent with the code. The `run.sh` subcommands exist. Stage 1 takes
  about 11 min and Stage 2 about 13–15 min.

## Not checkable locally
- The 4,080 Em1 configurations and the Em1 lattice and table sizes in the Wuppertal papers.
- JUPITER Booster's GH200 hardware.
- QUDA as "the standard GPU code".

## Outside this review
- Harness behaviour that changes no sentence:
  - `results/runlog.txt:56-58` records an attempt with `rc=127` and a wall time of 0 that was classed as
    "contaminated" (foreign 3.23) and retried, rather than "FAILED". The current `run.sh:55` would fail it, so an older
    runner was in use at 11:48.
  - `summarize.out` lists the kept, all-contaminated mkl-inner batch units without their `contaminated=1` mark. The
    report does not quote them.
- The other tenant's CI campaign (`:104-106`) is the lead's unverified claim. Its timing fits the run log: up to 20 CPUs
  were busy with nothing of ours running at `runlog.txt:27-54` (11:36–11:45), and the discarded 11:23 openQCD run was
  slow.
- No tool was missing.

Token count: not visible to me.
