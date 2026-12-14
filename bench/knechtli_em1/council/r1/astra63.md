Score: 7/10
Round: 1

The 36-minute projection and the large CPU slowdown survive the trace. Three conclusions need narrower scopes: the GPU solve speedups, the claimed measurement margin, and the criterion under which the six-table batch passed.

Paths below are relative to `/home/oussama/bismuth-knechtli-em1` (R), except B = `/home/oussama/bismuth`. C = `council/candidate_KNECHTLI_BENCH.md`, H = `bismuth-4c86b70/src/bin/bench_knechtli_em1.rs`, G = `bismuth-4c86b70/gpu/dirac_gpu.cu`. Both supplied SHA-256s matched. I read C with `nl -ba "$R/council/candidate_KNECHTLI_BENCH.md"`. Commands below use these absolute-path abbreviations. Search S at the end gives the empty searches for unsupported claims.

## Findings

### 1. The 26× and 22× ratios use only the inner GPU solver
**Grade: P1 · Main cases 3, 6 · INPUT: real — Contradicted.**

C:178–181 says “Counting the host copies ... 48.6 ms and 164.2 ms. That is 26× ... and 22× ... faster”. C:143,147–149 also treats the 0.445 s / 27.8 ms timer as the solve without projection. G:1129,1272–1277 records the events in `solve_schur_dev_locked`; G:1296–1302 passes `out_gpu_ms` only to that routine, **after** preparing the reduced right-hand side and **before** odd-site reconstruction and the full residual. H:406–412 separately measures the whole call. The openQCD clock surrounds `solve_dirac` (openqcd/openQCD-2.4.3/main/ms4.c:523–530).

`nl -ba "$G" | sed -n '1126,1136p;1270,1278p;1296,1302p'`; `nl -ba "$R/results/projection_nev200.json" | head -135`. JSON:16–18,34–36,84–92: 736/27.84 = 26.4 and 3170/143.59 = 22.1, but 736/48.56 = **15.2** and 3170/164.24 = **19.3**.

**Fix:** “The inner GPU solver took 27.8/143.6 ms. The full warm call including transfers took 48.6/164.2 ms, 15.2×/19.3× faster than openQCD.” Label the inner timer in §3 too; the remainder of 56 ms includes work outside that timer, not just projection and movement. Keep the 13×/18× full-pipeline estimates.

### 2. A difference between workloads is not a measured 5% harness margin
**Grade: P1 · Main cases 1, 2, 6 · INPUT: real — Unsupported.**

C:13–14,50–52,77–78 claims a “roughly 5% margin”, a tie and “nothing measurable”. The 91.2/98.2 ms baseline is explicitly **“Generated 800 × 800”** (B/HANDOFF.md:102–106); the reconstructed row is 93.298/100.420. Neither is this input with just thread startup removed. H:677,694,777–780 includes thread creation but does not time its cost. Search S found no margin measurement. `nl -ba "$R/results/summary_nev200.json" | sed -n '1142,1159p;1216,1235p;1458,1476p;1534,1551p'`: GPU round medians 91.271–91.827 vs oneMKL 95.107–96.866 ms, and 550.170–552.762 vs 582.161–583.147 ms. No overlap in either set of three. This does not establish a general advantage either.

**Fix:** “The GPU took 4.1% less time for one table and 5.3% less for six in this harness (~1.5 s projected saving over 288). We regard this as a small practical difference; the vendor timings include thread starts whose cost we did not isolate.” Remove the measured-margin and no-measurable-gain claims.

### 3. The zero-failure criterion is batch-wide and additive; the outlying entries' values aren't logged
**Grade: P1 · Main cases 4, 5, 6 · INPUT: real — Contradicted (test), Unsupported (entry magnitudes).**

C:215–217,250 says “These entries are pure cancellation noise, below 1e-15 of the table's largest entry. With that stated absolute floor, 0 failures”. H:865–879 takes `scale` over **all** `nj * M * M` reference entries and counts `d > 1e-12 * m + 1e-15 * scale`. That tests the **difference**, not whether the reference entry itself is below the additive term. `nl -ba "$H" | sed -n '865,879p'`; `nl -ba "$R/results/s3_batch6_n800_gpu_r2.log"` line 1: “entries=2646 fails_vs_mkl=0 rel_gt_1e-12_no_floor=2 ... max_rel_vs_mkl=4.136e-12 ... table_scale=3.981e-4”. Neither this aggregate nor search S gives the flagged reference magnitudes. No conclusion about a stricter per-table test is possible from these logs. C:235–236's “both answers agree to 1e-12 of each entry's size” holds for the single table, not the batch (results/s3_batch6_n800_bismuth_r2.log:1: 2 above, maximum 3.432e-12).

**Fix:** Retain the strict counts. “All passed when the allowed absolute difference was 1e-12 × the reference entry's magnitude **plus approximately 3.981e-19** (1e-15 × the largest reference magnitude across all six tables).” Delete the noise diagnosis in both sections and restrict the closing relative-agreement sentence to the single table.

### 4. The safeguard's trigger counts aren't established by the table maxima
**Grade: P2 · Main cases 1, 2, 4 · INPUT: real — Unsupported.**

C:15–17,57–58,226–230 says “every one ...”, “more than 10⁸ times smaller”, “all 441 qualify” and “never runs” at 1,300. Search S and H:868–882 show no component counts or replay counters. `nl -ba "$B/src/complex.rs" | sed -n '1018,1053p'`: lines 1035–1047 use `1e-11 * bre`, `bim` or `b3` from **each pair's operand norms**, not 1e-8 of a table maximum. Even a small final component is not a logged pre-recovery trigger. The verifier itself is called at lines 1018/1098. The 1.4-core observation supports serial work, not an exact replay count.

**Fix:** Keep the inference, dates and timings. “The structure may cause frequent exact re-sums. The generated case was fast. We did not record how many components triggered recovery in either case.” Remove the absolute counts and 10⁸ statistic unless sourced.

### 5. The operator symmetry does not make every entry real
**Grade: P2 · Main case 4 · INPUT: real — Contradicted.**

C:227: “These correlators are real up to rounding by symmetry”. `nl -ba "$H" | sed -n '440,446p;465,466p;478,496p;502,516p;522,535p;567,579p'`. H:465–466,487–495,510–513 constructs the projected central difference D (anti-Hermitian) and Paired blocks σᵢDᵢ **without** the Cross factor −i. For the actual Diagonal/Paired combinations, with R = γ₅F†γ₅, the trace is −Tr[(γ₅A) F (Bγ₅) F†]. The diagonal factor γ₅A is Hermitian and the paired factor Bγ₅ is anti-Hermitian, so this trace is **purely imaginary** in exact arithmetic, not constrained to be real. And results/s3_prep_nev200.log:2–3 distinguishes the independently solved single reverse (relative discrepancy 1.045e-8) from the imposed batch symmetry.

**Fix:** “Depending on the operator pair, symmetry can suppress the real or imaginary component; the independently solved reverse obeys the relation only approximately.”

### 6. The requested Stage 1 first-batch timing was not isolated
**Grade: P2 · Main case 6 · INPUT: real — Contradicted (required element missing).**

council/owner_task.txt:15–17 requests “Time cold first-batch setup AND warm streaming time separately” in the full Stage 1 pipeline. C:139–143 substitutes “First batch on its own ... in Stage 2”. H:287–298 times one whole `gpu.distill` call; G:1365–1377,1392 includes workspace, cuBLAS and projection allocations and all 50 batches in one timer. H:404–412's `gpu.solve_full` is a different call. `grep -nE 'what=(gpu_slice|gpu_ctx|gpu_setup|gpu_solve_only)' "$R"/results/{s1_gpu,s2_bismuth_cpu}_per_charm_nev200.log`: Stage 1 lines 4,6 say “rhs=800”; Stage 2 lines 6–7 say “gpu_solve_only ... nrhs=16”.

**Fix:** “We measured cold and warm whole slices, not the first 16-equation batch separately inside Stage 1. The 1.33/0.78 s timings are a separate solve-only test.” Do not assign the whole gap to particular operations. No new timing inferred.

### 7. The ledger's clock maximum misses Stage 2
**Grade: P2 · Main case 5 · INPUT: real — Contradicted.**

C:251: “SM clock up to 2,865 MHz”. `grep -n 'gpu_sm_clock_mhz' "$R/results/summary_nev200.json"`: lines 93,189,330,471 show 2865 for Stage 1; lines 602,742,882,1022 show 2887, 2887, 2880, 2887. results/s2_bismuth_cpu_per_light_nev200.log:9: “gpu_sm_clock_mhz=202..2887”.

**Fix:** “Peak sampled SM clock: 2,887 MHz (2,865 in Stage 1).”

### 8. Stage 3 did not use both boundary conditions
**Grade: P2 · Main cases 4, 6, 7 · INPUT: real — Contradicted.**

C:111–112: “Every stage, and openQCD, read these same two files”. `nl -ba "$R/results/s3_prep_nev200.log"` lines 1–3 name only “Em1Per_n1”; H:195–199,554,567–569 explicitly use `load_field(a, false)` and `"per", "charm"` for both directions. H:729–739 loads prepared jobs, not two fields.

**Fix:** “Stages 1 and 2, including openQCD, used both files. Stage 3's 800 tables used periodic charm only.”

### 9. The Stage 3 duration is overstated by more than a factor of two
**Grade: P2 · Main cases 6, 7 · INPUT: real — Contradicted.**

C:309: “about 40 min”. `nl -ba "$R/results/runlog.txt" | sed -n '96,100p;309,311p'`: “12:01:44 ... idle check” to “12:17:33 ... END ... mkl-outer_r3” = 15 min 49 s including retries. results/stage3_console.txt:1–2,280–283 confirms exit 0. run.sh:188–191 skips prep if F_single.bin exists; results/s3_prep_nev200.log:6 separately reports 18.24 s. The printed commands reuse saved inputs when present.

**Fix:** “about 16 min here with prepared inputs; prep took another 18 s separately.”

### 10. Exact host capacities have no retained measurement
**Grade: P2 · Main cases 1, 5 · INPUT: real — Unsupported.**

C:4,157,245: “62 GiB RAM” and “of 16,303 MiB”. Search S found neither. H:110–126 queries “used_memory” and “memory.used”, not total memory; results/s1_gpu_per_light_nev200.log:11 logs “peak_vram_proc_mib=12548 peak_vram_dev_mib=12585”. The nominal RTX 5080 16 GiB spec is consistent with bismuth-4c86b70/DIRAC_VERDICT.md:4.

**Fix:** Cite a retained inventory for the exact capacities or omit 62 and 16,303; keep the observed peaks and nominal card size.

### 11. The cited GPU build flags are not in the build logs
**Grade: P2 · Main cases 5, 6, 7 · INPUT: real — Unsupported.**

C:87–88,265–266: “recorded flags (nvcc -O3 -arch=compute_90 -code=sm_90,compute_90)” and “compiled for Hopper”. `ls -l "$R"/logs/build-*gpu.log`; `nl -ba "$R"/logs/build-{dirac,meson}-gpu.log`: logs/build-dirac-gpu.log:1 says only “rc=0”; logs/build-meson-gpu.log is empty. Search S found no compute_90 command. results/artifacts.sha256:6–7 identifies the two libraries, not how these particular builds were compiled. B/HANDOFF.md:10 reports an earlier sm_90 scan.

**Fix:** Supply the retained build command or attribute the flags to the operator's recollection, not a verified build record. Keep “not run on Hopper”.

### 12. The printed GPU formulas omit the setup term
**Grade: P3 · Main case 2 · INPUT: real — Contradicted.**

C:23,30–31 says “formula in the cell” and “X = 48 × 44.8 s” / “48 × 138.8 s”. `nl -ba "$R/project.py"` lines 26–29 use “setup_s + SLICES * slice_s”; council/measure/project.out:1,4,7,10 confirms ~2.2/2.1 s for operator build + context. The rounded totals stand.

**Fix:** Add “+ one operator/context setup (~2 s)” to the GPU formulas, also applicable to the open estimates.

### 13. “Largest” OpenBLAS error is for the faster mode only
**Grade: P3 · Main case 4 · INPUT: real — Contradicted.**

C:212–213 says “for every engine. Largest differences ... OpenBLAS 7.2e-14”. `grep -nH 'max_rel_vs_mkl=' "$R"/results/s3_single_n800_{ob-inner,ob-outer}_r1.log`: results/s3_single_n800_ob-inner_r1.log:1 says “8.952e-14” vs results/s3_single_n800_ob-outer_r1.log:1 “7.242e-14”. C:117's faster mode accounts for 7.2; both pass.

**Fix:** “OpenBLAS 7.2e-14 (reported outer mode), 9.0e-14 (inner).”

### 14. The example deflation settings were adapted
**Grade: P3 · Main case 5 · INPUT: real — Contradicted.**

C:276–277: “the example deflation settings from its own input file”. `nl -ba "$R/openqcd/openQCD-2.4.3/main/ms4.in" | tail -50` lines 74–76: “kappa 0.13635”; `nl -ba "$R/results/ms4/per_light_dfl/ms4.in"` lines 69–71: “kappa 0.13623978201634878”. The other deflation settings match. The SAP block is also 4⁴ rather than 8×4³ (lines 61 vs 56).

**Fix:** “Based on the example, with the generation mass matched to the light solve and 4⁴ SAP blocks.”

### 15. Two extra environment claims lack a local source
**Grade: P3 · Main cases 4, 5 · INPUT: real — Unsupported.**

C:222–223,260: “gdb is not installed”, “installing software here is not allowed”. Search S found neither. B/HANDOFF.md:688–689 supports the perf restriction, not a blanket installation ban; council/owner_task.txt:43 supplies “missing cmake”, not the ban.

**Fix:** “We did not profile; unprivileged perf is blocked.” In (a) keep “missing cmake” and omit the extra policy claim.

### 16. The data folder size mixes decimal and binary units
**Grade: P3 · Main case 7 · INPUT: real — Contradicted.**

C:315: “3.4 GB”. `ls -l "$R"/data/ "$R"/data/s3_nev{16,200}/ | awk '$1~/^-/ {n+=$5} END {print n,n/1e9,n/2^30}'` gives 3,596,124,912 file bytes, or 3.596 GB (3.349 GiB), from the listed files alone. C:158 correctly uses decimal MB for the six 491,520,000-byte slices (e.g. results/s1_gpu_per_charm_nev200.log:5,7).

**Fix:** “about 3.6 GB”.

## Search S (no matches)

```bash
P='(^|[^.0-9])62([ .]?[0-9]+)? *GiB|16,?303|\bgdb\b|compute_90|install(ing|ation)? (software|packages)|software install|harness (margin|overhead)|startup_ms|spawn_ms|thread_overhead|entry_magnitude|offending|reference_abs|cancel_count|tiny_count|qualif(ying|ied)_entries'
grep -rnIiE --exclude-dir=data --exclude-dir=cnfg --exclude-dir=target --exclude-dir=.git "$P" \
  /home/oussama/bismuth-knechtli-em1/results \
  /home/oussama/bismuth-knechtli-em1/logs \
  /home/oussama/bismuth-knechtli-em1/council/measure/{summarize,project}.out \
  /home/oussama/bismuth-knechtli-em1/{run.sh,summarize.py,project.py} \
  /home/oussama/bismuth-knechtli-em1/bismuth-4c86b70/src/bin/bench_knechtli_em1.rs \
  /home/oussama/bismuth-knechtli-em1/bismuth-4c86b70/gpu/meson_sched.h \
  /home/oussama/bismuth-knechtli-em1/openqcd/openQCD-2.4.3/modules/archive/archive.c \
  /home/oussama/bismuth/{HANDOFF.md,BENCHLOG.md,DECISIONS.md,src/complex.rs} \
  /home/oussama/bismuth-knechtli-em1/council/owner_task.txt
git -C /home/oussama/bismuth log --oneline -i --extended-regexp --grep="$P"
```

Also searched the measured and derived text (`results/` including retries and smoke, `logs/`, both `council/measure/*.out` named above, runner and two Python scripts) with the same grep flags for `cancel|qualif|component|tiny|verify_cancelled|inverse_dot|1[eE]-0?8\b|margin|thread.*(start|overhead)|overhead.*thread|startup|noise.*5%|entry_magnitude|outlier|offending|reference_abs`: no matches. Inspected the actual recorded RESULT fields and reporting code; did not recompute entries from binary inputs.

## Checked and true

- Opening — 6 checks: commit library equivalence (git diff 4c86b70 e7d156f: docs only), grid, 800 RHS, periodic charm estimates, CPU ranking, 47.32× single / 46.46× batch CPU table ratios.
- §1 — 4 combined rows and 3 comparisons traced to results/projection_nev200.json:2–135: Step A shares 99.901%, 97.625%, 98.085%, 98.783%; savings 7.253 h (92.30%, 12.99×), light ~31.96 h, CPU 1.94× including tables without projection. The 288-table time difference is 1.478 s. All 15 timed dynamic splits were 6g+0c; the 1,300 timings and B/HANDOFF.md:60 quote check out.
- §2 — 7 checks: harness subcommands, process rotation, warm-up/repetitions, vendor choices, field sizes and checksum prefixes, retained START load range 1.49–22.36, discarded/kept openQCD charm ratio 1.99/0.736 = 2.70. results/runlog.txt:10,21–25,70–99,301 and results/stage2_contaminated/s2_openqcd_per_charm_sap.log:1224.
- §3 — 6 slice rows plus 4 pipeline steps checked against results/s1_gpu_*nev200.log, H:264–301 and G:1296–1311,1371–1387: 800 RHS each, reconstruction, full residual, 48 projections, compact transfer. The 5.93 GiB basis and 491.52 MB output follow from the dimensions.
- §4 — 4 CPU cases, 4 perambulator comparisons and 2 independent γ₅ pairs checked. Five imports succeeded; archive.c:968–974 gives ~4.73e-14 worst average tolerance. The vector figures are ratios of maxima, not worst vector norms (H:414–426). 1.3e-10–4.0e-10 matches that metric.
- §5 — 4 input checks (pair, operator families/widths, source adjoint, batch construction), 6 accuracy groups (441 strict pass, dense six at 4.350e-13, CPU/GPU/oneMKL/OpenBLAS batch counts), 12/12 reported VmHWM figures, 3 process CPU/wall pairs and 2 commit dates. results/s3_single_n800_bismuth_r{1,2,3}.rusage:1 gives 39.03/27.38, 38.18/27.72, 37.30/26.92 CPU s/wall s. git log --no-walk shows dcd4b7e 16:07 then 2934ee7 20:38 on Dec 13; B/HANDOFF.md:102,106 confirms 62.492 ms on reconstructed 8⁴ data. All 57 timed processes plus 3 reference logs checked against council/measure/summarize.out:55–73, accounting for summed vs per-round counts. The 1,300 control also passed strictly (maximum 1.567e-13 across modes). Dynamic peak was recorded, 1,114.1 MiB (results/s3_batch6_n800_dynamic_r2.log:1).
- §6 — 11 ledger rows traced. Stage 1/2 peaks 9,885/21,065 MiB; sampled VRAM 12,548 process / 12,585 device used; 70 °C, 354.8 W, 100 °C; residuals 2.928e-11 / 2.336e-11. γ₅ pair errors 1.045e-8 / 2.335e-9 and 5.494e-13 / 4.549e-12; absolute perambulator maximum 5.373e-13. results/runlog.txt:70–95 gives package deltas 354,923,350,658 and 758,4140,843,3501,5138. Last attempts of 9 Stage 2 and 60 Stage 3 benchmark units: ≤0.58 / ≤0.97 except the specified mode. Lines 103–107,137–147,201–211,265–275 confirm 10/11 over 1.0, range 0.85–1.53; attribution remains unresolved. Stage 1 ended at 11:12:19.
- §7 — 5/5 mandatory items in council/owner_task.txt:43 covered at C:259–273, including random orthonormal rather than Laplacian vectors (H:210–230); 3 extra disclosures checked: extrapolation, unmatched Gaussian vs distillation sources, shared host. openqcd/openQCD-2.4.3/main/README.ms4:12,98 and results/ms4/*/ms4.in confirm the source type and sample settings.
- §8 — 6 core definitions checked: equation, lattice slice, mode count, perambulator, negative trace and residual (H:258–259,343–368,527–545; G:1299–1311).
- §9 — 4 command lines checked by reading only. Stage 1 10m44s and final Stage 2 invocation 12m49s including retry (results/runlog.txt:1–10,63–95); Stage 3 correction above.
- Owner alignment — all 4 stages and 5 mandatory exclusions mapped. The separate first-batch gap is finding 6. The disclosed proxy inputs, reference scope and missed relative targets were not scored as new omissions.

## Not checkable locally

- Wuppertal paper sizes, count of 4,080 configurations, exact operator basis and production workflow.
- JUPITER hardware, QUDA's standing and likely performance after expert tuning.
- The other tenant's campaign identity, process details and start times: treated as unverified eyewitness detail per brief, not corroborated by the slowdown alone.

## Outside this review

- No reruns, gate replay, profiling, binary table analysis, or checks of other tenants. Gate result and printing the owner's final table are lead-side actions, not content requirements.
