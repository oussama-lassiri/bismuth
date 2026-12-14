Score: 9/10
Round: 2

# Council Review (Round 2) — `candidate_r2_KNECHTLI_BENCH.md`

Candidate reviewed: `/home/oussama/bismuth-knechtli-em1/council/candidate_r2_KNECHTLI_BENCH.md` (sha256 `0e7b50e837f8316eed4339966ed207ecb511ffd9601502a3ea9a5f83239dbd04`, verified identical to `/home/oussama/bismuth/KNECHTLI_BENCH.md`).
Diff verified exact against `/home/oussama/bismuth-knechtli-em1/council/r2/repair.diff` (15 removed lines, 23 added lines, all within the eight round-2 ranges). All nine red-check strings return `0` under `grep -c -F`, and `"15×"` appears once (line 181, section 4).

## Findings (changed text only)

None (0 P1, 0 P2, 0 P3).

All three round-1 blocking classes (B1, B2, B3) are repaired accurately against the cited logs and source files, with no new contradictions introduced elsewhere in the report. None of my open round-1 non-blocking findings (F3, F5, F6, F7, F8; all deferred to follow-up by the round-1 ruling) were worsened by the repair.

## Changed ranges (round-1 -> round-2 line map)

- **16–17 -> 16–17 (B3):** Checked and true — `src/complex.rs:1035-1049` confirms single-threaded per-component `verify_cancelled`, `bismuth-4c86b70/src/bin/bench_knechtli_em1.rs:865-883` and `results/s3_*.log` confirm trigger counts were not logged, and lines 57–58, 232–234, and 244 agree.
- **57–59 -> 57–59 (B3):** Checked and true — `results/s3_single_n1300_*.log` confirms the 1,300 timings (`251.1 / 271.7 / 338.4 / 363.8 ms`), `bench_knechtli_em1.rs:591-603` confirms random generated inputs, `/home/oussama/bismuth/HANDOFF.md:60` confirms `251.14` vs `337.34 ms`, and the unmeasured expectation (`We do not expect`, `not counted`) matches lines 237 and 281.
- **147–148 -> 147–149 (B1):** Checked and true — `results/s2_bismuth_cpu_per_charm_nev200.log:7` (`ms_per_rhs_device=27.84`), `results/s1_gpu_per_charm_nev200.log:6` (`ms_per_rhs=55.978`), and `bismuth-4c86b70/gpu/dirac_gpu.cu:1129-1312,1355-1393` confirm `27.8 ms` is the inner Schur solver alone and the remaining half of the `56 ms` slice covers source building, odd-site reconstruction, the FP64 residual check, projection, and data movement; consistent with lines 126–128 and 179–185.
- **178–181 -> 179–185 (B1):** Checked and true — `results/s2_bismuth_cpu_per_charm_nev200.log:7` (`48.56` / `27.84 ms`), `results/s2_bismuth_cpu_per_light_nev200.log:7` (`164.24` / `143.59 ms`), `results/ms4/per_charm_sap/log/Em1Per_.ms4.log:49` (`0.736 s`), and `results/ms4/per_light_dfl/log/Em1Per_.ms4.log:69` (`3.17 s`) give `15.16×` (`15×`) and `19.30×` (`19×`) for the full GPU call vs `26.44×` (`26×`) and `22.08×` (`22×`) for the inner solver alone; `dirac_gpu.cu:1129-1277,1295-1307,1322-1324` and `openqcd/openQCD-2.4.3/main/ms4.c:523-530` confirm the exact timer scopes; consistent with lines 70–73 and 147–149.
- **215–217 -> 219–223 (B2):** Checked and true — `bench_knechtli_em1.rs:868-880` confirms entry magnitudes are not logged and the pass test is `d <= 1e-12 * m + 1e-15 * scale` where `scale` is the 6-table batch max; all `results/s3_batch6_n800_*.log` files confirm `table_scale=3.981e-4` (`3.98e-4`, `1e-15 * scale = 3.981e-19 ≈ 4e-19`) and `fails_vs_mkl=0` for every engine; consistent with lines 242–244 and 258.
- **223–230 -> 229–237 (B3):** Checked and true — `src/complex.rs:1035-1049` confirms `verify_cancelled` triggers at `<= 1e-11` of each entry's own product bound (`bre`, `bim`, `b3`), `bench_knechtli_em1.rs:865-883` and `results/s3_*.log` confirm neither components nor trigger counts were logged, `results/s3_single_n1300_*.log` confirms Bismuth CPU is fastest on the random 1,300 inputs, and the lead-in `Three facts and one untested expectation` matches items 1–4 and lines 16–17 and 57–59.
- **235–236 -> 242–244 (B2):** Checked and true — `results/s3_single_n800_bismuth_r{1,2,3}.log:1` confirms `rel_gt_1e-12_no_floor=0` and `max_rel_vs_mkl=6.542e-14` (`6.5e-14`), `results/s3_batch6_n800_bismuth_r{1,2,3}.log:1` confirms `2` of `2,646` entries above `1e-12` up to `3.432e-12` (`3.4e-12`), and cancelled components are unlogged; consistent with lines 216, 219, 233, and 258.
- **250 -> 258 (B2):** Checked and true — `results/s3_single_n800_gpu_r{1,2,3}.log:1` confirms `1.229e-13` (`1.2e-13`) max on the single real table, and all `results/s3_batch6_n800_*.log` files confirm `2` to `5` entries above `1e-12` across engines (`bismuth`/`gpu`/`dynamic`: 2, `mkl-outer`/`ob-inner`: 3, `ob-outer`: 5), overall max `4.136e-12` (`4.1e-12`), and `fails_vs_mkl=0` under the combined test; consistent with lines 216–223.
