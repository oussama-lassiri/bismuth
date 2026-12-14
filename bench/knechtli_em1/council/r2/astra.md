Score: 9/10
Round: 2

### 1. The ledger attaches the count to the maximum instead of the threshold

**Grade: P3 · Changed sentence: line 258 · INPUT: real — Contradicted.**

`council/candidate_r2_KNECHTLI_BENCH.md:258` says “4.1e-12 on 2 to 5 entries”. The five-entry run never reached 4.1e-12: `results/s3_batch6_n800_ob-outer_r1.log:1` says “rel_gt_1e-12_no_floor=5 nonfinite=0 max_rel_vs_mkl=3.914e-12”. The GPU log (`results/s3_batch6_n800_gpu_r1.log:1`) says “rel_gt_1e-12_no_floor=2 nonfinite=0 max_rel_vs_mkl=4.136e-12”. As lines 219–220 correctly explain, 2–5 counts entries above 1e-12, not entries at the maximum. Neither the maximum nor the combined pass result changes.

**Evidence:** `grep -nH -o 'entries=2646 .*table_scale=[^ ]*' /home/oussama/bismuth-knechtli-em1/results/s3_batch6_n800_*_r[123].log`. The same counts and maxima recur in all three rounds.

**Smallest fix:** Replace “4.1e-12 on 2 to 5 entries of the 6-table batch” with “4.1e-12 maximum in the 6-table batch; 2–5 entries per non-reference mode exceeded 1e-12”.

### Range checks (round-2 lines)

- 16–17 — Checked and true. No trigger count in the harness or logs; the explanation is explicitly a hypothesis.
- 57–59 — Checked and true. Random inputs (bench_knechtli_em1.rs:591–603), reported medians and HANDOFF.md:60 agree; re-sums are not presented as measured.
- 147–149 — Checked and true on a per-equation basis. The Stage 2 inner sample is 27.84 ms against Stage 1’s 55.978 ms per equation (44.7824 s for 800); the breakdown is an estimate.
- 179–185 — Checked and true. 736/48.56 and 3170/164.24 give 15.2× and 19.3×. Only the inner timer gives 26.4× and 22.1× (dirac_gpu.cu:1129,1272–1277,1296–1307,1322–1325; ms4.c:523–530). Full pipeline: 13.1× and 18.3×.
- 219–223 — Checked and true. The harness adds 3.981e-19 to the relative allowance across all 2,646 entries (bench_knechtli_em1.rs:865–879). All 21 batch logs show zero failures and zero nonfinite outputs.
- 229–237 — Checked and true. Per-entry bounds match src/complex.rs:1035–1047; the symmetry expectation does not assert a measured count. CPU/wall times and the random-input ranking agree with the files.
- 242–244 — Checked and true. Bismuth CPU: single maximum 6.542e-14; batch maximum 3.432e-12 with two strict misses. No component-level measurement is claimed.
- 258 — Finding 1.
