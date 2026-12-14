# Known limits: knechtli-bench-report

Carried from Step A, round 1 (14 Dec 2026). They hold whatever the round finds, and go to the owner with the ruling.

1. **Outside-world facts are not verified.** The review reads local files only. The Wuppertal papers' counts and
   sizes (for example the 4,080 configurations), JUPITER's hardware, QUDA's standing and how the real study runs are
   listed by the members as "Not checkable locally", not checked.
2. **The review traces the report to the logs and the harness code. It recomputes nothing.** A number the harness
   logged wrongly, in a way its code does not show on reading, would pass. Nothing is re-run and nothing is recomputed
   from `data/`.
3. **The repository gate was not run for the review.** The change is one untracked Markdown file, which the gate's
   checks cannot reach (`gate.sh` lines 58 and 63). The lead reports `GATE PASS loc=0/120` at the end of the benchmark
   run; I did not see that output.

Added at Step B, round 1 (14 Dec 2026), from `council/r1/ruling.md`:

4. **The other tenant's CI campaign** (shards, services, start times) is the lead's live observation; no file records
   it. Stage 1's quiet-host evidence on disk is its load average at start and end (1.35 and 2.49).
5. **How many table entries trigger the safeguard was not measured,** for the real tables or the 1,300 control.
6. **The cause of the slow Bismuth CPU tables stays an inference.** Other commits changed the same code after the
   62.5 ms record, which used a small reconstructed lattice.
7. **The device totals (16,303 MiB, 62 GiB) and the GPU build command are not in the run's logs.**
8. **The first 16-equation batch inside a Stage 1 slice was not timed on its own;** the 1.33 / 0.78 s pair is Stage 2.
9. **The GPU-oneMKL "tie" is a judgement:** the GPU was 4.1% and 5.3% faster in this harness, and the suspected
   vendor overhead was not measured.
10. **The time outside the GPU's inner solver was not split** between reconstruction, residual check, projection and
    transfers.

Round 2, Step B (14 Dec 2026), PASS: the same ten limits, none added; 5 and 10 are reworded in the ruling. Limit 5
is now stated by the report itself (lines 16, 58, 233). Limit 10 now names source building and covers the line-147
heading (an estimate, ruled once). The report is frozen at
sha256 `0e7b50e8...dbd04`; the cheap wording items are follow-ups 1 to 13 in `council/r2/ruling.md`.
