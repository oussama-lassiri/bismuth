# Phase-proof experiments rejected on 15 December 2026

## Scope

This is fixed-seed synthetic `n=1216`, `nev=304` evidence from the Xeon
Platinum 8573C VM. It is not the missing seven-block Knechtli Em1 input and
does not establish an Em1 result. Every run used six pinned CPUs, a fresh
`bench_openblas` process, alternating order, one warmup, and three measured
repetitions. The accepted comparison point is draft #18 at
`608d7138129393303432072ed56f1ec24562cd77`.

The control has exact common phase in its propagators (`F: im=re`,
`R: im=-re`) and exactly real dense operator files. All candidate captures
were byte-identical to #18; the `n=1216` output SHA-256 remained
`e93ea2c14ac37657cb15ceaaddcb8b6a8b1c902d8e4c855813975235fc160a6d`.

## Rejected experiments

| Experiment | Candidate median | #18 median | Paired wins | Decision |
|---|---:|---:|---:|---|
| Pre-scan stored banks and derive diagonal/quarter-turn phase | 1142.072 ms | 998.874 ms | 0/4 | reject; extra full-memory pass cost 14.3% |
| Move equality checks into the existing norm pass | 1005.127 ms | 971.679 ms | 0/4 | reject; 3.4% regression |
| Compile separate proof-on/proof-off trace functions | 987.551 ms | 975.576 ms | 1/4 | reject; no repeatable gain |
| Test only the surviving phase after the first value | 1015.524 ms | 1012.009 ms | 2/4 | reject; unresolved and below the 3% gate |
| Accumulate proof during projection writeback | 1012.824 ms | 993.052 ms | 1/4 | reject; writeback dependency cost 2.0% |

Production source was restored byte-for-byte after every experiment. Its
SHA-256 is again
`7cf8abd937b53deb7bd08b210c3bca85af9e7b0414e205eb9f0eeee1fba736c2`.

## Refreshed OpenBLAS comparison

Six additional alternating fresh-process pairs compared #18 with SciPy's
LP64 OpenBLAS 0.3.30, outer 24x1 schedule, six Bismuth workers and one vendor
thread per worker. OpenBLAS won four pairs and Bismuth won two. Median of the
six process medians was 972.871 ms for Bismuth and 946.863 ms for OpenBLAS,
so the remaining rival lead is about 2.7% in this replay. Peak RSS was about
920.6 MiB for Bismuth and 1252.5 MiB for OpenBLAS.

The advantage remains confirmed but noisy; neither the prior 3.7% nor this
2.7% should be generalized to another machine. The original i9 gate, real
seven-block inputs, oneMKL replay and thermal records remain mandatory.

## Reproduction

Representative candidate/base command:

```sh
taskset -c 1-6 bench/BUILD/bench_openblas tables --engine bismuth \
  --kind single --n 1216 --nev 304 --data bench-data/hold1216 \
  --reps 3 --round ROUND --capture OUTPUT.bin
```

OpenBLAS used the same arguments with `bench_scipy --engine ob-outer` and
`KB_OPENBLAS` set to the recorded SciPy OpenBLAS library. Full process medians
are retained in `phase-proof-rejections-20261215.csv`.

## Next useful work

Do not repeat these five phase-proof placements. Profile the remaining trace
and projection costs on a quiet physical host, or rotate to the documented
f32 W=8 Schur/Dirac operator gap. Any future phase optimization should avoid
both a new dense-memory pass and a dependency in projection writeback.
