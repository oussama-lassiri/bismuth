# Rejected 24x6 ABI and K-unroll experiments — 2026-12-16

## Scope

This is an instruction-level control for the retained final-three-panel route in draft PR #29, exact production head `ae836690be2ab4bdee3ec11f2db6b26718e6a99e`. It is not a Rust build, a `bench_openblas` table run, a oneMKL comparison or an Em1 result.

The production layout was checked before the experiment. `trace_with` splits one contiguous `S64` allocation into `[[f64; 240]]` tiles. Three adjacent output tiles are therefore exactly 240 doubles apart, while each 8x6 plane uses column stride eight.

Host: Intel Xeon Platinum 8573C, AVX-512F/FMA exposed. Compiler: GCC 14.2.0. Processes were pinned with `taskset`; no system settings changed. The host exposes neither trustworthy physical-core topology nor thermal/throttle counters.

## Correctness

The separate-pointer baseline, a one-base-pointer ABI, and a two-step K-loop unroll use the same increasing-K sequence and the same 18 FMA accumulators. For every K from 1 through 512 and beta in {0,1}, the controls compared the complete three-tile scratch region bit for bit.

- live values checked per alternative: 512 × 2 × 144 = **147,456**
- complete scratch comparisons per alternative, including untouched gaps: 512 × 2 × 720 = **737,280**
- result: no bit mismatch

This supports arithmetic equivalence of the controls only. It does not replace the integrated Rust and exact table-output gates.

## Experiment A: derive output pointers inside the kernel

The alternative accepted only `c0` and derived `c1 = c0 + 240`, `c2 = c0 + 480`, with fixed `ldc = 8`. This removed three integer ABI arguments. Source SHA-256 at the timed revision: `f901487d279e7f19ea782228c438e9e73744b6392c518f7ffbd6a7e9bf3094bb`.

Ten alternating fresh-process pairs, 100,000 K=384 calls per process on logical CPU 0. Rows are baseline/derived nanoseconds per call:

```text
3605.974/3330.612
3991.063/3614.337
3872.844/3587.307
3850.877/4099.573
3987.075/4149.832
3717.182/5991.124
4022.013/4230.540
4416.460/3935.563
5040.770/5189.745
4274.137/5568.247
```

Baseline median: 3989.069 ns. Derived median: 4124.703 ns, **3.400% slower**. Derived won only 4/10 pairs. Reject. The reduced call signature does not overcome the changed epilogue schedule reliably on this host.

## Experiment B: unroll the K loop by two

The alternative executes step p and then p+1, so each accumulator keeps exactly the original FMA order. It retains the production-style separate output pointers.

Eight alternating fresh-process pairs per logical CPU, 100,000 K=384 calls per process. Rows are baseline/unrolled nanoseconds per call.

```text
CPU 0
5100.681/3954.587
5154.718/4188.301
5678.241/5956.141
3643.489/4090.778
4314.117/3940.157
4182.924/3839.760
3788.001/4392.283
4598.660/5483.273

CPU 1
2666.710/2609.593
2659.688/3405.215
3100.485/3153.224
2476.205/3818.351
2505.106/2821.191
2434.778/2498.861
2887.113/2442.149
2416.186/2523.509

CPU 2
2889.200/2512.520
2738.549/2758.780
2569.654/2427.353
2696.583/2677.549
2740.833/2543.101
2596.958/2529.697
2378.999/2675.459
3294.554/2944.716
```

| CPU | baseline median ns | unrolled median ns | unrolled delta | paired wins |
|---:|---:|---:|---:|---:|
| 0 | 4456.389 | 4139.539 | -7.110% | 4/8 |
| 1 | 2582.397 | 2715.392 | **+5.150%** | 2/8 |
| 2 | 2717.566 | 2609.280 | -3.985% | 6/8 |

Reject. One CPU median regressed and no CPU produced two clean all-pair wins. The large absolute differences between logical CPUs also reinforce the existing requirement for physical-topology and thermal evidence.

Final diagnostic source SHA-256: `baae329155ad1b9268cf9ebede82e0b09541df49283fddca4bab27d2d7393370`.
Diagnostic binary SHA-256: `c4aa2b9845ba80ff0533d731b75ea716180e07f4220cc6af8afafe5325a69e96`.
Objdump SHA-256: `81b9b0719333f4b6ea1cbf3794bacd518917fb9b0df7752b37cd56c53766df5f`.

## Decision and resume point

Production PR #29 remains unchanged at `ae836690...`. Keep its final-three-only 24x6 route and do not revive either experiment without a materially different code-generation result.

Resume with an exact Rust 1.100.1 build of PR #29, all #19 tests, byte-identical n=800/batch6/n=1216/n=1300 captures and strict reference replay, followed by alternating fresh-process `bench_openblas` runs against a source-attested #19 binary. The original seven scientific blocks, 4525.449 vs 95.638 ms oneMKL cell, physical thermal gate, genuine ensemble, openQCD deflation, matched QUDA, GPU traffic/projection, native Arm/Hopper, distributed and full-configuration gaps remain open.


## Independent scalar-FMA oracle extension

The comparison was then strengthened so the SIMD baseline was no longer its
own oracle. A non-vectorized scalar routine uses `fma(a, b, accumulator)` for
each lane in the same increasing-K order and reproduces the beta epilogue.

It matched every live SIMD result bit for bit for K=1…512 and beta zero/one:
**147,456 independent live-output comparisons**. Three additional adversarial
families covered signed zero, positive and negative minimum subnormals,
alternating exact powers of two, cancellation, values at the production
`1e145` operand bound and `DBL_TRUE_MIN`. At
K={1,2,3,383,384,385,511,512} and both beta values, all **6,912** additional
live results matched bit for bit. Untouched tile gaps were checked too.

This raises the independent-oracle total to **154,368 live outputs** without
changing the rejection decisions or production. Final verifier source
SHA-256: `64bc1d68b3c222049813e64d26229c8fa45744f90d50b94039e6a4adc99294a8`.
Verifier binary SHA-256:
`795dde71fe7662dc7506ad8556506b3714763a3a41f24fcbfc039390924e7ad7`.
Final objdump SHA-256:
`00ac071b2c92987c628f5d4e1626aba3f3fc69d5dda41f9bc62d97f132baf1d5f`.


Reproduction source: [`micro/trace_24x6_followups.c`](micro/trace_24x6_followups.c),
blob `3746ee3c821f39aa249094b58088d49db5b9bcd7`. Compile with:

```sh
gcc -O3 -march=native -Wall -Wextra -Werror \
  comparisons/em1/micro/trace_24x6_followups.c -lm -o trace_24x6_followups
taskset -c 0 ./trace_24x6_followups separate 100000
taskset -c 0 ./trace_24x6_followups derived 100000
taskset -c 0 ./trace_24x6_followups unrolled2 100000
```
