# Trace final-three kernel at the archived n=800 reduction depths

Date: 2026-12-16  
Production candidate: PR #29, `ae836690be2ab4bdee3ec11f2db6b26718e6a99e`  
Comparison base: PR #19, `e416608`  
Archived harness: `a62b6a01031b18a9c609d12f0bdd1cf24fcd830a/src/bin/bench_knechtli_em1.rs`

## Why these K values are the matched control

The archived n=800 table calls `meson_correlators` with 21 sink and 21 source
operators over `n*n = 640000` trace entries. The compact trace path splits that
range into 4096-entry chunks. A full chunk has two 2048-entry parts. Its
balanced real-driver grouping is

```
kg = ceil(2048 / ceil(2048 / 384)) = 342
```

so each part uses five K=342 groups and one K=338 tail. The final 1024-entry
chunk uses K=342, K=342 and K=340. These are the production reduction depths
for this archived synthetic n=800 path. K=240, measured separately below, is a
holdout and is not described as an Em1-shaped depth.

For 21 rows, `sp = ceil(21/8) = 3`; PR #29 therefore replaces the three PR #19
8x6 calls with one 24x6 call. Beta zero is used for the first group in each
2048-entry part and beta one thereafter. The controls exercise both beta cases
and both one-bank and 12-bank working sets (four W panels times three planes).

## Correctness control

`trace_24x6_prefetch_followup.c` contains an exact C translation of the PR #19
three-call 8x6 schedule (`current3`), the PR #29 24x6 schedule (`base`), and the
rejected prefetch-distance variants. A non-vectorized scalar `fma` oracle checked
every K from 1 through 512, beta zero and one, for all five schedules. All
737280 live output values were bitwise identical to the oracle; untouched
sentinel storage was checked as well. Every timed pair below also produced an
identical checksum.

Build:

```
gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror \
  trace_24x6_prefetch_followup.c -lm -o trace_24x6_prefetch_followup
```

Source SHA-256: `f15f2ba60699d88cc7039780e0645daa139e2d2e7f8b8d997976a44ccc09cabd`  
Local binary SHA-256: `dd0d6c18b619f0b2863478f884be9fc083c44cb589fe115a40357debb72242ee`

## Fresh-process results

Host: Intel Xeon Platinum 8573C, AVX-512F/FMA, GCC 14.2.0. Each process was
pinned independently to logical CPU 0, 1 or 2. Pair order alternated; the
second K=342 round reversed the starting order. No system settings were
changed. Physical-core topology and thermal counters were unavailable.

Reduction is `(current3_ns - candidate_ns) / current3_ns`; positive is faster.

### Dominant K=342 depth

Two rounds, six pairs per round, beta zero/one, banks 1/12 and CPUs 0/1/2:

| CPU | beta | banks | candidate wins | median reduction | worst pair |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 12/12 | 61.987% | 57.881% |
| 0 | 0 | 12 | 12/12 | 61.952% | 58.143% |
| 0 | 1 | 1 | 12/12 | 62.671% | 59.723% |
| 0 | 1 | 12 | 12/12 | 60.866% | 30.944% |
| 1 | 0 | 1 | 12/12 | 60.805% | 51.307% |
| 1 | 0 | 12 | 12/12 | 61.925% | 48.217% |
| 1 | 1 | 1 | 12/12 | 62.021% | 41.795% |
| 1 | 1 | 12 | 12/12 | 62.236% | 55.579% |
| 2 | 0 | 1 | 12/12 | 64.231% | 56.791% |
| 2 | 0 | 12 | 12/12 | 62.583% | 53.736% |
| 2 | 1 | 1 | 12/12 | 62.337% | 57.726% |
| 2 | 1 | 12 | 12/12 | 60.431% | 43.681% |

Total: 144/144 candidate wins. Cell medians correspond to 2.53x to 2.80x
throughput over the exact three-call baseline.

### K=338 and K=340 tails

The four-pair tail screen won 48/48 at K=340. K=338 won 46/48; both losses
were on CPU 2 with beta zero and contradicted positive cell medians. A targeted
fresh-process repeat reversed the starting order and won 8/8 at each affected
working set:

| K | CPU | beta | banks | repeat wins | median reduction | worst repeat pair |
|---:|---:|---:|---:|---:|---:|---:|
| 338 | 2 | 0 | 1 | 8/8 | 64.271% | 59.181% |
| 338 | 2 | 0 | 12 | 8/8 | 62.804% | 53.698% |

Across the tail screen and targeted repeat, the candidate won 110/112 pairs.
The two screen losses are retained, not discarded.

### Dense n=1300 K=200 tail

The n=1216 control is exactly divisible into 4096-entry chunks and adds no new
depth. The n=1300 control ends with a 2448-entry chunk: one ordinary
2048-entry part followed by a 400-entry part split into K=200 and K=200.
Two reversed-start six-pair rounds at K=200 won 144/144. Across the 12
CPU/beta/bank cells, median reductions were 60.033% to 65.195%; the slowest
individual paired improvement was 16.687%. Paired checksums were identical.

### Independent K=240 holdout

Two six-pair rounds over the same 12 CPU/beta/bank cells won 144/144. Cell
median reductions were 60.353% to 66.019%. This strengthens the general
short-reduction evidence but is not an n=800 production-depth claim.

## Decision and limits

The exact-depth instruction-level gate supports retaining PR #29: the candidate
is bitwise identical in this control and has a large, repeatable advantage at
all four production K depths used by the current n=800, n=1216 and n=1300
controls. The rejected prefetch and 32x6 projection
experiments remain rejected.

This does **not** establish an end-to-end Em1 speedup. It excludes packing,
operator projection, scheduling, folding, cancellation verification/repair,
allocation and full-table memory traffic. This host has no Rust toolchain, GPU,
native Arm/Hopper or distributed environment, and the original seven Em1
matrix blocks remain absent. The archived harness uses generated profile
controls, so no result here closes the 4525.449 ms versus 95.638 ms oneMKL cell.

The required next gate remains an exact PR #19 versus PR #29 Rust build through
`bench_openblas`, alternating fresh processes on matched physical cores, with
byte-identical n=800, six-table and n=1300 outputs, strict independent errors,
peak memory and thermal evidence. Reject PR #29 if that gate changes any output
byte or regresses any accepted cell.
