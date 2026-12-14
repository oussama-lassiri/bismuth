# Single-row products on one Xeon logical CPU

14 December 2026. Production change [d945221](../../src/blis.rs) on the unmerged review branch.
The control is `5c2705daae59691a59a98c329c975e3dde72b26c`. The older source is
`astra-interim` at `0267ec7253af29c5de9ad895e48594595a38cc8a`.
Both controls were rebuilt. An accepted i9 binary was unavailable. The production tree
at `d9452216a3c09e874ab3e70adcce89052954007a` was used for all candidate runs here.

## What changed

For a single output row with a transposed right operand, compute the equivalent
column product `B x`. This avoids packing the matrix and discarding most rows of
each tile. Retain the same K blocks and ordered fused operations. For strided output,
gather only if β is nonzero and scatter completed 128-element strips. Each worker
owns disjoint output. The extra stack buffer holds at most 1 KiB of f64 or 512 B of f32.
The speed difference includes dispatch, packing and arithmetic together.

[OpenBLAS dispatch](https://github.com/OpenMathLib/OpenBLAS/blob/develop/interface/gemm.c)
also considers GEMV for one-dimensional results. [Eigen](https://libeigen.gitlab.io/news/eigen_5.0.1_released/)
can express these as strided vector views. The benchmark gives Eigen that option. No
vendor code or dependencies enter production. Only the x86 AVX2/FMA backend changed.

## What reproduced

Each input is a separate precision, shape, vector orientation, pitch, scalar choice
and data seed. The two seeds share the first 12 shapes. These are **272 target inputs
across 22 shape pairs per precision**. Read
[scores.csv](scores.csv) for every fastest peer and median by pass. No averaging
across inputs or implementations.

| Inputs | Faster / unclear / slower vs previous PR | vs interim | vs tested external field |
|---|---:|---:|---:|
| 272 targeted row products | 272 / 0 / 0 | 272 / 0 / 0 | 0 / 18 / 254 |
| 136 controls | 3 / 133 / 0 | 3 / 118 / 15 | 0 / 2 / 134 |

For example, the compact f64 1 × 128 × 384 (M,N,K) NT overwrite at seed 87439
took 7.38–9.22 µs across four pass medians, 4.28–5.46 times faster than the prior PR.
oneMKL took 4.41–4.44 µs. Individual control medians fluctuated substantially.
All 15 interim losses were ordinary column GEMV at seed 87439. None qualified as
a loss on four further passes in [the alignment experiment](trials/aligned.csv).
Keep these cases open. No target win against the full external field was established.

[Separate allocator runs](heap.csv) measure the first product in each process after
allocating inputs and output. All 12 candidate cases retained zero extra Rust heap bytes.
At N=2048, K=1025 the f64 peak fell from 5,636,288 to 276 bytes. The counter excludes
stack, system allocations outside the Rust allocator and competitor memory. Prepared
inputs, process startup, cold caches, throughput, concurrency and resident memory need
separate matched tests.

## Measurement and validation

- Xeon Platinum 8573C VM, Linux x86_64, logical CPU 3 only, one worker. Load average
  at start 1.87 / 1.43 / 0.65 and end 1.27 / 1.34 / 0.68. Shared host, no fixed clocks.
- Rust 1.100.1 (20ddd01716a87c0fcf06ae4752d85a4abc15bcdf), LLVM 23.1.5, edition
  2021, `-O -C codegen-units=1 -C llvm-args=-align-all-functions=6`.
  g++ 14.2.0, `-O3 -march=native -std=c++17 -DNDEBUG -DEIGEN_DONT_PARALLELIZE`.
  [SHA-256 manifest](inputs.sha256) covers benchmark executables, Rust archives, drivers
  and loaded BLAS entry libraries. Paths embedded by rustc can affect binary digests.
- LP64 oneMKL 2026.2.2 GNU, Debian OpenBLAS pthread 0.3.29+ds-3 Cooperlake,
  scipy-openblas32 0.3.34.481.6 SkylakeX, Debian BLIS pthread 2.1-1,
  CasADi BLASFEO 0.1.4.2 (bundled header TARGET_GENERIC), Eigen 5.0.1
  (upstream tar.gz SHA-256 `e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec`).
  Debian 0.3.34+ds-2 required GLIBC_2.43. Its results are absent. Test optimized
  BLASFEO, faer, OxiBLAS and further platforms before drawing wider conclusions.
- Column-major GEMM with caller storage. Modes 0–3 are NT/TT, compact or padded by five.
  Mode 4 is ordinary GEMV and mode 5 is a small square or untransposed-right control.
  Both layouts also have correctness tests. The last five shapes per seed are randomized
  non-integer cases. Seed 92614831 was unseen during implementation. Each timed call
  starts with restored output. Reset, input creation and reference work are outside time.
  First call per cell recorded separately. Nine subsequent samples in ns include any
  work done inside each API. No subtraction for timer overhead on tiny inputs.
- Each provider runs in its own fresh process per pass, in forward, reverse, forward,
  reverse order. Raw files are `<seed>-<pass>.csv`. For every pass require the median
  of all nine samples and the two alternating subsets to agree beyond a 1.05× margin.
  A loss requires the same faster rival throughout. A win requires beating all rivals.
  This is a conservative screening rule. The original gate remains binding.
- Every call checked against scalar f64 accumulation. Small dyadic data require exact
  results. Otherwise the bound is (K+3) times machine epsilon times the sum of absolute
  contributions. Output gaps must remain exact. Candidate maximum absolute error was
  1.91e-5 for f32 and 6.04e-14 for f64. The previous PR and candidate had matching
  output fingerprints in all 408 cells. Fingerprints supplement the numerical checks.
- Release tests passed (107 root and 73 core), including poisoned padding, both layouts,
  β=0 with NaN input C, minimum extents, K boundaries and a three-worker allowance.
  AArch64 cross-check was compile-only. No i9 acceptance, Arm execution or GPU run.

## Rejected follow-ups

[Trial files](trials) include zero-context patches against the candidate, hashes and
measurements for seed 87439. Apply only in a disposable copy with `git apply --unidiff-zero`.
Reuse the driver, flags, CPU and four-pass rule. `four` interleaved with candidate,
then reversed. Four ordered FMAs per accumulator load helped 45/136 targets but
slowed the f32 1 × 2048 × 1025 control with untransposed right operand in all four
passes. The latter uses another path, so attribution is uncertain. Reject pending
isolation. `aligned` ran in candidate, aligned, interim, base order and reverse.
64-byte alignment alone had no consistent wins over candidate in 204 inputs.
Do not repeat either trial unchanged.

## Reproduce

From a checkout containing both Git revisions, set `OPENBLAS`, `OB34` (SciPy prefix),
`MKL`, `BLIS` and `BLASFEO` to absolute library paths and `EIGEN_DIR` to the Eigen
header root. Use a fresh directory and one available logical CPU.

```sh
taskset -c 3 bash comparisons/vector/run.sh /tmp/bismuth-vector-run
python3 -I comparisons/vector/report.py | diff -u comparisons/vector/scores.csv -
```
