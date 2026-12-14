# One-worker triangular solve comparisons

14 December 2026. Draft production change [3280e70](https://github.com/oussama-lassiri/bismuth/commit/3280e7073153eb1f6e7cd74b791f8c064aaf2f94) includes [the shared product change](https://github.com/oussama-lassiri/bismuth/commit/63f2a9ddc4b7660ec396a6e82164ccd8b04018ac).
The base is PR head `e7123240809ae46ea30b369ad5f04f90cb37d70a`. Interim is
`0267ec7253af29c5de9ad895e48594595a38cc8a`. The base and interim archives from the
[vector experiment](../vector/inputs.sha256) were reused with identical hashes.
The accepted i9 binary is unavailable. Nothing here passes or replaces that gate.

## Result

One logical CPU of a shared Xeon Platinum 8573C VM. Each entry below counts individual
inputs with the same result across alternating passes. Order is faster / unclear / slower.
[Per-input times, fastest external implementation and ratios](scores.csv).

| Operation | Inputs | vs previous PR | vs interim | vs matrix APIs | including vector APIs |
|---|---:|---:|---:|---:|---:|
| Single RHS with dot updates | 256 | 191 / 65 / 0 | 194 / 62 / 0 | 1 / 46 / 209 | 0 / 3 / 253 |
| Single RHS with column updates | 256 | 16 / 240 / 0 | 125 / 131 / 0 | 12 / 34 / 210 | 0 / 3 / 253 |
| Multiple RHS | 96 | 0 / 96 / 0 | 0 / 96 / 0 | 0 / 0 / 96 | 0 / 0 / 96 |

**The comparator changes the conclusion.** Thirteen wins against matrix solve APIs
disappeared once we allowed a [triangular vector solve](https://netlib.org/blas/dtrsv.f)
for a single RHS. OneMKL's vector solver was often fastest. At d=256, f64, flags 4,
seed 4123, Bismuth took 14.63–15.22 µs in the external passes, oneMKL TRSV took
3.49–3.50 µs. Bismuth used 57–62% of the previous PR's time across eight passes.
The fresh seed 519259 improved on 50/128 inputs, leaving 78 unclear.

**Changes.** With one RHS the left solve can borrow disjoint slices instead of copying
each solved block. A contiguous right row is also a column of the transposed system.
The AVX2/FMA product backend evaluates four independent dot products together for
Aᵀx and xᵀB, with overlapping reads for the final group and one write per output per
panel. The K partition and fused accumulation order stay intact. Compare BLIS's
[fused level-1 operations](https://github.com/flame/blis/blob/master/docs/BLISObjectAPI.md).
This approach avoids the cancellation risk of the pre-inversion trial in BENCHLOG T41.

[Heap probes](heap.csv) ran separately with identity factors, one fresh process per
case. At d=1031, f64, right, untransposed, the previous PR peaked at 1,647,120 bytes
of additional Rust heap and retained 1,104,224. All 48 candidate probes measured
zero incremental Rust heap. These exclude caller buffers, stack, runtime allocations
outside Rust and vendor memory. There is no end-to-end memory ranking.

## Controls and exclusions

- Passes a–d ran each implementation in a separate process, reversing order every pass.
  Passes e–h repeated Bismuth and its controls in fresh processes. The [report](report.py)
  requires a factor above 1.05 in the same direction for all medians and their odd and
  even subsets. A loss requires one common faster rival. Winning requires beating all.
  An unclear result is not proof of parity. Ratios are candidate time divided by peer time.
- Individual four-pass groups signaled slower controls at f64 d=63 with two RHS (flags 14)
  and f32 d=481 with one RHS (flags 7). Neither persisted over all eight. Keep both open.
  The earlier d=263 f32 flags 15 regression did persist for eight passes with the
  slice-only implementation. That version was rejected. Normalizing compact right rows
  removed the repeated loss. No benchmark dimension enters the dispatch.
- [Trial data](checks.zip) retain the rejected split version's Bismuth comparisons and
  neighboring product runs with [build hashes](checks.sha256). The split variant omits
  the compact-right branch. The first dot implementation in the inner driver slowed
  the existing padded f64 127 by 255 vector control. Moving dispatch out of the driver
  and then normalizing right rows left 26/28 applicable vector controls faster and two
  unclear, with no consistent loss in the full 204-input vector recheck. Vector files
  have the [previous driver](../vector/bench_openblas.rs) column order without a header.
  In these files candidate denotes the previous PR, normal denotes this proposal.
- Inputs are prebuilt column-major triangular matrices. Single RHS dimensions span
  9 to 1031, with two randomized shape sets after the original eight dimensions.
  Two, seven and sixteen RHS are controls at d=63, 96 and 129. Flag bits 1, 2, 4 and 8
  select right, upper, transpose and implicit unit diagonal. Pitches alternate compact
  and +5. Alpha is 1 or −0.75. These choices are coupled, not a full Cartesian sweep.
  RHS restoration is untimed. Scaling, view construction and workspace inside each API
  are timed. Vector adapters include scaling and use strided output for right solves.
  First-call time is retained separately from nine warm samples in ns.
- Each solve must repeat its output, preserve sentinel gaps and pass the independent
  componentwise f64 residual check. Unused entries including unit diagonals are NaN.
  Maximum residual divided by the sum of absolute contributions including RHS was
  1.84e−7 for f32 and 2.71e−15 for f64. Candidate and PR output fingerprints matched
  on all 608 inputs. These are well-conditioned systems. Extreme scaling, ill-conditioning,
  non-finite active data, full layouts, parallel budgets and factorization costs remain open.

## Reproduction

Linux x86_64, CPU 3 only. Load averages 2.40 / 1.24 / 0.50 before external passes and
1.98 / 1.24 / 0.52 after. Rust 1.100.1, LLVM 23.1.5, edition 2021, `-O -C codegen-units=1
-C llvm-args=-align-all-functions=6`. [Input hashes](inputs.sha256) cover executables,
archives, drivers and library entry points. Paths embedded in binaries can change hashes.

Set `OPENBLAS` to Debian pthread 0.3.29 Cooperlake, `OB34` to scipy-openblas32
0.3.34.481.6 SkylakeX, `BLIS` to Debian pthread 2.1, `MKL` to oneMKL 2026.2.2 GNU LP64
and `BLASFEO` to CasADi 0.1.4.2 generic, using absolute shared library paths.
Use the release artifacts of `cargo build --release --locked --manifest-path comparisons/Cargo.toml`.
Set `RLIBS` to the directory of dependency rlibs including proc macros, and `FAER`,
`OXBLAS` and `OXMAT` to the individual rlib paths for faer 0.24.4, oxiblas-blas and
oxiblas-matrix 0.2.4. Both Rust adapters use sequential in-place APIs.
The four `_sv` labels use TRSV. The other native labels use TRSM. No vendor dependency
was added to production.

```sh
taskset -c 3 bash comparisons/tri/run.sh /tmp/tri-new
python3 -I comparisons/tri/report.py | diff -u comparisons/tri/scores.csv -
```

Each zip contains raw CSV files named by seed and pass. Verification on the candidate
passed 109 release tests, 75 core tests and the AArch64 compile check. The two new
micro-kernel instances contained fused instructions and had no vector-stack matches
in the local release benchmark binary. Native Arm, GPU and the original i9 tests remain open.
