# Reproducing the comparisons

**Update.** [The two-pass comparison](GAPS.md) separates Bismuth and native workers into different processes. Use it for current per-case rankings. The earlier paired timings below can be sensitive to competing worker pools.

This directory is a separate, unpublished consumer of [the core package](../core/Cargo.toml). It has a separate lockfile. Building or using Bismuth does not install these competitors. The [measurements](RESULTS.md) are exploratory and apply to the specified machine and inputs.

## Build and run

Use a recent stable Rust compiler, Linux, Python 3 and trusted LP64 vendor builds with 32-bit BLAS integers. The optional libraries are loaded from explicit paths. Point `OB_LIB` at OpenBLAS with CBLAS, `BISMUTH_LAPACK_LIB` at an OpenBLAS build with Fortran LAPACK, `BLIS_LIB` at BLIS with CBLAS and `MKL_LIB` at Intel's runtime. Make their shared-library dependencies discoverable by the dynamic loader. Use the same compiler, build flags and CPU mask for every revision. The checked-in Cargo configuration at the repository root affects builds launched inside the checkout.

```sh
cd comparisons
cargo test --release --locked
cargo build --release --locked
export MKL_THREADING_LAYER=GNU
taskset -c 5 ./run.sh /tmp/bismuth-one
taskset -c 0-3 ./run.sh /tmp/bismuth-four
taskset -c 0-7 target/release/bench_openblas --sweep > /tmp/sweep.csv
python3 -I summarize.py /tmp/sweep.csv > /tmp/medians.csv
```

Choose CPU IDs from the available affinity mask. Use fresh output directories. With a custom Cargo target directory, set `COMPARISON_BIN` to the absolute binary path. The script starts a fresh process for each vendor, fingerprints the binaries, and saves raw measurements and per-provider summaries. Where active wait policies are configurable, it requests passive waiting. One vendor's spinning worker team can otherwise interfere with another. The configured budget is an upper bound. CPU quota, affinity, frequency, packing, library dispatch and worker utilization still matter.

To compare revisions, preserve the earlier executable and both complete logs. Run the pair again in reverse order. `python3 -I summarize.py new.csv --baseline old.csv --margin 0.05` flags slowdowns over 5% in both timing directions and overall. Investigate flags that recur in both pairs, including unaffected controls. A lower `median_ns` is better. A `time_over_bismuth` above one means the named provider took longer than Bismuth's ordinary operation. A reused factor is a different starting point. Compare it only as a separate user choice.

## What is timed

The deterministic generator uses the same seed and column-major f64 values for each provider. Each job warms once and runs six times, alternating forward and reverse order. Every sample is checked outside the timer. The benchmark stops on a wrong answer. It includes adapter code inside the call, including any allocation required by that API. Findings apply to the selected API and configuration.

- **Products** cover f64 NN multiplication, transposed A with α = −1.25, β = 0.5 and C initially one, complex f64 multiplication, and lower symmetric updates. The 53 × 176 × 202 family matches the published operation and coefficients with fresh data. faer scales C in the timed call for the general β case. Its triangular multiplication and OxiBLAS SYRK use the lower triangle. The reference is a separate scalar loop. The per-component error limit is `1e-12 √k`. Rust controls run sequentially. Ordinary vendor complex GEMM and optional three-real-product variants have separate names.
- **Batch** compares native strided interfaces where exported. The CBLAS call uses the row-major view of Cᵀ = Bᵀ Aᵀ. The column-major branch in the tested OpenBLAS 0.3.34 source checked leading dimensions before assigning them. Its rejected output failed the checker. `--outer` instead splits an ordinary single-threaded GEMM loop among application threads. That control includes thread creation. Bismuth reuses its own pool.
- **Solves** use `--solves` with an LP64 `dgesv_` library in `OB_LIB` or `MKL_LIB`. Each provider starts with immutable inputs and returns a solution, including necessary copies. The dominant case permits iteration. The rotation block forces two rows to share a preferred pivot. Scaling that matrix by 1e50 forces f64 fallback. Multiple right-hand sides include a column scaled by 1e−50. The maximum absolute solution error in each column, divided by its own reference maximum, must be below 1e−11. Bismuth's automatic path and reuse of previously computed LU factors have separate labels. BLIS supplies product controls only.
- **Worker budgets** use `--sweep` with Bismuth alone. It tests limits of 1, 2, 4, 8 and 24 subject to available parallelism. The 301–512 cases include 372, 373 and 374. Keep 1,032 and 1,838 as controls. The reported count is a cap, including the caller.

## Replaying a physics table

Both executables named `bench_openblas` accept `--meson N REPEATS RESULT [INPUT]`. That mode uses the low-memory entry point. This directory's executable also accepts `--meson-standard` for the default Bismuth layout and `--vendor-meson` for ordinary complex BLAS. Set exactly one vendor path for the latter. The control builds dense paired or crossed projections using ordinary complex GEMM, applies diagonal entries directly and streams three source projections at a time through the trace. It uses no Bismuth multiplication code. Choose tolerances with the data owner before a production comparison. The following example illustrates synthetic inputs.

```sh
bin=target/release/bench_openblas
export MKL_NUM_THREADS=4 MKL_INTERFACE_LAYER=LP64 MKL_DYNAMIC=FALSE OMP_NUM_THREADS=4
python3 -I ../scripts/check_meson.py fixture "$bin"
taskset -c 0-3 "$bin" --meson 1300 3 /tmp/bi.bin
env -u OB_LIB -u BLIS_LIB taskset -c 0-3 "$bin" --vendor-meson 1300 3 /tmp/mkl.bin
python3 -I ../scripts/check_meson.py compare /tmp/mkl.bin /tmp/bi.bin --atol 1e-6 --rtol 1e-10
```

The optional input is a headerless stream of little-endian f64 numbers. Require positive even N and h = N/2. Store each complex matrix column by column with adjacent real and imaginary parts. Write the two N × N matrices F then R, then 28 h × h blocks in groups of seven (paired sink, cross sink, paired source, cross source), then 14 real vectors of length N (seven sink, seven source). Each bank is ordered diagonal, paired, cross. Output is 441 complex pairs at `sink + 21 × source`. The sign is negative, with no conjugation or extra spin factor. Outputs use exclusive file creation. Omitted input selects deterministic synthetic data. Input loading and final file writing are outside the timer.

Iteration zero is cold. Each later iteration checks exact equality against the first. Scratch bytes count the caller's retained vector. Linux peak KiB is the process high-water mark including inputs, allocator and worker memory. Use a fresh process per size. For diagnostics build the root binary with `--features meson-profile`. It reports allocation, projection, trace and final fold times plus peak memory and the retained complex scratch buffer of each participating thread. These extra synchronizations disturb timings. Collect performance data without the feature.
