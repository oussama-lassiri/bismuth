# Bismuth

Bismuth is a linear algebra library for Rust, for dense and sparse matrices. It implements real and complex matrix operations, factorizations, solves, and inversion with zero runtime dependencies. Its iterative solvers also take operators that are never stored as a matrix, such as stencils and lattice operators. The optimized backend uses AVX2 and FMA on x86-64. The public interface uses Rust slices and explicit leading dimensions.

Speed depends on the calculation, matrix dimensions, number format and CPU. The [standard comparison with OpenBLAS](DOMINANCE.md) includes times, accuracy and thread counts; it measured the version of 12 December 2026. The [broader comparison](BREADTH.md) shows how the results changed on new matrix sizes and layouts, including what happened when each library ran first. The [experiment log](BENCHLOG.md) records accepted changes and unsuccessful attempts.

Documentation, examples and benchmarks are on the [project website](https://oussama-lassiri.github.io/bismuth-site/).

Start with the [plain-English project guide](BISMUTH_GUIDE.md). This page shows the Rust API for matrices. The [technical manual](BISMUTH_TECHNICAL.md) covers the manager for shared and repeated work, verification, storage and [offline workload analysis](comparisons/workload.py). The [17 December PLEIADES runbook](RUNBOOK-2026-12-17.md) contains the submitted jobs, log commands and acceptance criteria.

**Before benchmarking:** follow the [baseline and production evidence rules](comparisons/BASELINES.md). Verify current sources, tune the strongest compatible rivals, and separately establish what the research group used for that exact workload. The [GPU276 benchmark](comparisons/em1/gpu276/README.md) tunes direct QUDA and Bismuth on a separate gauge before comparing 800-input reports on two held-out fields.

For interruptible GPU distillation, use the [campaign crate and recovery protocol](campaign/README.md). The numerical core builds without the scheduler.

## Lattice QCD races of 20 December 2026

On one NVIDIA A100 and gauge fields we generated, a research solver in Bismuth finished a checked batch of 800 lattice solves in about a third of the time of the fastest QUDA setting we screened. On one 64-core node, its CPU counterpart took 44% to 51% of openQCD's time for 32 solves with setup. The [results page](https://oussama-lassiri.github.io/bismuth-site/benchmarks/lattice/) shows the figures and what they do not show.

The race programs live in [comparisons/em1/final-20261220](comparisons/em1/final-20261220/README.md). Both solvers are now also optional functions of the library: [`solve_mrhs_fast`](#lattice-dirac-solves) on processors, and `dirac_gpu_solve_duet_f64` in the [CUDA library](gpu/bismuth_gpu.h). The race figures belong to the race programs. The library versions were timed on one workstation only ([BENCHLOG](BENCHLOG.md) row 285), and the GPU one has not run on an A100. The [race record](comparisons/em1/final-20261220/results-final-20261220/RESULTS.md), the [test kits](comparisons/em1/final-20261220) and the [research report](research-report/Bismuth-Research-Report.pdf) are in this repository.

The [December Knechtli-scale report](KNECHTLI_BENCH.md) records an earlier generated test on one workstation, not a reproduction of the group's run. It predates the races. The [integration audit](comparisons/MAIN_AUDIT.md) of 14 December records which draft changes were verified and the evidence then still needed for the Knechtli comparisons.

Records written before 20 December 2026 cite twelve commit hashes that changed before publication. The [handoff ledger](HANDOFF.md) maps each one to its present hash.

## Multiply two matrices

This example multiplies a 2 × 3 matrix by a 3 × 2 matrix, both stored by row. With β = 0 the result overwrites the NaNs in the destination.

```rust
use bismuth::{gemm_f64, Layout::RowMajor, Transpose::NoTrans};

fn main() {
    let a = [1., 2., 3., 4., 5., 6.];
    let b = [7., 8., 9., 10., 11., 12.];
    let mut c = [f64::NAN; 4];
    gemm_f64(RowMajor, NoTrans, NoTrans, 2, 2, 3,
             1., &a, 3, &b, 2, 0., &mut c, 2);
    assert_eq!(c, [58., 64., 139., 154.]);
}
```

## Solve a linear system

The solvers use column-major matrices. The mixed-precision solver returns the solution, a verified relative residual and a flag indicating whether it needed a double-precision fallback.

```rust
use bismuth::solve_f64_ir;

fn main() {
    let a = [3., 1., 1., 2.];
    let (x, residual, used_f64) = solve_f64_ir(2, 1, &a, &[9., 8.]).unwrap();
    assert!((x[0] - 2.).abs() < 1e-12 && (x[1] - 3.).abs() < 1e-12);
    assert!(residual <= 1e-14);
    println!("residual {residual:e}, f64 fallback {used_f64}");
}
```

### Let the solver pick a method

For one right-hand side, `solve_f64_auto` tries up to 12 Jacobi steps when each row has a distinct strong pivot. Above 128 rows it can also try up to 32 steps when the positive diagonal entries are the selected row maxima, then check positive definiteness of the symmetric part by a shifted Cholesky factorization. Both paths require a fresh double-precision residual. A failed check or stalled iteration falls back to the verified LU solver. The returned `SolvePath` identifies the method that produced the solution.

```rust
use bismuth::{solve_f64_auto, SolvePath};

fn main() {
    // The strongest entry in each row lies off the main diagonal.
    let a = [0.03125, 1., 1., -0.03125];
    let (x, residual, path) = solve_f64_auto(2, 1, &a, &[3.0625, 1.90625]).unwrap();
    assert!(matches!(path, SolvePath::Jacobi { .. }));
    assert!((x[0] - 2.).abs() < 1e-12 && (x[1] - 3.).abs() < 1e-12);
    assert!(residual <= 1e-14);
}
```

A small backward error means that the computed solution satisfies a nearby system. For an ill-conditioned matrix the computed solution can still be far from the exact one. Use the same factorization with `getrs_*` for repeated solves against the same matrix.

## Solve a sparse system

`Csr` stores only the nonzero entries. Its `solve` needs no tuning: it uses conjugate gradients for symmetric matrices with a positive diagonal and BiCGStab for all others. If the first cheap steps are too slow, it builds a multigrid preconditioner. Up to 4096 unknowns it can also fall back to a dense factorization. Most steps run in single precision; the residual is always measured in double precision on the returned numbers. Check `converged`, because a hard system can miss the tolerance.

```rust
use bismuth::{iterative::Settings, sparse::Csr};

fn main() {
    // Heat flow along a rod of 1000 cells with fixed ends.
    let n = 1000;
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push((i, i, 2.0));
        if i > 0 { entries.push((i, i - 1, -1.0)) }
        if i + 1 < n { entries.push((i, i + 1, -1.0)) }
    }
    let a = Csr::from_entries(n, n, &entries).unwrap();
    let (x, report, method) = a.solve(1, &vec![1.0; n], &Settings::default());
    assert!(report.converged && report.residuals[0] <= 1e-10);
    assert!((x[0] - 500.0).abs() < 1e-3);
    println!("{method:?}, {} steps", report.steps);
}
```

Complex matrices are built with `Csr::from_complex_entries` and solved by the same call. For many products with one matrix, `a.prepare()` returns a rearranged copy that multiplies single vectors faster with bit-identical results. The [comparison with AMGCL and Intel oneMKL](comparisons/sparse/README.md) shows where the solver is fast and where it is not.

From C, call `bismuth_dsparse_solve` or `bismuth_zsparse_solve` from the [header](include/bismuth.h). They take the three usual arrays with indices from 0 or 1, so Fortran arrays work unchanged:

```c
int steps;
double worst;
/* 0: solved to 1e-10. 1: x holds the best result found; worst is its relative residual. */
int info = bismuth_dsparse_solve(n, nrhs, start, col, val, b, n, x, n, 1e-10, 100000, &steps, &worst);
```

### Solve without storing the matrix

`cg`, `zcg`, `bicgstab` and `zbicgstab` take the operator as a function that computes the rows it is asked for. The solver divides the rows among the threads and handles up to eight real or four complex right-hand sides at once. Entry `i` of vector `l` out of `k` is `x[i * k + l]`.

```rust
use bismuth::iterative::{cg, Precond, Settings};

fn main() {
    let n = 1000;
    let rod = |rows: std::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
        for (i, y) in rows.zip(y.chunks_exact_mut(k)) {
            for l in 0..k {
                let left = if i > 0 { x[(i - 1) * k + l] } else { 0.0 };
                let right = if i + 1 < n { x[(i + 1) * k + l] } else { 0.0 };
                y[l] = 2.0 * x[i * k + l] - left - right;
            }
        }
    };
    let b = vec![1.0; 3 * n]; // three right-hand sides, one after the other
    let (x, report) = cg(n, 3, &rod, Precond::None, &b, &Settings::default());
    assert!(report.converged && (x[0] - 500.0).abs() < 1e-3);
}
```

Results are bit-identical for every thread count if the operator's are. To need fewer steps with `cg` or `zcg`, pass the inverse diagonal as `Precond::Diagonal` or your own approximate inverse as `Precond::Rows` or `Precond::Whole`.

## Analyse polarized light images of the brain

[bismuth-pli](pli/README.md) turns 3D polarized light images into maps of nerve fibres. It is a package of its own in this repository and uses Bismuth only for its threads.

## Check an inverse

Use `getri_f64` when you already have LU factors. To invert a matrix from scratch and verify the result, pass `invert_f64_checked` the original matrix in packed column-major order. It keeps the input intact.

```rust
use bismuth::invert_f64_checked;

fn main() {
    // A has rows [1, 2] and [4, 4]. LU swaps them before elimination.
    let a = [1., 4., 2., 4.];
    let (inverse, residual) = invert_f64_checked(2, &a).unwrap();
    assert_eq!(inverse, [-1., 1., 0.5, -0.25]);
    assert_eq!(residual, 0.);
}
```

The function uses f64 throughout. It computes the full residual `R = I − AX` and returns `‖R‖∞ / (‖A‖∞ ‖X‖∞ + 1)`. It targets `1e-14` with up to five corrections. Acceptance requires a relative residual at most `1e-13 √n` and a computed `‖R‖∞ < 1`. A zero LU pivot returns `Err(j)` at its index. `Err(n)` means verification failed, which can happen when finite inputs overflow during elimination.

## Find an operation

**Not every operation is equally fast.** Matrix products, triangular solves with matrices, real symmetric updates, LU and real Cholesky are tuned for all cores. Against OpenBLAS on one thread the others take, through the C library:

- vector operations: 0.2 to 0.5 times as long for `dnrm2`, 0.7 to 1.0 for `idamax`, 0.9 to 1.1 for `ddot`, 1.2 to 1.4 for `daxpy`;
- matrix-vector operations: 1.0 to 1.3 times as long for `dger` and `dtrsv`, 1.0 to 2.6 for `dgemv`, 2.1 to 3.7 for `dsymv`;
- `dtrmm` 1.6 to 2.7 times, QR and least squares 1.2 to 1.3 times, complex `herk` and Cholesky 1.1 to 2.8 times, condition estimates 2.1 to 3.0 times as long;
- band systems 1.2 times as long with 20 diagonals on each side and 2.8 times with 200;
- symmetric eigenvalues 0.6 times as long with vectors, but 3.5 times at 100 × 100 and 6 times at 400 × 400 without. Matrices whose diagonal spans more than a factor of 4096 still take Jacobi rotations, which are many times slower but keep the digits of small eigenvalues;
- nonsymmetric eigenvalues 2.5 times as long at 100 × 100, and 3.5 times with vectors;
- singular values 1.5 times as long at 100 × 100. Tall matrices take 0.3 times as long at 2000 × 50 with all vectors and 1.2 times at 10,000 × 100 without. Other matrices use Jacobi rotations at full size, so expect larger gaps: about 20 times at 400 × 400 without vectors.

On many threads the gaps can be larger, because vector operations, most matrix-vector operations, condition estimates, band systems, nonsymmetric eigenvalues and the rotations for singular values run on one thread here. The largest that were measured with 24 threads are 13 to 16 times, for `dsymv` at 2000 × 2000 and `ddot` with a million numbers. Solves with symmetric indefinite factors and one right-hand side take 0.8 times as long as in OpenBLAS; their factorization is not timed. The `cabi` category of `bench_dominance` measures all this on your machine.

| Operation | Rust API |
|---|---|
| Matrix multiplication | `gemm_f32`, `gemm_f64`, `cgemm`, `zgemm` |
| Independent products | `gemm_batched_*`, `gemm_strided_batched_*` |
| Triangular solve and symmetric rank-k update | `trsm_*`, `syrk_*` |
| LU, solve and inverse | `getrf_*`, `getrs_*`, `gesv_*`, `getri_*` |
| Complex LU | `cgetrf`, `cgetrs`, `cgetri`, `zgetrf`, `zgetrs`, `zgetri` |
| Compact tridiagonal and general-band LU | [`tridiagonal`](src/tridiagonal.rs), [`band_lu`](src/band_lu.rs) |
| Indefinite symmetric or Hermitian solve | `ssysv`, `dsysv`, `chesv`, `zhesv` |
| QR/LQ and least squares | [`orthogonal`](src/orthogonal.rs) |
| Eigenvalues and singular values | `ssyev`, `dsyev`, `cheev`, `zheev`, [`geev`](src/geev.rs), [`svd`](src/svd.rs) |
| Rook pivoting with row and column swaps | `getrf_full_piv` |
| Cholesky, solve and inverse | `potrf_*`, `potrs_*`, `potri_*` |
| Inverse with f64 verification throughout | `invert_f64_checked` |
| Adaptive single-RHS solve | `solve_f64_auto` |
| Real and complex sparse matrices: product and solve | [`sparse::Csr`](src/sparse.rs) |
| Iterative solves for any operator | [`iterative`](src/iterative.rs): `cg`, `zcg`, `bicgstab`, `zbicgstab` |
| Mixed precision with f64 verification | `solve_f64_ir`, `invert_f64_ir` |

Rust pivot and failure indices are zero-based unless documented otherwise. The indefinite
factorizations use signed, one-based LAPACK `IPIV` entries to encode 1×1 and 2×2 pivots.
Complex values use interleaved `[real, imaginary]` pairs. Floating-point reduction order can vary with shape and thread count. The optional `capi` feature exports the CBLAS, Fortran and Dirac entry points declared in [bismuth.h](include/bismuth.h).

### Lattice Dirac solves

[`dirac`](src/dirac) builds the Wilson-Clover operator. `dirac::solver::solve_mrhs_bicgstab` solves it for many
right-hand sides. `solve_mrhs_fast` (C: `bismuth_dirac_solve_mrhs_fast`) takes the same arguments and is an option that
is usually faster. On x86-64 Linux with AVX2 and FMA and at least 8 time slices it uses the Duet solver from the
CPU race, checks every answer with the operator in double precision and hands what misses the tolerance, and everything
it does not support, to BiCGStab; `FastStats::fallback` says how many right-hand sides that were. Very light quarks
can take the fallback. For 16 right-hand sides on generated fields it took 28 to 52% of the time of
`solve_mrhs_bicgstab` on an i9-14900KF ([BENCHLOG](BENCHLOG.md) row 285). Its workers
wait for each other, so keep other programs off its cores: without hyperthreading, two busy programs on its eight cores
made it about 2.7 times slower than `solve_mrhs_bicgstab`. Measure on your own lattice before relying on it for speed.

### C, Fortran and LAPACKE ABI

The optional [C header](include/bismuth.h) lists the supported routines. The shared library includes
real and complex CBLAS and Fortran Level 1–3 operations, including structured, packed and banded
Level 2; grouped and strided GEMM; dense, general-band and tridiagonal LU; Cholesky and
symmetric/Hermitian indefinite solves; QR/LQ least-squares drivers; eigensolvers and SVD;
and selected high-level and workspace LAPACKE routines. These are supported entry points, not a promise of
complete OpenBLAS or LAPACK coverage. Fortran indices are one-based; CBLAS index results are
zero-based. OpenBLAS-compatible thread controls set Bismuth's native worker limit, not OpenMP state.
All builds cap job participants and pool workers by the available CPU count, lowered by a positive
`BISMUTH_NUM_THREADS` or, if that is unusable, a positive first entry in `OMP_NUM_THREADS`.
Only when neither is usable does the C ABI look for an initial desired thread count in
`OPENBLAS_NUM_THREADS`, `OPENBLAS_DEFAULT_NUM_THREADS`, then `GOTO_NUM_THREADS`, in that order.
The setters can change the desired count up to the hard cap. The default Rust build ignores the
OpenBLAS and GotoBLAS environment variables.

Where a program can notice that it runs on Bismuth:

- An illegal argument is reported to `xerbla_`, also to the program's own one, and the call returns. LAPACKE functions
  report the name and argument number of the Fortran routine; an unknown layout or a NaN only shows in their status.
- A LAPACK or LAPACKE solver that gets no memory for a large matrix returns the status -1010 (LAPACKE: -1010 or -1011)
  after a message on standard error. A routine without a status that needs a copy of a matrix, such as `cblas_dtrmm`,
  stops the program instead of returning a wrong result. A product, such as `cblas_dgemm`, works in smaller parts.
- Arrays may lie at any address. A scalar passed by reference must have the alignment of its type, or the program may stop.
- Calls work in a forked child, in exit handlers and in static destructors.
- `LAPACKE_NANCHECK=0` in the environment switches the checks for NaN off, as in the reference LAPACKE.
- `bismuth.h` takes the place of `cblas.h`, but leaves out OpenBLAS's complex types and its bfloat16 and float16 functions. It declares the affinity functions on Linux if `_GNU_SOURCE` is defined before any system header. Include a vendor's `lapacke.h` before it.
- `bismuth_dirac_setup` returns `NULL` for links that are off SU(3) by more than 1e-5.

On Linux, `openblas_getaffinity` and `openblas_setaffinity` access native worker CPU masks
(`_GNU_SOURCE` for C callers); the last configured thread index refers to the calling thread.
`openblas_set_threads_callback_function` lets an application replace native parallel job
dispatch with a synchronous scheduler. Passing `NULL` restores native dispatch.
An issuing thread can request an `openblas_cancel_token` before starting CBLAS or Fortran
GEMM. Another thread can atomically read and cancel that operation's generation with
`openblas_cancel`. Cancelled output must be discarded; a stale generation cannot cancel
later GEMM calls. The issuing thread must stay alive while its token is in use.
When preloading Bismuth over a compatible vendor library already in the process, symbols Bismuth
does not implement can resolve to that vendor library. Linking Bismuth alone provides no such fallback.
For wider standalone coverage without a vendor shared library, use the optional
[LAPACK compatibility build](scripts/full_lapack/README.md).

Build with `--features capi` for LP64. For 64-bit BLAS dimensions, strides, pivots, and LAPACK
status values, build a **separate** library with `--features ilp64` and compile C callers with
`-DBISMUTH_ILP64`. Both variants export the same routine names and are binary-incompatible:
do not mix the header setting, callers, or libraries. On Linux each library calls its own routines even when
another BLAS was loaded first; only `xerbla_` is taken from the program if it has one. The C ABI uses the standard library and
the system C runtime. Both features include the AVX-512 backend on x86-64 and require a newer
compiler for the C-variadic `cblas_xerbla` entry point. Use Rust 1.100.1, not 1.88.0.

The tuned AVX2/FMA paths and conformance audit target Linux x86-64. Real GEMM can also use
NEON on AArch64, VSX on little-endian POWER Linux, and RVV 1.0 on RISC-V Linux when the CPU
and calling thread enable it. On x86-64, set `BISMUTH_GEMM_BACKEND=avx512` before the first
GEMM to opt into AVX-512F on supported hardware. Parallel calls still use AVX2/FMA where
available; the additional packed drivers are single-threaded. Unsupported CPUs and
range-sensitive operands fall back to the existing drivers. There is no SVE backend.
Portable builds have been cross-linked for Windows x64 and Apple arm64/x64. Correctness
checks for the additional SIMD paths used emulation and do not establish native performance
or tuning on those targets. The library itself does not link to OpenBLAS.

## Build and verify

Use the unpublished `bismuth-core` manifest for a local consumer on Linux x86-64. It builds the same production source as the root package and requires no vendor libraries at build time or runtime. Keep the import name `bismuth`.

```toml
[dependencies]
bismuth = { package = "bismuth-core", path = "../bismuth/core" }
```

On x86-64, the default pure-Rust `bismuth-core` build supports Rust 1.88.0. The test kits
compile the library directly with `rustc --edition 2021 --crate-type rlib src/lib.rs`.
Plain kit builds use AVX2/FMA where available and otherwise fall back to scalar code.
On a newer compiler, enable `--features avx512` on the core manifest to include the AVX-512
backend, then set `BISMUTH_GEMM_BACKEND=avx512` at runtime to opt in on supported hardware.
The root manifest enables AVX-512 by default; use `--lib --no-default-features` to build
only the root library with Rust 1.88.0.

With the Rust toolchain you want to verify on `PATH`, run:

```sh
./scripts/check_rust_core.sh
```

The script checks the vendor-free Cargo release build and both direct `rustc` modes
(bare and edition 2021), then links and runs the solver correctness suite against the kit rlib.

From the repository, build and run the independent tests offline. Enable `capi` when building the shared library for C or Fortran callers, always from
`core/Cargo.toml`: a library built from the main manifest can end up calling routines of another BLAS in the same process.

```sh
cargo test --release --locked --offline --manifest-path core/Cargo.toml
cargo build --release --locked --offline --manifest-path core/Cargo.toml --features capi
```

For reproducible ABI validation, install a C compiler and Python 3 with NumPy, and point to a
separate **LP64** OpenBLAS build with both LAPACK and LAPACKE:

```sh
BISMUTH_LAPACK_LIB=/path/to/openblas/lib/libopenblas.so ./scripts/check_abi.sh
```

The check builds separate release libraries under `target/abi/`, links native C callers against
each integer ABI, and compares LP64 results with the independent reference. It does not measure
throughput.

A standalone ILP64 build uses a different output directory:

```sh
cargo build --release --locked --offline --manifest-path core/Cargo.toml \
  --features ilp64 --target-dir target/ilp64
```

The root Cargo manifest discovers `libopenblas.so` at build time, including with default features disabled. It runs the OpenBLAS validation and benchmark suites on the audited host.

For the complete test and performance suites, use the two separate LP64 OpenBLAS builds described in [the reproduction notes](DOMINANCE.md#reproduction-on-the-audited-host). Set `OPENBLAS_LIB_DIR` to the BLAS directory and `BISMUTH_LAPACK_LIB` to the LAPACK-enabled shared object. The benchmark CPU masks follow the audited host topology.

```sh
OPENBLAS_NUM_THREADS=1 cargo test --release --locked
OPENBLAS_NUM_THREADS=1 cargo run --release --bin bench_openblas
OPENBLAS_NUM_THREADS=1 cargo run --release --bin bench_dominance
```

For the full GEMM gate, use a checkout with a local `main` branch, Bash, Python 3 and GNU binutils. Git records the executable bit but does not preserve the gate's read-only mode. Restore it after cloning.

```sh
chmod 555 scripts/gate.sh
./scripts/gate_mt.sh
```

Before a merge, run `./scripts/gate_all.sh` instead of the gate alone: it also tests the C interface and the packages `core`, `campaign` and `pli`, which the frozen gate leaves out, and ends with `GATE ALL PASS`.

`gate_mt.sh` runs the frozen gate once, then repeats the complete throughput suite twice. Look for `MULTIRUN PASS` after the table of 26 medians. The three raw logs stay in the directory printed under `target/gate/`. This checks completeness and correctness. A pass alone says nothing about which library was faster.

Other programs distort the figures. On a computer that is not idle use `scripts/quiet.sh scripts/gate_mt.sh`: it waits for a quiet moment, and says afterwards how many processors other programs used during the run.

Use `python3 -I scripts/targets.py --require-targets LOG_DIRECTORY` to score the three logs against the i9 targets in [SPEC.md](SPEC.md) section 5. Use the specified 5.7 GHz P-core for the 1-thread peak check.

### Compare repeated runs

Capture the standard output from each full run separately. The scoring script checks the 110 case identifiers, reports the input hashes and combines the independent time medians. Keep standard error separate from the performance tables.

```sh
cargo build --release --locked --bin bench_dominance
for run in 1 2 3
do
    OPENBLAS_NUM_THREADS=1 target/release/bench_dominance > "run-$run.log" 2> "run-$run.err" || exit 1
done
python3 scripts/score_dominance.py run-1.log run-2.log run-3.log
```

Two optional comparisons use both permuted dominant and general dense matrices. They run separately from the 110 standard cases.

- `cargo run --release --bin bench_dominance -- auto` compares pure f64 LU, verified mixed precision and adaptive single-RHS solves.
- `cargo run --release --bin bench_dominance -- checked` includes the cost of allocating and verifying the f64 inverse. The OpenBLAS comparison times factorization and inversion from the original matrix, with input resets and residual checks outside its timer.

A third one calls the vector, matrix and LAPACK routines of two C libraries, small and large, on one thread and on all cores:

```sh
BISMUTH_CABI_LIB=/path/to/libbismuth.so BISMUTH_LAPACK_LIB=/path/to/libopenblas.so \
    cargo run --release --bin bench_dominance -- cabi
```
