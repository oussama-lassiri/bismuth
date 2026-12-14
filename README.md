# Bismuth

Bismuth is a dense linear algebra library for Rust. It implements real and complex matrix operations, factorizations, solves, and inversion with zero runtime dependencies. The optimized backend uses AVX2 and FMA on x86-64. The public interface uses Rust slices and explicit leading dimensions.

Speed depends on the calculation, matrix dimensions, number format and CPU. The [standard comparison with OpenBLAS](DOMINANCE.md) includes times, accuracy and thread counts. The [broader comparison](BREADTH.md) shows how the results changed on new matrix sizes and layouts, including what happened when each library ran first. The [experiment log](BENCHLOG.md) records accepted changes and unsuccessful attempts.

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

### Check solutions of different sizes

`solve_f64_ir_report` returns the solution and a `RefinementReport` with the matrix residual, worst individual right-hand-side residual, its zero-based column, correction count and f64 fallback flag. For multiple right-hand sides, the mixed solver scales each column separately and checks both errors before accepting an answer. The original `solve_f64_ir` return type is unchanged.

```rust
use bismuth::{solve_f64_ir_report, with_max_threads};

let (x, report) = with_max_threads(2, || {
    solve_f64_ir_report(1, 2, &[1.], &[1., 1e-50]).unwrap()
});
assert_eq!(x, vec![1., 1e-50]);
assert_eq!(report.worst_column_residual, 0.);
```

`with_max_threads` caps participating threads, including the caller. Use one inside an existing parallel loop to avoid competing for workers. Nested scopes can lower the cap and restore it on return or panic. Other application threads keep their own budgets. The cap does not reserve workers or shrink an existing pool.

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

| Operation | Rust API |
|---|---|
| Matrix multiplication | `gemm_f32`, `gemm_f64`, `cgemm`, `zgemm` |
| Independent products | `gemm_batched_*`, `gemm_strided_batched_*` |
| Triangular solve and symmetric rank-k update | `trsm_*`, `syrk_*` |
| LU, solve and inverse | `getrf_*`, `getrs_*`, `gesv_*`, `getri_*` |
| Complex f64 LU | `zgetrf`, `zgetrs`, `zgetri` |
| Rook pivoting with row and column swaps | `getrf_full_piv` |
| Cholesky, solve and inverse | `potrf_*`, `potrs_*`, `potri_*` |
| Inverse with f64 verification throughout | `invert_f64_checked` |
| Adaptive single-RHS solve | `solve_f64_auto` |
| Mixed precision with f64 verification | `solve_f64_ir`, `invert_f64_ir` |

Pivots and failure indices are zero-based. Complex values use interleaved `[real, imaginary]` pairs. Floating-point reduction order can vary with shape and thread count. The crate provides a Rust API for the listed operations. Software expecting CBLAS or Fortran symbols needs an adapter.

## Physics tables

`complex::meson_correlators` retains the previous layout selection. `complex::meson_correlators_low_memory` accepts the same arguments and tries a smaller working set for uneven and larger problems. It can trade speed for memory. Where the packed path applies, the latter streams at most six dense source operators at a time above side 1,024. Range and layout fallback can require full scratch. Start with an empty scratch vector when testing memory.

Both paths check whether the matrices prove that the entire table is real. If the reverse is the adjoint of the forward in the same metric that makes all operators self-adjoint (identity or opposite signs on the two halves), finite outputs receive an exact imaginary zero. No tolerance is used to establish this identity. Diagonal pairs still re-evaluate suspected cancellations in all other components with an exact dot product of the rounded weighted values. This screen can miss cases. It gives no general accuracy guarantee for arbitrary dense projections. See [table replay instructions](comparisons/README.md#replaying-a-physics-table).

## Build and verify

Use the unpublished `bismuth-core` package for a local consumer. It shares the library source with the root package and has no Rust dependencies or OpenBLAS discovery step. Keep the import name `bismuth`.

```toml
[dependencies]
bismuth = { package = "bismuth-core", path = "../bismuth/core" }
```

```sh
cargo build --manifest-path core/Cargo.toml --release --locked --offline
bash scripts/check_core.sh
```

The check runs the core tests, verifies historical target scoring, and builds a temporary application outside the checkout. The default x86-64 backend detects AVX2 and FMA at runtime. Other architectures use scalar matrix products. Arm64 has been checked under Linux user-mode emulation. Native performance on Arm and GPU execution remain unmeasured.

The root manifest remains the vendor validation harness. Its build script discovers OpenBLAS even if default features are disabled. The optional [competitive comparisons](comparisons/README.md) use a separate dependency lockfile. See the [measurements and limitations](comparisons/RESULTS.md).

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

The wrapper runs the frozen gate once, then repeats the complete throughput suite twice. Look for `MULTIRUN PASS` after the table of 26 medians. The three raw logs stay in the directory printed under `target/gate/`. This checks completeness and correctness. The report separately counts T1, T2 and T3. Use `python3 -I scripts/targets.py --require-targets LOG_DIRECTORY` to fail on a missed target. The peak thresholds assume the original default 5.7 GHz P-core.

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
