# Bismuth

Bismuth is a dense linear algebra library for Rust. It implements real and complex matrix operations, factorizations, solves, and inversion with zero runtime dependencies. The optimized backend uses AVX2 and FMA on x86-64. The public interface uses Rust slices and explicit leading dimensions.

The [measured comparison with OpenBLAS](DOMINANCE.md) includes losses, residuals, and thread counts. The [experiment log](BENCHLOG.md) records accepted changes and failed hypotheses. Speed depends on the operation, shape, precision, and hardware.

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
| Adaptive single-RHS solve | `solve_f64_auto` |
| Mixed precision with f64 verification | `solve_f64_ir`, `invert_f64_ir` |

Pivots and failure indices are zero-based. Complex values use interleaved `[real, imaginary]` pairs. Floating-point reduction order can vary with shape and thread count. The crate provides a Rust API for the listed operations. Software expecting CBLAS or Fortran symbols needs an adapter.

## Build and verify

The tested environment is Linux x86-64. Cargo discovers `libopenblas.so` at build time, including with default features disabled. OpenBLAS supplies the test and benchmark reference. The library itself uses only Rust. To use it from another local project, point a path dependency at this checkout and set `default-features = false`.

```sh
cargo build --release --lib --no-default-features
cargo doc --no-deps --no-default-features
```

To compile just the library independently of the Cargo reference harness, run this from the checkout.

```sh
rustc --edition 2021 --crate-name bismuth --crate-type rlib -O src/lib.rs -o libbismuth.rlib
```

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

The wrapper runs the frozen gate once, then repeats the complete throughput suite twice. Look for `MULTIRUN PASS` after the table of 26 medians. The three raw logs stay in the directory printed under `target/gate/`. This checks completeness and correctness. A pass alone says nothing about which library was faster.

Run the optional solver comparison with `cargo run --release --bin bench_dominance -- auto`. It reports pure f64 LU, verified refinement and adaptive solves side by side for dominant and general dense systems. These extra measurements are separate from the 110 standard comparisons.
