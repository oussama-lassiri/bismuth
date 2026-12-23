//! Dense and sparse linear algebra with typed Rust slices and explicit leading dimensions.
//!
//! [`gemm_f64`] and [`gemm_f32`] compute `C ← α op(A) op(B) + β C` in row-
//! or column-major order. Zero β ignores C on entry. Zero α skips A and B.
//! The last column (or row) needs only its logical length, without padding.
//! On x86-64, runtime detection selects AVX2 and FMA when available.
//!
//! The real and complex factorization routines use column-major matrices,
//! zero-based pivots and zero-based failure indices. [`solve_f64_ir`] and
//! [`invert_f64_ir`] report a measured residual and whether f64 fallback ran.
//!
//! [`sparse`] holds sparse matrices and solves with them in one call. [`iterative`]
//! solves for any linear operator given as a function, stored or not.

#![deny(unsafe_op_in_unsafe_fn)]

extern crate core;

/// `vec![value; count]` that panics if the memory is missing. The standard one ends the program, so that a C caller of a
/// solver would never see its error code.
macro_rules! vec {
    ($value:expr; $count:expr) => { crate::filled($value, $count) };
    ($($item:tt)*) => { ::std::vec![$($item)*] };
}
#[inline]
pub(crate) fn filled<T: Clone>(value: T, count: usize) -> Vec<T> {
    // Asking first, and only for large arrays, keeps the untouched zero pages that the standard macro gets from the system.
    let large = count.saturating_mul(std::mem::size_of::<T>()) >= 1 << 17;
    assert!(!large || room::<T>(count), "bismuth: not enough memory for {} numbers", count);
    ::std::vec![value; count]
}
/// Whether there is memory for `count` numbers.
pub(crate) fn room<T>(count: usize) -> bool {
    let mut trial = Vec::<T>::new();
    let enough = trial.try_reserve_exact(count).is_ok();
    std::hint::black_box(&trial); // or the compiler takes the request for useless and its success for granted
    enough
}
/// `collect` for `count` items that panics if the memory is missing.
pub(crate) fn gather<T>(count: usize, items: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut v = Vec::new();
    assert!(v.try_reserve_exact(count).is_ok(), "bismuth: not enough memory for {} numbers", count);
    v.extend(items);
    v
}
/// `resize` to a larger `count` that panics if the memory is missing.
pub(crate) fn extend<T: Clone>(v: &mut Vec<T>, count: usize, value: T) {
    assert!(v.try_reserve(count - v.len()).is_ok(), "bismuth: not enough memory for {} numbers", count);
    v.resize(count, value);
}

pub mod reference;
#[macro_use]
mod loops;
mod number;
pub mod batch;
pub mod complex;
pub mod level3;
pub use batch::{gemm_batched_f32, gemm_batched_f64, gemm_strided_batched_f32, gemm_strided_batched_f64};
pub use complex::{cgemm, zgemm, CTranspose};
pub use level3::{syrk_f32, syrk_f64, trsm_f32, trsm_f64, Diag, Side, Uplo};
pub mod lu;
pub use lu::{getri_f32, getri_f64, gesv_f32, gesv_f64, getrf_f32, getrf_f64, getrs_f32, getrs_f64};
pub mod cholesky;
pub use cholesky::{potrf_f32, potrf_f64, potri_f32, potri_f64, potrs_f32, potrs_f64};
pub mod refine;
pub use refine::{solve_f64_auto, SolvePath, solve_f64_ir, invert_f64_ir, invert_f64_checked};
pub mod pivot;
pub use pivot::{getrf_full_piv};
pub mod zlu;
pub use zlu::{zgetrf, zgetri, zgetrs};
mod complex_trsm;
pub use complex_trsm::{ctrsm, ztrsm};
mod herk;
pub use herk::{cherk, zherk};
mod complex_pot;
pub use complex_pot::{cpotrf, cpotri, cpotrs, zpotrf, zpotri, zpotrs};
mod clu;
pub use clu::{cgesv, cgetrf, cgetri, cgetrs};
pub mod dirac;
#[macro_use]
pub mod iterative;
pub mod sparse;
pub mod orthogonal;
pub mod tridiagonal;
pub mod band_lu;
pub mod condition;
pub mod svd;
pub mod geev;
mod eigen;
mod indefinite;
pub use indefinite::{ssytrf, ssytrs, ssysv, dsytrf, dsytrs, dsysv, chetrf, chetrs, chesv, zhetrf, zhetrs, zhesv};
pub use eigen::{ssyev, dsyev, cheev, zheev, ssygv, dsygv, chegv, zhegv};
mod blis;
mod pool;
#[cfg(target_arch = "x86_64")]
mod ukr;

#[inline]
pub(crate) fn avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    { std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// Run a bounded team; callers must tolerate fewer participants (including one).
#[doc(hidden)]
pub fn parallel_team(limit: usize, work: &(dyn Fn() + Sync)) {
    pool::run(limit.clamp(1, pool::threads()), work);
}

pub mod monitor;
#[cfg(feature = "supervisor")]
pub mod supervisor;
#[cfg(any(test, feature = "bench"))]
pub mod ffi_openblas;
#[cfg(feature = "bench")] pub mod dl;
#[cfg(feature = "capi")] pub mod capi;

/// Storage order of all three matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    ColMajor,
    RowMajor,
}

/// Whether an operand is used as stored or transposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transpose {
    NoTrans,
    Trans,
}

/// Double-precision GEMM. `C` is `m x n`, `op(A)` is `m x k`, `op(B)` is `k x n`.
///
/// # Panics
/// On a leading dimension smaller than the stored row (or column) length, or a
/// slice shorter than the minimal BLAS length.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f64(
    layout: Layout,
    transa: Transpose,
    transb: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    let _timer = crate::monitor::enter("gemm_f64");
    check(layout, transa, transb, m, n, k, a.len(), lda, b.len(), ldb, c.len(), ldc);
    let (ta, tb) = (transa == Transpose::Trans, transb == Transpose::Trans);
    match layout {
        Layout::ColMajor => blis::gemm_f64(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc),
        // Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T.
        Layout::RowMajor => blis::gemm_f64(tb, ta, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc),
    }
}

/// Single-precision GEMM. Same contract as [`gemm_f64`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(
    layout: Layout,
    transa: Transpose,
    transb: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    let _timer = crate::monitor::enter("gemm_f32");
    check(layout, transa, transb, m, n, k, a.len(), lda, b.len(), ldb, c.len(), ldc);
    let (ta, tb) = (transa == Transpose::Trans, transb == Transpose::Trans);
    match layout {
        Layout::ColMajor => blis::gemm_f32(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc),
        Layout::RowMajor => blis::gemm_f32(tb, ta, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc),
    }
}

/// Validates leading dimensions and slice lengths like BLAS `xerbla`, in the
/// caller's layout. `rows x cols` is the matrix as stored (before `op`).
#[allow(clippy::too_many_arguments)]
fn check(
    layout: Layout,
    transa: Transpose,
    transb: Transpose,
    m: usize,
    n: usize,
    k: usize,
    a_len: usize,
    lda: usize,
    b_len: usize,
    ldb: usize,
    c_len: usize,
    ldc: usize,
) {
    let stored = |t: Transpose, r: usize, c: usize| if t == Transpose::Trans { (c, r) } else { (r, c) };
    let (ar, ac) = stored(transa, m, k);
    let (br, bc) = stored(transb, k, n);
    let mats = [("A", ar, ac, a_len, lda), ("B", br, bc, b_len, ldb), ("C", m, n, c_len, ldc)];
    for (name, rows, cols, len, ld) in mats {
        // `minor` is the contiguous extent, `major` the number of strided lines.
        let (minor, major) = match layout {
            Layout::ColMajor => (rows, cols),
            Layout::RowMajor => (cols, rows),
        };
        assert!(ld >= minor.max(1), "bismuth::gemm: ld{name}={ld} < {}", minor.max(1));
        let need = if minor == 0 || major == 0 { Some(0) } else { ld.checked_mul(major - 1).and_then(|x| x.checked_add(minor)) };
        let need = need.unwrap_or_else(|| panic!("bismuth::gemm: ld{name}={ld} * {} + {minor} overflows usize", major - 1));
        // A and B are not read when k == 0 or the output is empty; C is not read when empty.
        let used = if name == "C" { m > 0 && n > 0 } else { m > 0 && n > 0 && k > 0 };
        assert!(!used || len >= need, "bismuth::gemm: {} has {} elements, needs {}", name, len, need);
    }
}
/// Drops grow-only thread-local and shared scratch buffers across caller and all pool workers; returns bytes released.
pub fn trim_scratch() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let freed = AtomicUsize::new(0);
    pool::for_each_worker(&|| {
        let b = blis::trim_local() + lu::trim_local() + level3::trim_local() + complex::trim_local() + cholesky::trim_local();
        freed.fetch_add(b, Relaxed);
    });
    freed.load(Relaxed) + blis::trim_shared() + cholesky::trim_shared()
}
