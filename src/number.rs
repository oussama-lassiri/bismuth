//! What the factorizations in double precision compute with: `f64`, or pairs for complex matrices.
use crate::loops::{add_scaled, sum, Scalar};
use crate::{CTranspose, Diag, Layout::ColMajor, Side::Left, Transpose, Uplo};

pub(crate) type Z = [f64; 2];

pub(crate) trait Number: Scalar {
    fn map(self, f: impl Fn(f64) -> f64) -> Self;
    fn size(self) -> f64 { let [a, b] = self.pair(); if b == 0.0 { a.abs() } else { a.hypot(b) } }
    /// Solves for columns with a triangle of `a`, or with its adjoint.
    #[allow(clippy::too_many_arguments)]
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[Self], lda: usize, b: &mut [Self], ldb: usize, columns: usize);
    /// Replaces the lower triangle of a positive definite `a` with its factor, or returns the first bad pivot.
    fn cholesky(n: usize, a: &mut [Self]) -> Result<(), usize>;
    /// `c = f op(a) b + g c`, where `op(a)`, `a` or its adjoint, is `m x k`.
    #[allow(clippy::too_many_arguments)]
    fn product(adjoint: bool, m: usize, n: usize, k: usize, f: f64, a: &[Self], lda: usize, b: &[Self], ldb: usize, g: f64, c: &mut [Self], ldc: usize);
}

impl Number for f64 {
    fn map(self, f: impl Fn(f64) -> f64) -> f64 { f(self) }
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[f64], lda: usize, b: &mut [f64], ldb: usize, columns: usize) {
        let trans = if adjoint { Transpose::Trans } else { Transpose::NoTrans };
        crate::trsm_f64(ColMajor, Left, uplo, trans, diag, n, columns, 1.0, a, lda, b, ldb);
    }
    fn cholesky(n: usize, a: &mut [f64]) -> Result<(), usize> { crate::potrf_f64(Uplo::Lower, n, a, n) }
    fn product(adjoint: bool, m: usize, n: usize, k: usize, f: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, g: f64, c: &mut [f64], ldc: usize) {
        let trans = if adjoint { Transpose::Trans } else { Transpose::NoTrans };
        crate::gemm_f64(ColMajor, trans, Transpose::NoTrans, m, n, k, f, a, lda, b, ldb, g, c, ldc);
    }
}
impl Number for Z {
    fn map(self, f: impl Fn(f64) -> f64) -> Z { [f(self[0]), f(self[1])] }
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[Z], lda: usize, b: &mut [Z], ldb: usize, columns: usize) {
        let trans = if adjoint { CTranspose::ConjTrans } else { CTranspose::NoTrans };
        crate::ztrsm(ColMajor, Left, uplo, trans, diag, n, columns, [1.0, 0.0], a, lda, b, ldb);
    }
    fn cholesky(n: usize, a: &mut [Z]) -> Result<(), usize> { crate::zpotrf(Uplo::Lower, n, a, n) }
    fn product(adjoint: bool, m: usize, n: usize, k: usize, f: f64, a: &[Z], lda: usize, b: &[Z], ldb: usize, g: f64, c: &mut [Z], ldc: usize) {
        let trans = if adjoint { CTranspose::ConjTrans } else { CTranspose::NoTrans };
        crate::zgemm(ColMajor, trans, CTranspose::NoTrans, m, n, k, [f, 0.0], a, lda, b, ldb, [g, 0.0], c, ldc);
    }
}

/// `start + Σ conj(x[i]) y[i]`
pub(crate) fn dot<W: Number>(start: W, x: &[W], y: &[W]) -> W {
    // SAFETY: both slices have this length.
    unsafe { sum(start, x.len().min(y.len()), (x.as_ptr(), 1), (y.as_ptr(), 1), |x, y| x.conj().mul(y)) }
}

/// `start - Σ conj(x[i]) y[i]`
pub(crate) fn less_dot<W: Number>(start: W, x: &[W], y: &[W]) -> W {
    // SAFETY: both slices have this length.
    unsafe { sum(start, x.len().min(y.len()), (x.as_ptr(), 1), (y.as_ptr(), 1), |x, y| x.conj().mul(y).neg()) }
}

/// `y += f x`
pub(crate) fn axpy<W: Number>(f: W, x: &[W], y: &mut [W]) {
    // SAFETY: both slices have this length.
    unsafe { add_scaled(x.len().min(y.len()), f, false, (x.as_ptr(), 1), (y.as_mut_ptr(), 1)) }
}

/// The length of `x`, also where the squares overflow or vanish. Infinite if any entry is, else NaN if any entry is NaN.
pub(crate) fn norm<W: Number>(x: &[W]) -> f64 {
    // SAFETY: the pointers are to the elements of x.
    let squares = unsafe { sum(0.0, x.len(), (x.as_ptr(), 1), (x.as_ptr(), 1), |v, _| { let [a, b] = v.pair(); a * a + b * b }) };
    if (1e-270..=f64::MAX).contains(&squares) { return squares.sqrt() }
    let peak = largest(x);
    if peak == f64::INFINITY { return peak }
    if squares.is_nan() { return f64::NAN } // only a NaN in x makes one here
    if peak == 0.0 { return 0.0 }
    peak * x.iter().map(|v| { let [a, b] = v.pair(); (a / peak).powi(2) + (b / peak).powi(2) }).sum::<f64>().sqrt()
}

/// The largest absolute value of a real or imaginary part. Leaves out NaN.
pub(crate) fn largest<W: Number>(x: &[W]) -> f64 {
    x.iter().fold(0.0, |m: f64, v| { let [a, b] = v.pair(); m.max(a.abs()).max(b.abs()) })
}

/// Columns `i < j` of a matrix with `m` rows.
pub(crate) fn columns<W>(a: &mut [W], m: usize, i: usize, j: usize) -> (&mut [W], &mut [W]) {
    let (left, right) = a.split_at_mut(j * m);
    (&mut left[i * m..][..m], &mut right[..m])
}

/// Rotates two columns: `x = c x - conj(s) y` and `y = s x + c y`.
pub(crate) fn rotate<W: Number>(x: &mut [W], y: &mut [W], c: f64, s: W) {
    #[inline(always)]
    fn run<W: Number>(x: &mut [W], y: &mut [W], c: f64, s: W) {
        for (x, y) in x.iter_mut().zip(y) {
            let (a, b) = (*x, *y);
            *x = a.map(|v| c * v).add(s.conj().mul(b).neg());
            *y = b.map(|v| c * v).add(s.mul(a));
        }
    }
    // SAFETY: the macro checks for AVX2.
    unsafe { fastest!(run(x, y, c, s)) }
}

#[test]
fn norms_of_numbers_that_are_not_finite() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for x in [vec![nan], vec![0., nan], vec![nan, 0.], vec![3., nan, 4.], vec![1e-300, nan], vec![f64::MAX, f64::MAX, nan]] {
        for size in [x.len(), 40] { // short, and long enough for the vector loop
            let mut x = x.clone();
            x.resize(size, 0.);
            assert!(norm(&x).is_nan() && norm(&x.iter().map(|&v| [0., v]).collect::<Vec<_>>()).is_nan(), "{x:?}");
            for bad in [inf, -inf] {
                x[size - 1] = bad;
                assert_eq!((norm(&x), norm(&x.iter().map(|&v| [v, 0.]).collect::<Vec<_>>())), (inf, inf), "{x:?}");
            }
        }
    }
    assert_eq!((norm::<f64>(&[]), norm(&[0., -0.]), norm(&[3., 4.])), (0., 0., 5.));
    for unit in [1e-320, 1e-200, 1e200, 3e307] { assert!((norm(&[3. * unit, 4. * unit]) / (5. * unit) - 1.).abs() < 1e-3) }
}
