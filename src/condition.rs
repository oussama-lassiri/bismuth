//! Reciprocal condition numbers from existing LU or Cholesky factors.
//! The norm of the inverse is exact for small matrices. For larger ones it is Higham's estimate, as in LAPACK, which takes
//! a few solves, never exceeds the norm and is rarely below a third of it.

use crate::{CTranspose, Diag, Layout::ColMajor, Side::Left, Transpose, Uplo};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConditionNorm { One, Infinity }

#[derive(Clone, Copy)]
enum Factor { Lu(ConditionNorm), Cholesky(Uplo) }

/// What to compute with: `f64`, or pairs for complex matrices.
trait Number: Copy + PartialEq {
    fn new(real: f64) -> Self;
    fn map(self, f: impl Fn(f64) -> f64) -> Self;
    fn size(self) -> f64;
    /// Solves for columns of length `n` with a triangle of `a`, or with its adjoint.
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[Self], b: &mut [Self]);
}
type Z = [f64; 2];
impl Number for f64 {
    fn new(real: f64) -> f64 { real }
    fn map(self, f: impl Fn(f64) -> f64) -> f64 { f(self) }
    fn size(self) -> f64 { self.abs() }
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[f64], b: &mut [f64]) {
        let trans = if adjoint { Transpose::Trans } else { Transpose::NoTrans };
        crate::trsm_f64(ColMajor, Left, uplo, trans, diag, n, b.len() / n, 1.0, a, n, b, n);
    }
}
impl Number for Z {
    fn new(real: f64) -> Z { [real, 0.0] }
    fn map(self, f: impl Fn(f64) -> f64) -> Z { [f(self[0]), f(self[1])] }
    fn size(self) -> f64 { self[0].hypot(self[1]) }
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[Z], b: &mut [Z]) {
        let trans = if adjoint { CTranspose::ConjTrans } else { CTranspose::NoTrans };
        crate::ztrsm(ColMajor, Left, uplo, trans, diag, n, b.len() / n, [1.0, 0.0], a, n, b, n);
    }
}

fn rescale_tiny<W: Number>(kind: Factor, n: usize, factor: &mut [W], anorm: f64) -> f64 {
    if anorm >= 2f64.powi(-510) { return anorm }
    let lu = matches!(kind, Factor::Lu(_));
    let multiplier = 2f64.powi(if lu { 768 } else { 384 });
    if factor.iter().any(|x| x.size() > f64::MAX / multiplier) { return anorm }
    for (j, col) in factor.chunks_exact_mut(n).enumerate() {
        // Scaling A scales U but not the unit lower triangular L. For
        // Cholesky, scaling the entire factor scales A by the square.
        for x in if lu { &mut col[..=j] } else { col } { *x = x.map(|v| v * multiplier); }
    }
    anorm * 2f64.powi(768)
}

fn condition<T: Copy, W: Number>(kind: Factor, n: usize, a: &[T], lda: usize, anorm: f64, get: fn(T) -> W) -> f64 {
    assert!(lda >= n.max(1));
    if n == 0 { return 1.0 }
    assert!(lda.checked_mul(n - 1).and_then(|v| v.checked_add(n)).is_some_and(|v| v <= a.len()));
    if anorm.is_nan() || anorm < 0.0 { return f64::NAN }
    if anorm == 0.0 || anorm.is_infinite() { return 0.0 }

    let zero = W::new(0.0);
    let mut factor = vec![zero; n * n];
    for j in 0..n {
        let rows = match kind {
            Factor::Lu(_) => 0..n,
            Factor::Cholesky(Uplo::Lower) => j..n,
            Factor::Cholesky(Uplo::Upper) => 0..j + 1,
        };
        for i in rows {
            let item = get(a[i + j * lda]);
            // The product is NaN for infinity and NaN, and does not overflow.
            if item.map(|v| v * 0.0).size() != 0.0 { return f64::NAN }
            factor[i + j * n] = item;
        }
    }
    if (0..n).any(|j| factor[j * (n + 1)] == zero) { return 0.0 }

    // Keep the relative identity scale small enough for a subnormal rcond,
    // but normalize a tiny A first so the identity itself retains precision.
    let anorm = rescale_tiny(kind, n, &mut factor, anorm);
    let seed = (anorm * 2f64.powi(-512)).max(f64::from_bits(1));
    // Applies the inverse or its adjoint, and returns the largest column sum. Right multiplication by the original LU
    // pivot permutation only permutes columns of the inverse and therefore preserves both supported norms. The infinity
    // norm is the one-norm of the adjoint.
    let solve = |adjoint: bool, b: &mut [W]| {
        let steps = match kind {
            Factor::Lu(norm) if adjoint == (norm == ConditionNorm::Infinity) => [(Uplo::Lower, false, Diag::Unit), (Uplo::Upper, false, Diag::NonUnit)],
            Factor::Lu(_) => [(Uplo::Upper, true, Diag::NonUnit), (Uplo::Lower, true, Diag::Unit)],
            Factor::Cholesky(uplo) => [uplo == Uplo::Upper, uplo == Uplo::Lower].map(|adjoint| (uplo, adjoint, Diag::NonUnit)),
        };
        for (uplo, adjoint, diag) in steps { W::solve(uplo, adjoint, diag, n, &factor, b) }
        b.chunks_exact(n).map(|b| b.iter().map(|x| x.size()).sum()).fold(0.0, |m: f64, sum: f64| if sum > m || sum.is_nan() { sum } else { m })
    };
    let inverse = if n <= 16 {
        let mut b = vec![zero; n * n];
        for b in b.iter_mut().step_by(n + 1) { *b = W::new(seed) }
        solve(false, &mut b)
    } else { estimate(n, seed, solve) };
    // Factors were finite; a nonfinite solve signals insufficient
    // representable range, never a reliable positive reciprocal.
    if inverse == 0.0 || !inverse.is_finite() { 0.0 } else { (seed / anorm) / inverse }
}

/// Estimates the one-norm of `B` from products: `apply(adjoint, x)` replaces `x` by `B x` or `Bᴴ x` and returns the sum
/// of its sizes. Vectors are made of numbers of the size `seed`. The steps are those of LAPACK's `lacn2`.
fn estimate<W: Number>(n: usize, seed: f64, apply: impl Fn(bool, &mut [W]) -> f64) -> f64 {
    let (mut x, mut best, mut last) = (vec![W::new(seed / n as f64); n], 0.0, n);
    for _ in 0..5 {
        let sum = apply(false, &mut x);
        if !(sum > best) { if sum.is_nan() { best = sum } break }
        best = sum;
        for x in &mut x { let s = x.size(); *x = if s > 0.0 { x.map(|v| v / s * seed) } else { W::new(seed) } }
        if !apply(true, &mut x).is_finite() { return f64::INFINITY }
        let next = (0..n).fold(0, |m, i| if x[i].size() > x[m].size() { i } else { m });
        if last < n && x[next].size() <= x[last].size() { break }
        last = next;
        x.fill(W::new(0.0));
        x[next] = W::new(seed);
    }
    // A vector that catches matrices on which cancellation fools the search.
    for (i, x) in x.iter_mut().enumerate() { *x = W::new(seed * (1.0 + i as f64 / (n - 1) as f64) * if i % 2 == 0 { 1.0 } else { -1.0 }) }
    let sum = 2.0 / 3.0 * (apply(false, &mut x) / n as f64);
    if sum > best || sum.is_nan() { sum } else { best }
}

macro_rules! condition_api {
    ($ge:ident, $po:ident, $t:ty, $r:ty, $get:expr) => {
        /// Returns 1/(norm(A) * norm(inv(A))) from packed LU factors. Beyond 16 rows the norm of the inverse is estimated.
        pub fn $ge(norm: ConditionNorm, n: usize, a: &[$t], lda: usize, anorm: $r) -> $r {
            condition(Factor::Lu(norm), n, a, lda, f64::from(anorm), $get) as $r
        }

        /// Returns the reciprocal one-norm condition number from a Cholesky factor.
        pub fn $po(uplo: Uplo, n: usize, a: &[$t], lda: usize, anorm: $r) -> $r {
            condition(Factor::Cholesky(uplo), n, a, lda, f64::from(anorm), $get) as $r
        }
    };
}

condition_api!(sgecon, spocon, f32, f32, f64::from);
condition_api!(dgecon, dpocon, f64, f64, |x| x);
condition_api!(cgecon, cpocon, [f32; 2], f32, |x| x.map(f64::from));
condition_api!(zgecon, zpocon, Z, f64, |x| x);

#[test]
fn tiny_lu_norm_preserves_unit_triangular_solve() {
    let norm = ConditionNorm::One;
    let scale = 2f64.powi(-970);
    let real_lu = [scale, 0.5, 0., scale];
    let complex_lu = [[scale, 0.], [0., 0.5], [0.; 2], [scale, 0.]];
    let expected = 4. / 9.;
    assert!((dgecon(norm, 2, &real_lu, 2, 1.5 * scale) - expected).abs() < 1e-14);
    assert!((zgecon(norm, 2, &complex_lu, 2, 1.5 * scale) - expected).abs() < 1e-14);

    // Off-diagonal growth can produce a subnormal rcond even when A is tiny.
    let small = f64::from_bits(1);
    let upper = 2f64.powi(-550);
    assert_eq!(dgecon(norm, 2, &[small, 0., upper, small], 2, upper), f64::from_bits(1 << 26));
}
