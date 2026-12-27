//! Reciprocal condition numbers from existing LU or Cholesky factors.
//! The norm of the inverse is exact for small matrices. For larger ones it is Higham's estimate, as in LAPACK, which takes
//! a few solves, never exceeds the norm and is rarely below a third of it.

use crate::number::{Number, Z};
use crate::{Diag, Uplo};
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConditionNorm { One, Infinity }

#[derive(Clone, Copy)]
enum Factor { Lu(ConditionNorm), Cholesky(Uplo) }

/// The rows of column `j` which hold the factor. The rest belongs to the caller and may hold anything.
fn live(kind: Factor, n: usize, j: usize) -> std::ops::Range<usize> {
    match kind { Factor::Lu(_) => 0..n, Factor::Cholesky(Uplo::Lower) => j..n, Factor::Cholesky(Uplo::Upper) => 0..j + 1 }
}

/// A copy of the factor with leading dimension `n` and zeros outside it.
fn pack<T: Copy, W: Number>(kind: Factor, n: usize, a: &[T], lda: usize, get: impl Fn(T) -> W) -> Vec<W> {
    let mut copy = vec![W::default(); n * n];
    for j in 0..n { for i in live(kind, n, j) { copy[i + j * n] = get(a[i + j * lda]) } }
    copy
}

fn rescale_tiny<W: Number>(kind: Factor, n: usize, factor: &mut Cow<[W]>, lda: &mut usize, anorm: f64) -> f64 {
    if anorm >= 2f64.powi(-510) { return anorm }
    let lu = matches!(kind, Factor::Lu(_));
    let multiplier = 2f64.powi(if lu { 768 } else { 384 });
    if (0..n).any(|j| factor[j * *lda..][live(kind, n, j)].iter().any(|x| x.size() > f64::MAX / multiplier)) { return anorm }
    // The caller's factor is not written to.
    if let Cow::Borrowed(a) = *factor { (*factor, *lda) = (pack(kind, n, a, *lda, |x| x).into(), n) }
    for (j, col) in factor.to_mut().chunks_exact_mut(n).enumerate() {
        // Scaling A scales U but not the unit lower triangular L. For
        // Cholesky, scaling the entire factor scales A by the square.
        for x in if lu { &mut col[..=j] } else { col } { *x = x.map(|v| v * multiplier); }
    }
    anorm * 2f64.powi(768)
}

/// `same` passes a factor of the working type through, to be read where it is. Other types are widened into a copy.
fn condition<T: Copy, W: Number>(kind: Factor, n: usize, a: &[T], lda: usize, anorm: f64, get: fn(T) -> W,
    same: fn(&[T]) -> Option<&[W]>) -> f64 {
    assert!(lda >= n.max(1));
    if anorm.is_nan() || anorm < 0.0 { return f64::NAN }
    if n == 0 { return 1.0 }
    assert!(lda.checked_mul(n - 1).and_then(|v| v.checked_add(n)).is_some_and(|v| v <= a.len()));
    if anorm == 0.0 || anorm.is_infinite() { return 0.0 }

    let zero = W::default();
    let (mut factor, mut lda) = match same(a) {
        Some(a) => (Cow::Borrowed(a), lda),
        None => (Cow::Owned(pack(kind, n, a, lda, get)), n),
    };
    // The product is NaN for infinity and NaN, and does not overflow.
    if (0..n).any(|j| factor[j * lda..][live(kind, n, j)].iter().any(|x| x.map(|v| v * 0.0).size() != 0.0)) { return f64::NAN }
    if (0..n).any(|j| factor[j * (lda + 1)] == zero) { return 0.0 }

    // Keep the relative identity scale small enough for a subnormal rcond,
    // but normalize a tiny A first so the identity itself retains precision.
    let anorm = rescale_tiny(kind, n, &mut factor, &mut lda, anorm);
    // A power of two adds no rounding, which would decide between equal columns in `estimate`.
    let power = anorm.log2().floor() as i32 - 512;
    // Applies the inverse or its adjoint, and returns the largest column sum. Right multiplication by the original LU
    // pivot permutation only permutes columns of the inverse and therefore preserves both supported norms. The infinity
    // norm is the one-norm of the adjoint.
    let solve = |adjoint: bool, b: &mut [W]| {
        let steps = match kind {
            Factor::Lu(norm) if adjoint == (norm == ConditionNorm::Infinity) => [(Uplo::Lower, false, Diag::Unit), (Uplo::Upper, false, Diag::NonUnit)],
            Factor::Lu(_) => [(Uplo::Upper, true, Diag::NonUnit), (Uplo::Lower, true, Diag::Unit)],
            Factor::Cholesky(uplo) => [uplo == Uplo::Upper, uplo == Uplo::Lower].map(|adjoint| (uplo, adjoint, Diag::NonUnit)),
        };
        for (uplo, adjoint, diag) in steps { W::solve(uplo, adjoint, diag, n, &factor, lda, b, n, b.len() / n) }
        b.chunks_exact(n).map(|b| b.iter().map(|x| x.size()).sum()).fold(0.0, |m: f64, sum: f64| if sum > m || sum.is_nan() { sum } else { m })
    };
    // Factors were finite; a nonfinite solve signals insufficient representable range, never a reliable positive
    // reciprocal. What overflows on the way to a small inverse may not do so from a smaller identity.
    [0, 256, 512, 640, 768, 1024].iter().find_map(|less| {
        let seed = 2f64.powi(power - less).max(f64::from_bits(1));
        let inverse = if n <= 16 {
            let mut b = vec![zero; n * n];
            for b in b.iter_mut().step_by(n + 1) { *b = W::new([seed, 0.0]) }
            solve(false, &mut b)
        } else { estimate(n, seed, solve) };
        // Numbers below one divide first, so that no quotient on the way is smaller than the result.
        let unit = 2f64.powi(anorm.min(1.0).log2().floor() as i32).max(f64::from_bits(1));
        (inverse != 0.0 && inverse.is_finite()).then(|| seed / unit / inverse / (anorm / unit))
    }).unwrap_or(0.0)
}

/// Estimates the one-norm of `B` from products: `apply(adjoint, x)` replaces `x` by `B x` or `Bᴴ x` and returns the sum
/// of its sizes. Vectors are made of numbers of the size `seed`. The steps are those of LAPACK's `lacn2`.
fn estimate<W: Number>(n: usize, seed: f64, apply: impl Fn(bool, &mut [W]) -> f64) -> f64 {
    let (mut x, mut best, mut last) = (vec![W::new([seed / n as f64, 0.0]); n], 0.0, n);
    for _ in 0..5 {
        let sum = apply(false, &mut x);
        if !(sum > best) { if sum.is_nan() { best = sum } break }
        best = sum;
        for x in &mut x { let s = x.size(); *x = if s > 0.0 { x.map(|v| v / s * seed) } else { W::new([seed, 0.0]) } }
        if !apply(true, &mut x).is_finite() { return f64::INFINITY }
        let next = (0..n).fold(0, |m, i| if x[i].size() > x[m].size() { i } else { m });
        if last < n && x[next].size() <= x[last].size() { break }
        last = next;
        x.fill(W::default());
        x[next] = W::new([seed, 0.0]);
    }
    // A vector that catches matrices on which cancellation fools the search.
    for (i, x) in x.iter_mut().enumerate() { *x = W::new([seed * (1.0 + i as f64 / (n - 1) as f64) * if i % 2 == 0 { 1.0 } else { -1.0 }, 0.0]) }
    let sum = 2.0 / 3.0 * (apply(false, &mut x) / n as f64);
    if sum > best || sum.is_nan() { sum } else { best }
}

macro_rules! condition_api {
    ($ge:ident, $po:ident, $t:ty, $r:ty, $get:expr, $same:expr) => {
        /// Returns 1/(norm(A) * norm(inv(A))) from packed LU factors. Beyond 16 rows the norm of the inverse is estimated.
        pub fn $ge(norm: ConditionNorm, n: usize, a: &[$t], lda: usize, anorm: $r) -> $r {
            condition(Factor::Lu(norm), n, a, lda, f64::from(anorm), $get, $same) as $r
        }

        /// Returns the reciprocal one-norm condition number from a Cholesky factor.
        pub fn $po(uplo: Uplo, n: usize, a: &[$t], lda: usize, anorm: $r) -> $r {
            condition(Factor::Cholesky(uplo), n, a, lda, f64::from(anorm), $get, $same) as $r
        }
    };
}

condition_api!(sgecon, spocon, f32, f32, f64::from, |_| None);
condition_api!(dgecon, dpocon, f64, f64, |x| x, |a| Some(a));
condition_api!(cgecon, cpocon, [f32; 2], f32, |x| x.map(f64::from), |_| None);
condition_api!(zgecon, zpocon, Z, f64, |x| x, |a| Some(a));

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

/// Two columns of the inverse look alike to the search. Rounding must not make it take the wrong one.
#[test]
fn equal_columns_do_not_mislead_the_estimate() {
    let mut u: Vec<f64> = (0..17 * 17).map(|i| if i % 18 == 0 { 1. } else { 0. }).collect();
    for (j, column) in [[3., 0., 0., 0.], [2., 4., 0., 0.], [0., 3., 3., 0.], [2., 3., 1., 1.]].iter().enumerate() {
        u[17 * j..17 * j + 4].copy_from_slice(column);
    }
    assert!((dgecon(ConditionNorm::One, 17, &u, 17, 7.) - 6. / 91.).abs() < 1e-15);
}

/// The largest entries of the factor would overflow on the way to a small inverse.
#[test]
fn large_factors_do_not_hide_a_small_inverse() {
    for (corner, last) in [(1e100, 1e300), (1e300, 1e100)] {
        for n in [2, 17] {
            let mut u = vec![0.; n * n];
            for j in 0..n { u[j * (n + 1)] = 1e300 }
            (u[0], u[n], u[n + 1]) = (corner, 1e300, last);
            for norm in [ConditionNorm::One, ConditionNorm::Infinity] {
                let anorm = if (norm == ConditionNorm::One) == (corner == 1e100) { 2e300 } else { 1e300 };
                let got = dgecon(norm, n, &u, n, anorm);
                assert!((got / 5e-201 - 1.).abs() < 1e-14, "{n} {corner} {got}");
            }
        }
    }
    // The reciprocal of the inverse alone is out of range in the second matrix.
    let tiny = [-750, -300, -900].map(|e| 2f64.powi(e));
    for (first, corner, last, want) in [(0.001, 1e307, 1e307, 5e-311), (tiny[0], tiny[1], tiny[0], tiny[2])] {
        for n in [2, 17] {
            let mut u = vec![0.; n * n];
            for j in 2..n { u[j * (n + 1)] = corner }
            (u[0], u[n], u[n + 1]) = (first, corner, last);
            let got = dgecon(ConditionNorm::Infinity, n, &u, n, corner);
            assert!((got / want - 1.).abs() < 1e-12, "{n} {got:e}");
        }
    }
}

/// Padding and the other triangle of a Cholesky factor are the caller's, also where the factor is read in place.
#[test]
fn only_the_factor_is_read() {
    for (n, junk, d, anorm) in [(3, f64::NAN, 2., 8.), (17, 1e308, 2f64.powi(-485), 2f64.powi(-968))] {
        for uplo in [Uplo::Lower, Uplo::Upper] {
            let (mut clean, mut a) = (vec![0.; n * n], vec![junk; (n + 2) * n]);
            for j in 0..n {
                for i in live(Factor::Cholesky(uplo), n, j) {
                    clean[i + j * n] = if i == j { d } else { d / 3. };
                    a[i + j * (n + 2)] = clean[i + j * n];
                }
            }
            assert_eq!(dpocon(uplo, n, &a, n + 2, anorm).to_bits(), dpocon(uplo, n, &clean, n, anorm).to_bits());
            a[n + 3] = 0.;
            assert_eq!(dpocon(uplo, n, &a, n + 2, anorm), 0.0);
        }
    }
}

#[test]
fn an_impossible_norm_is_reported_for_any_order() {
    for n in [0, 1] { for bad in [f64::NAN, -1.] {
        assert!(dgecon(ConditionNorm::One, n, &[1.][..n], 1, bad).is_nan() && dpocon(Uplo::Lower, n, &[1.][..n], 1, bad).is_nan());
    } }
    assert_eq!(dgecon(ConditionNorm::One, 0, &[], 1, 0.), 1.);
}
