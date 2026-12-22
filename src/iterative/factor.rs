//! Complex factors for up to eight vectors at once, applied to interleaved numbers.
use super::Line;
use core::array::from_fn;
/// One complex number per vector, spread over a line: real part and imaginary part at every position.
pub(super) type Factor = (Line, Line);

/// `a * x` position by position, with the sign of the cross term already in `a` (see [`ready`]).
#[inline(always)]
pub(super) fn mul<T: Copy + Into<f64>, const C: bool>(a: &Factor, x: &[T; 8], j: usize) -> f64 {
    if C { a.0[j] * x[j].into() + a.1[j] * x[j ^ 1].into() } else { a.0[j] * x[j].into() }
}
/// Real positions (even) take the imaginary product with a minus sign.
pub(super) fn ready(a: Factor) -> Factor { (a.0, from_fn(|j| if j % 2 == 0 { -a.1[j] } else { a.1[j] })) }
pub(super) fn times(a: Factor, b: Factor) -> Factor {
    (from_fn(|j| a.0[j] * b.0[j] - a.1[j] * b.1[j]), from_fn(|j| a.0[j] * b.1[j] + a.1[j] * b.0[j]))
}
pub(super) fn over(a: Factor, b: Factor) -> Factor {
    let d: Line = from_fn(|j| b.0[j] * b.0[j] + b.1[j] * b.1[j]);
    times(a, (from_fn(|j| b.0[j] / d[j]), from_fn(|j| -b.1[j] / d[j])))
}
/// Keeps finite factors of the vectors in `on` and clears the rest, which freezes those vectors.
pub(super) fn only(a: Factor, on: &mut [bool; 8]) -> Factor {
    for j in 0..8 { on[j] &= a.0[j].is_finite() && a.1[j].is_finite() }
    (from_fn(|j| if on[j] { a.0[j] } else { 0.0 }), from_fn(|j| if on[j] { a.1[j] } else { 0.0 }))
}
/// Adds `conj(x) y` to `s`.
#[inline(always)]
pub(super) fn add<T: Copy + Into<f64>, const C: bool>(s: &mut Factor, x: &[T; 8], y: &[T; 8]) {
    for j in 0..8 { s.0[j] += x[j].into() * y[j].into(); if C { s.1[j] += SIGN[j] * x[j].into() * y[j ^ 1].into() } }
}
const SIGN: Line = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
