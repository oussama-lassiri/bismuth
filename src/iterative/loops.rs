//! The vector loops behind the iterative solvers. All slices are whole lines; `T` is f64 or f32, sums are f64.
use super::factor::{add, mul, Factor};
use super::Line;
use core::array::from_fn;

/// Row factors of line `i` for vectors `W` numbers wide. `W` = 0 stands for no factors.
#[inline(always)]
fn factors<const W: usize>(d: &[f64], i: usize) -> Line {
    if W == 0 { return [1.0; 8] }
    let (w, first) = (W.max(1), i * 8 / W.max(1));
    let d = &d[first..first + 8 / w];
    from_fn(|j| d[j / w])
}

wide! {
/// `r = b - r`; returns `|r|^2`.
pub(super) fn subtract [] [] (b: &[f64], r: &mut [f64]) -> Line {
    let mut s = [0.0; 8];
    for (r, b) in r.as_chunks_mut::<8>().0.iter_mut().zip(b.as_chunks::<8>().0) {
        for j in 0..8 { r[j] = b[j] - r[j]; s[j] += r[j] * r[j] }
    }
    s
} }

wide! {
/// `<x, y>` of real vectors.
pub(super) fn dot [T: Copy + Into<f64>] [T] (x: &[T], y: &[T]) -> Line {
    let mut s = [0.0; 8];
    for (x, y) in x.as_chunks::<8>().0.iter().zip(y.as_chunks::<8>().0) { for j in 0..8 { s[j] += x[j].into() * y[j].into() } }
    s
} }

wide! {
/// Conjugate gradients: `r -= alpha q`; returns `|r|^2` and `<r, D r>`.
pub(super) fn descend [T: Copy + Into<f64>, F: Fn(f64) -> T, const W: usize] [T, F, W]
    (cast: F, d: &[f64], alpha: &Line, q: &[T], r: &mut [T]) -> (Line, Line) {
    let (mut rr, mut rz) = ([0.0; 8], [0.0; 8]);
    for (i, (r, q)) in r.as_chunks_mut::<8>().0.iter_mut().zip(q.as_chunks::<8>().0).enumerate() {
        let f = factors::<W>(d, i);
        for j in 0..8 {
            let v = r[j].into() - alpha[j] * q[j].into();
            r[j] = cast(v);
            rr[j] += v * v;
            rz[j] += f[j] * v * v;
        }
    }
    (rr, rz)
} }

wide! {
/// Conjugate gradients: `x += alpha p`, then `p = D r + beta p`. One pass, because both read the old `p`.
pub(super) fn advance [T: Copy + Into<f64>, F: Fn(f64) -> T, const W: usize] [T, F, W]
    (cast: F, d: &[f64], alpha: &Line, beta: &Line, r: &[T], x: &mut [T], p: &mut [T]) {
    for (i, ((x, p), r)) in x.as_chunks_mut::<8>().0.iter_mut().zip(p.as_chunks_mut::<8>().0).zip(r.as_chunks::<8>().0).enumerate() {
        let f = factors::<W>(d, i);
        for j in 0..8 {
            let old: f64 = p[j].into();
            x[j] = cast(x[j].into() + alpha[j] * old);
            p[j] = cast(f[j] * r[j].into() + beta[j] * old);
        }
    }
} }

wide! {
/// `x += alpha p`.
pub(super) fn shift [T: Copy + Into<f64>, F: Fn(f64) -> T] [T, F] (cast: F, alpha: &Line, p: &[T], x: &mut [T]) {
    for (x, p) in x.as_chunks_mut::<8>().0.iter_mut().zip(p.as_chunks::<8>().0) {
        for j in 0..8 { x[j] = cast(x[j].into() + alpha[j] * p[j].into()) }
    }
} }

wide! {
/// `<x, y>` and `|z|^2`.
pub(super) fn measure [T: Copy + Into<f64>, const C: bool] [T, C] (x: &[T], y: &[T], z: &[T]) -> (Factor, Line) {
    let (mut s, mut zz) = (([0.0; 8], [0.0; 8]), [0.0; 8]);
    for ((x, y), z) in x.as_chunks::<8>().0.iter().zip(y.as_chunks::<8>().0).zip(z.as_chunks::<8>().0) {
        add::<T, C>(&mut s, x, y);
        for j in 0..8 { zz[j] += z[j].into() * z[j].into() }
    }
    (s, zz)
} }

wide! {
/// BiCGStab, first half step: `r -= alpha v`.
pub(super) fn half [T: Copy + Into<f64>, F: Fn(f64) -> T, const C: bool] [T, F, C] (cast: F, al: &Factor, v: &[T], r: &mut [T]) {
    for (r, v) in r.as_chunks_mut::<8>().0.iter_mut().zip(v.as_chunks::<8>().0) {
        for j in 0..8 { r[j] = cast(r[j].into() - mul::<T, C>(al, v, j)) }
    }
} }

wide! {
/// BiCGStab, second half step: `x += alpha p + omega r`, `r -= omega t`; returns `<h, r>` and `|r|^2`.
pub(super) fn finish [T: Copy + Into<f64>, F: Fn(f64) -> T, const C: bool] [T, F, C]
    (cast: F, al: &Factor, om: &Factor, given: [&[T]; 3], x: &mut [T], r: &mut [T]) -> (Factor, Line) {
    let (mut s, mut rr) = (([0.0; 8], [0.0; 8]), [0.0; 8]);
    let [p, t, h] = given.map(|v| v.as_chunks::<8>().0);
    for ((x, r), ((p, t), h)) in x.as_chunks_mut::<8>().0.iter_mut().zip(r.as_chunks_mut::<8>().0).zip(p.iter().zip(t).zip(h)) {
        for j in 0..8 { x[j] = cast(x[j].into() + mul::<T, C>(al, p, j) + mul::<T, C>(om, r, j)) }
        for j in 0..8 { r[j] = cast(r[j].into() - mul::<T, C>(om, t, j)) }
        add::<T, C>(&mut s, h, r);
        for j in 0..8 { rr[j] += r[j].into() * r[j].into() }
    }
    (s, rr)
} }

wide! {
/// BiCGStab, new direction: `p = r + beta (p - omega v)`.
pub(super) fn turn [T: Copy + Into<f64>, F: Fn(f64) -> T, const C: bool] [T, F, C]
    (cast: F, be: &Factor, om: &Factor, r: &[T], v: &[T], p: &mut [T]) {
    for ((p, r), v) in p.as_chunks_mut::<8>().0.iter_mut().zip(r.as_chunks::<8>().0).zip(v.as_chunks::<8>().0) {
        let old: Line = from_fn(|j| p[j].into() - mul::<T, C>(om, v, j));
        for j in 0..8 { p[j] = cast(r[j].into() + mul::<f64, C>(be, &old, j)) }
    }
} }
