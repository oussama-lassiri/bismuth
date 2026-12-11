//! Mixed-precision iterative refinement with a verified residual: LU in f32, residuals `B - A X` in f64 with
//! [`crate::gemm_f64`] on the original `A` and `B`, and an f64 LU fallback whenever the f32 route cannot verify.
use crate::{gemm_f64, getrf_f32, getrf_f64, getrs_f32, getrs_f64, Layout::ColMajor, Transpose::NoTrans};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;
const TARGET: f64 = 1e-14; // refinement stops here; a residual up to 1e-13 sqrt(n) is still accepted as verified
const CORRECTIONS: usize = 5; // after the initial solve
/// Solves `A X = B` (`A` column-major `n x n`, `B` column-major `n x nrhs`, both packed). Returns `X`, the achieved
/// relative residual `||B - A X||_inf / (||A||_inf ||X||_inf + ||B||_inf)` and whether the f64 fallback was used.
/// `Err(j)`: `A` is singular in f64 (`U[j][j]` exactly zero, 0-based). `Err(n)`: non-finite input, or no answer
/// whose residual verifies. Panics when `a` or `b` is shorter than packed, or the sizes overflow `usize`.
pub fn solve_f64_ir(n: usize, nrhs: usize, a: &[f64], b: &[f64]) -> Result<(Vec<f64>, f64, bool), usize> {
    solve(n,nrhs,a,b,false)
}
fn solve(n: usize, nrhs: usize, a: &[f64], b: &[f64], inverse: bool) -> Result<(Vec<f64>, f64, bool), usize> {
    let nn = n.checked_mul(n).expect("bismuth::solve_f64_ir: n * n overflows usize");
    let nb = n.checked_mul(nrhs).expect("bismuth::solve_f64_ir: n * nrhs overflows usize");
    assert!(a.len() >= nn, "bismuth::solve_f64_ir: a has {} elements, needs {nn}", a.len());
    assert!(b.len() >= nb, "bismuth::solve_f64_ir: b has {} elements, needs {nb}", b.len());
    let (a, b) = (&a[..nn], &b[..nb]);
    if nb == 0 { return Ok((Vec::new(), 0.0, false)) }
    let (na, nbn) = (ninf(a, n, n), ninf(b, n, nrhs)); // NaN for a non-finite entry or overflow
    if !na.is_finite() || !nbn.is_finite() { return Err(n) }
    let mut x = vec![0.0; nb];
    let mut a32 = vec![0.0f32; nn];
    let mut ipiv = vec![0; n];
    if down(a, 1.0, &mut a32) && getrf_f32(n, n, &mut a32, n, &mut ipiv).is_ok() {
        let solve = |r: &mut [f64]| { // r <- A^-1 r through the f32 factors, r scaled to max |r| = 1 (no under/overflow)
            let s = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let mut r32 = vec![0.0f32; r.len()];
            if !(s > 0.0 && s.is_finite()) || !down(r, 1.0 / s, &mut r32) { return false }
            getrs_f32(NoTrans, n, nrhs, &a32, n, &ipiv, &mut r32, n);
            r.iter_mut().zip(&r32).for_each(|(r, &d)| *r = d as f64 * s);
            r.iter().all(|v| v.is_finite())
        };
        if let Some(res) = refine(n, nrhs, a, b, na, nbn, &mut x, inverse, &solve) { return Ok((x, res, false)) }
    }
    let mut lu = a.to_vec(); // fallback: f64 LU; its singular pivot is the real one
    getrf_f64(n, n, &mut lu, n, &mut ipiv)?;
    x.fill(0.0);
    let solve = |r: &mut [f64]| { getrs_f64(NoTrans, n, nrhs, &lu, n, &ipiv, r, n); r.iter().all(|v| v.is_finite()) };
    refine(n, nrhs, a, b, na, nbn, &mut x, inverse, &solve).map(|res| (x, res, true)).ok_or(n)
}
/// Requires the unscaled infinity norm of the inverse residual to be below one as well.
/// Inverts the packed column-major `n x n` matrix `A`: [`solve_f64_ir`] with `B = I`; same results and errors.
pub fn invert_f64_ir(n: usize, a: &[f64]) -> Result<(Vec<f64>, f64, bool), usize> {
    let nn = n.checked_mul(n).expect("bismuth::invert_f64_ir: n * n overflows usize");
    let mut eye = vec![0.0; nn];
    (0..n).for_each(|i| eye[i * n + i] = 1.0);
    solve(n, n, a, &eye, true)
}
/// From `x = 0`: one initial solve plus up to [`CORRECTIONS`], each a `solve` of the f64 residual. Keeps the best
/// iterate; stops at [`TARGET`], on a non-finite value, a zero denominator, or stagnation (residual not halved).
/// Returns the verified residual of the `x` it leaves, or `None` when that residual exceeds `1e-13 sqrt(n)`.
#[allow(clippy::too_many_arguments)]
fn refine(n: usize, nrhs: usize, a: &[f64], b: &[f64], na: f64, nb: f64, x: &mut Vec<f64>,
          inverse: bool, solve: &dyn Fn(&mut [f64]) -> bool) -> Option<f64> {
    let (mut r, mut best, mut prev) = (vec![0.0; x.len()], None::<(Vec<f64>, f64)>, f64::INFINITY);
    for it in 0..=CORRECTIONS + 1 {
        r.copy_from_slice(b);
        if it > 0 { gemm_f64(ColMajor, NoTrans, NoTrans, n, nrhs, n, -1.0, a, n, x, n, 1.0, &mut r, n); } // x is exactly zero before the first solve.
        let (num, nx) = if it == 0 { (nb, 0.) } else { (ninf(&r, n, nrhs), ninf(x, n, nrhs)) };
        if !num.is_finite() || !nx.is_finite() { break }
        let den = na * nx + nb;
        let res = if num == 0. { 0. } else if den.is_finite() { num / den } else {
            let m = na.max(nb);
            (num/m) / ((na/m)*nx + nb/m)
        };
        if !res.is_finite() { break }
        if (!inverse || num < 1.) && best.as_ref().is_none_or(|(_, b)| res < *b) {
            if res <= TARGET { return Some(res); } // already in x
            if res <= 1e-13 * (n as f64).sqrt() { best = Some((x.clone(), res)) }
        }
        if res <= TARGET || it == CORRECTIONS + 1 || res > 0.5 * prev || !solve(&mut r) { break }
        prev = res;
        x.iter_mut().zip(&r).for_each(|(x, d)| *x += d);
    }
    let (bx, res) = best?;
    *x = bx;
    Some(res)
}
/// Infinity norm (max row sum of |m|) of the packed column-major `rows x cols` matrix; NaN if any entry is not finite.
fn ninf(m: &[f64], rows: usize, cols: usize) -> f64 {
    let mut s = vec![0.0f64; rows];
    // Each strip sums its own set of rows in the original column order.
    let sum = |i: usize, part: &mut [f64]| for c in m.chunks_exact(rows).take(cols) {
        for (x, v) in part.iter_mut().zip(&c[i..]) { *x += v.abs(); }
    };
    let t = if m.len() >= 1 << 20 && rows >= 512 { crate::pool::threads() } else { 1 };
    if t == 1 { sum(0, &mut s) } else {
        let w = rows.div_ceil(t).next_multiple_of(32);
        let work = Mutex::new(s.chunks_mut(w).enumerate());
        crate::pool::run(t, &|| loop {
            let Some((i, part)) = work.lock().unwrap().next() else { break };
            sum(i*w, part);
        });
    }
    s.into_iter().fold(0., |m, v| if !v.is_finite() { f64::NAN } else if v > m { v } else { m })
}
/// `dst = (src * k) as f32`, on the pool for large inputs; false if any converted value is not finite.
fn down(src: &[f64], k: f64, dst: &mut [f32]) -> bool {
    let ok = AtomicBool::new(true);
    let f = |s: &[f64], d: &mut [f32]| {
        let mut finite = true;
        for (d, &v) in d.iter_mut().zip(s) { *d = (v * k) as f32; finite &= d.is_finite(); }
        if !finite { ok.store(false, Relaxed) }
    };
    if src.len() < 1 << 18 { f(src, dst) } else {
        let it = Mutex::new(src.chunks(1 << 15).zip(dst.chunks_mut(1 << 15)));
        crate::pool::run(crate::pool::threads(), &|| loop { let Some((s, d)) = it.lock().unwrap().next() else { break }; f(s, d) });
    }
    ok.into_inner()
}

#[test]
fn scaled_residual_guards() {
    assert!(invert_f64_ir(3, &[1.,0.,1.,0.,1.,1.,16777216.,1.,16777217.]).is_err());
    let (x,err,_) = solve_f64_ir(1,1,&[1e308],&[1e308]).unwrap();
    assert_eq!(x,[1.]); assert_eq!(err,0.);
}
