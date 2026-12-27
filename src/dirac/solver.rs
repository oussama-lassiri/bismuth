//! Mixed-precision even-odd Dirac solvers (CPU):
//! - Fair optimized single-RHS `f64` outer / `f32` inner BiCGStab baseline
//! - Multi-RHS `f64` outer / `f32` inner `mRHS-BiCGStab` (`W=8` AVX2 batches, independent per-RHS locking)
//! - Right-preconditioned `FGMRES(m)` (FP64 MGS2 Gram) for SAP and Adaptive Two-Grid MG.

use super::mrhs::MrhsHalf;
use super::op::{DiracOp, Spinor};
use super::{cadd, cconj, cmul, csub, C64};
use crate::pool;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
pub use super::fast::{solve_mrhs_fast, FastStats};

#[derive(Clone, Copy)] struct SyncPtr<T>(*mut T);
impl<T> SyncPtr<T> { #[inline(always)] fn ptr(self) -> *mut T { self.0 } }
unsafe impl<T> Send for SyncPtr<T> {} // SAFETY: threads write disjoint sites, and the borrowed memory outlives the parallel call.
unsafe impl<T> Sync for SyncPtr<T> {}

/// Operator applications without halving a residual after which a solve counts as stagnant and stops.
const STALL: usize = 10_000;

#[derive(Clone, Debug)]
pub struct SolveStats {
    pub outer_restarts: usize,
    pub inner_matvecs: usize,
    pub max_true_rel_res: f64,
    pub converged: bool,
}

#[inline(always)]
fn cdiv(a: C64, b: C64) -> C64 {
    let d = b[0]*b[0] + b[1]*b[1];
    if d == 0.0 { [0.0, 0.0] } else { [(a[0]*b[0] + a[1]*b[1]) / d, (a[1]*b[0] - a[0]*b[1]) / d] }
}

/// Whether a scalar product that a recurrence divides by has vanished or left the range.
fn broken(z: C64) -> bool {
    let size = z[0].hypot(z[1]);
    !(size >= 1e-30 && size.is_finite())
}

#[inline(always)]
pub(super) fn fmax_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// Largest component, NaN if any is nonfinite. A subnormal maximum is raised to 2^-1022 so its reciprocal stays finite.
fn spinor_max_abs(x: &[Spinor]) -> f64 {
    let mut mx = 0.0f64;
    for s in x { for sp in s { for c in sp {
        if !c[0].is_finite() || !c[1].is_finite() { return f64::NAN; }
        mx = mx.max(c[0].abs()).max(c[1].abs());
    }}}
    if mx.is_subnormal() { f64::MIN_POSITIVE } else { mx }
}

fn scale_to(x: &[Spinor], a: f64, y: &mut [Spinor]) {
    for (d, s) in y.iter_mut().flatten().flatten().flatten().zip(x.iter().flatten().flatten().flatten()) { *d = s * a; }
}

pub fn spinor_norm2(x: &[Spinor]) -> f64 {
    x.iter().flat_map(|s| s.iter().flat_map(|c| c.iter())).map(|z| z[0]*z[0] + z[1]*z[1]).sum()
}

fn scaled_norm(x: &[Spinor]) -> f64 {
    let mx = spinor_max_abs(x);
    if !mx.is_finite() { return f64::NAN; }
    if mx == 0.0 { return 0.0; }
    let inv = 1.0 / mx;
    let s: f64 = x.iter().flat_map(|s| s.iter().flat_map(|c| c.iter()))
        .map(|z| { let (a, b) = (z[0]*inv, z[1]*inv); a*a + b*b }).sum();
    mx * s.sqrt()
}

pub fn true_rel_residual(op: &DiracOp, x: &[Spinor], b: &[Spinor]) -> f64 {
    let _timer = crate::monitor::enter("solver.true_rel_residual");
    assert_eq!(x.len(), op.lat.vol);
    assert_eq!(b.len(), op.lat.vol);
    let (bm, tiny) = (spinor_max_abs(b), 2f64.powi(-1000));
    let m = if bm < tiny { fmax_nan(spinor_max_abs(x), bm) } else { bm };
    if m > 0.0 && m < tiny {
        // Lift x and b exactly before applying D: rounding D*x to subnormals could hide an error. Recurs once.
        let lift = |v: &[Spinor]| { let mut y = v.to_vec(); y.iter_mut().flatten().flatten().flatten().for_each(|z| *z /= tiny); y };
        return true_rel_residual(op, &lift(x), &lift(b));
    }
    let mut dx = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
    op.apply_full(x, &mut dx);
    let mx = fmax_nan(spinor_max_abs(&dx), bm);
    if !mx.is_finite() { return f64::NAN; }
    if mx == 0.0 { return 0.0; }
    let inv = 1.0 / mx;
    let (mut num, mut den) = (0.0, 0.0);
    for (a, c) in dx.iter().zip(b) {
        for sp in 0..4 { for co in 0..3 {
            let dr = (a[sp][co][0] - c[sp][co][0]) * inv;
            let di = (a[sp][co][1] - c[sp][co][1]) * inv;
            let br = c[sp][co][0] * inv;
            let bi = c[sp][co][1] * inv;
            num += dr*dr + di*di;
            den += br*br + bi*bi;
        }}
    }
    if den == 0.0 { return if num == 0.0 { 0.0 } else { f64::INFINITY } }
    if num < 1e-280 { // the squares of tiny differences vanish
        let pairs = dx.iter().flatten().flatten().flatten().zip(b.iter().flatten().flatten().flatten());
        return pairs.fold(0.0, |sum: f64, (d, b)| sum.hypot(d - b)) / mx / den.sqrt();
    }
    (num / den).sqrt()
}

/// For a failed solve: the best cycle's even half `best` if it beats `x`, and never a solution worse than x = 0.
fn keep_best(op: &DiracOp, b: &[Spinor], bmax: f64, best: &[Spinor], x: &mut [Spinor], mut res: f64) -> f64 {
    if !best.is_empty() {
        let (h, zero) = (op.lat.half, [[[0.0; 2]; 3]; 4]);
        let (mut bo, mut tmp, mut y) = (vec![zero; h], vec![zero; h], vec![zero; op.lat.vol]);
        scale_to(&b[h..], 1.0 / bmax, &mut bo);
        op.eo_reconstruct_x(&bo, best, &mut y, &mut tmp);
        y.iter_mut().flatten().flatten().flatten().for_each(|z| *z *= bmax);
        let found = true_rel_residual(op, &y, b);
        if found < res || res.is_nan() { x.copy_from_slice(&y); res = found; }
    }
    if res <= 1.0 { return res; }
    x.fill([[[0.0; 2]; 3]; 4]);
    true_rel_residual(op, x, b)
}

fn dot_f32_single(a: &[[f32; 24]], b: &[[f32; 24]]) -> C64 {
    let (mut sr, mut si) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        for k in (0..24).step_by(2) {
            let (ar, ai, br, bi) = (x[k] as f64, x[k+1] as f64, y[k] as f64, y[k+1] as f64);
            sr += ar*br + ai*bi;
            si += ar*bi - ai*br;
        }
    }
    [sr, si]
}

fn norm2_f32_single(a: &[[f32; 24]]) -> f64 {
    a.iter().flat_map(|s| s.iter()).map(|&v| (v as f64) * (v as f64)).sum()
}

/// Fair optimized single-RHS baseline: exact f64 outer defect correction + f32 fused even-odd BiCGStab.
pub fn solve_single_bicgstab(op: &DiracOp, b: &[Spinor], tol: f64, max_iters: usize) -> (Vec<Spinor>, SolveStats) {
    let _timer = crate::monitor::enter("solver.solve_single_bicgstab");
    let (v, h) = (op.lat.vol, op.lat.half);
    assert_eq!(b.len(), v, "solve_single_bicgstab: b.len() != vol");
    let mut x = vec![[[[0.0; 2]; 3]; 4]; v];
    let bmax = spinor_max_abs(b);
    if !bmax.is_finite() || !tol.is_finite() || tol < 0.0 {
        return (x, SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
    }
    if bmax == 0.0 {
        return (x, SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: 0.0, converged: true });
    }
    let inv_b = 1.0 / bmax;
    let b_sc: Vec<Spinor> = b.iter().map(|s| core::array::from_fn(|sp| core::array::from_fn(|c| [s[sp][c][0]*inv_b, s[sp][c][1]*inv_b]))).collect();
    let mut xe = vec![[[[0.0; 2]; 3]; 4]; h];
    let (mut bt, mut tmp_o, mut tmp_o2, mut re64) = (
        vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h],
    );
    op.eo_prepare_rhs(&b_sc, &mut bt, &mut tmp_o);
    let bn = scaled_norm(&bt);
    if !bn.is_finite() {
        return (x, SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
    }
    let bn_den = bn.max(1e-300);

    let (mut r, mut r0, mut p, mut vv, mut s, mut t, mut dx, mut to32) = (
        vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h],
        vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h],
    );
    let (mut matvecs, mut restarts) = (0usize, 0usize);
    let (mut mark, mut marked_at) = (f64::INFINITY, 0usize);
    let (mut best, mut best_rel) = (Vec::new(), f64::INFINITY);

    while matvecs < max_iters {
        restarts += 1;
        op.apply_schur_ee(&xe, &mut re64, &mut tmp_o, &mut tmp_o2);
        for i in 0..h { for sp in 0..4 { for co in 0..3 {
            re64[i][sp][co] = csub(bt[i][sp][co], re64[i][sp][co]);
        }}}
        let scale = scaled_norm(&re64);
        let rel = scale / bn_den;
        if !rel.is_finite() || rel <= tol * 0.5 || scale == 0.0 { break; }
        if rel < 0.5 * mark { (mark, marked_at) = (rel, matvecs); } else if matvecs - marked_at >= STALL { break; }
        if rel < best_rel { best_rel = rel; best.clone_from(&xe); }
        let inv_sc = 1.0 / scale;
        for i in 0..h { for k in 0..24 {
            let z = re64[i][k/6][(k%6)/2][k%2] * inv_sc;
            r[i][k] = z as f32; r0[i][k] = z as f32; p[i][k] = 0.0; vv[i][k] = 0.0; dx[i][k] = 0.0;
        }}
        let (mut rho, mut alpha, mut omega) = ([1.0, 0.0], [1.0, 0.0], [1.0, 0.0]);
        let inner_target = (tol * 0.25 / rel).max(2e-6);
        let max_inner = (max_iters - matvecs).min(200);
        for _ in 0..max_inner {
            let rho_new = dot_f32_single(&r0, &r);
            if broken(rho_new) { break; }
            let beta = cmul(cdiv(rho_new, rho), cdiv(alpha, omega));
            for i in 0..h { for k in (0..24).step_by(2) {
                let pr = p[i][k] as f64 - (omega[0]*vv[i][k] as f64 - omega[1]*vv[i][k+1] as f64);
                let pi = p[i][k+1] as f64 - (omega[0]*vv[i][k+1] as f64 + omega[1]*vv[i][k] as f64);
                p[i][k] = (r[i][k] as f64 + beta[0]*pr - beta[1]*pi) as f32;
                p[i][k+1] = (r[i][k+1] as f64 + beta[0]*pi + beta[1]*pr) as f32;
            }}
            op.apply_schur_single_f32(&p, &mut vv, &mut to32);
            matvecs += 1;
            let r0v = dot_f32_single(&r0, &vv);
            if broken(r0v) { break; }
            alpha = cdiv(rho_new, r0v);
            for i in 0..h { for k in (0..24).step_by(2) {
                s[i][k] = (r[i][k] as f64 - (alpha[0]*vv[i][k] as f64 - alpha[1]*vv[i][k+1] as f64)) as f32;
                s[i][k+1] = (r[i][k+1] as f64 - (alpha[0]*vv[i][k+1] as f64 + alpha[1]*vv[i][k] as f64)) as f32;
            }}
            let sn = norm2_f32_single(&s).sqrt();
            if !sn.is_finite() { break; }
            if sn <= inner_target {
                for i in 0..h { for k in (0..24).step_by(2) {
                    dx[i][k] = (dx[i][k] as f64 + alpha[0]*p[i][k] as f64 - alpha[1]*p[i][k+1] as f64) as f32;
                    dx[i][k+1] = (dx[i][k+1] as f64 + alpha[0]*p[i][k+1] as f64 + alpha[1]*p[i][k] as f64) as f32;
                }}
                break;
            }
            op.apply_schur_single_f32(&s, &mut t, &mut to32);
            matvecs += 1;
            let ts = dot_f32_single(&t, &s);
            let tt = norm2_f32_single(&t);
            if !(tt >= 1e-30 && tt.is_finite() && ts[0].is_finite() && ts[1].is_finite()) { break; }
            omega = [ts[0] / tt, ts[1] / tt];
            for i in 0..h { for k in (0..24).step_by(2) {
                dx[i][k] = (dx[i][k] as f64 + alpha[0]*p[i][k] as f64 - alpha[1]*p[i][k+1] as f64 + omega[0]*s[i][k] as f64 - omega[1]*s[i][k+1] as f64) as f32;
                dx[i][k+1] = (dx[i][k+1] as f64 + alpha[0]*p[i][k+1] as f64 + alpha[1]*p[i][k] as f64 + omega[0]*s[i][k+1] as f64 + omega[1]*s[i][k] as f64) as f32;
                r[i][k] = (s[i][k] as f64 - (omega[0]*t[i][k] as f64 - omega[1]*t[i][k+1] as f64)) as f32;
                r[i][k+1] = (s[i][k+1] as f64 - (omega[0]*t[i][k+1] as f64 + omega[1]*t[i][k] as f64)) as f32;
            }}
            rho = rho_new;
            let rn = norm2_f32_single(&r).sqrt();
            if !rn.is_finite() || rn <= inner_target || omega[0].hypot(omega[1]) < 1e-30 { break; }
        }
        for i in 0..h { for k in 0..24 {
            xe[i][k/6][(k%6)/2][k%2] += scale * dx[i][k] as f64;
        }}
    }
    op.eo_reconstruct_x(&b_sc[h..], &xe, &mut x, &mut tmp_o);
    for s in &mut x { for sp in s { for c in sp { c[0] *= bmax; c[1] *= bmax; } } }
    let mut true_res = true_rel_residual(op, &x, b);
    if !(true_res <= tol) { true_res = keep_best(op, b, bmax, &best, &mut x, true_res); }
    (x, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: true_res, converged: true_res.is_finite() && true_res <= tol })
}

fn dot_mrhs<const W: usize>(a: &[MrhsHalf<f32, W>], b: &[MrhsHalf<f32, W>], r_cnt: usize) -> Vec<C64> {
    let h = a[0].half;
    let chunk = 256usize;
    let nthr = if h > chunk { pool::threads() } else { 1 };
    let nchunks = h.div_ceil(chunk);
    let stride = r_cnt + 4; // one cache line of separation between C64 partials
    let next = AtomicUsize::new(0);
    let mut partials = vec![[0.0f64; 2]; nchunks * stride];
    let pp = SyncPtr(partials.as_mut_ptr());
    pool::run(nthr, &|| {
        loop {
            let ci = next.fetch_add(1, Ordering::Relaxed);
            if ci >= nchunks { break; }
            let s0 = ci * chunk;
            let s1 = (s0 + chunk).min(h);
            // SAFETY: each chunk index is claimed once and stride >= r_cnt + 4, so partial slices are disjoint.
            let loc = unsafe { core::slice::from_raw_parts_mut(pp.ptr().add(ci * stride), r_cnt) };
            for (ti, (ta, tb)) in a.iter().zip(b).enumerate() {
                let br = ti * W; let lim = (r_cnt - br).min(W);
                for s in s0..s1 {
                    let off = s * 24 * W;
                    for kc in 0..12 {
                        let (ro, io) = (off + kc * 2 * W, off + (kc * 2 + 1) * W);
                        for l in 0..lim {
                            let (ar, ai, brv, biv) = (ta.data[ro+l] as f64, ta.data[io+l] as f64, tb.data[ro+l] as f64, tb.data[io+l] as f64);
                            loc[br + l][0] += ar*brv + ai*biv;
                            loc[br + l][1] += ar*biv - ai*brv;
                        }
                    }
                }
            }
        }
    });
    let mut sum = vec![[0.0f64; 2]; r_cnt];
    for ci in 0..nchunks {
        for r in 0..r_cnt {
            sum[r][0] += partials[ci * stride + r][0];
            sum[r][1] += partials[ci * stride + r][1];
        }
    }
    sum
}

fn norm2_mrhs<const W: usize>(a: &[MrhsHalf<f32, W>], r_cnt: usize) -> Vec<f64> {
    let h = a[0].half;
    let chunk = 256usize;
    let nthr = if h > chunk { pool::threads() } else { 1 };
    let nchunks = h.div_ceil(chunk);
    let stride = r_cnt + 8; // one cache line of separation between f64 partials
    let next = AtomicUsize::new(0);
    let mut partials = vec![0.0f64; nchunks * stride];
    let pp = SyncPtr(partials.as_mut_ptr());
    pool::run(nthr, &|| {
        loop {
            let ci = next.fetch_add(1, Ordering::Relaxed);
            if ci >= nchunks { break; }
            let s0 = ci * chunk;
            let s1 = (s0 + chunk).min(h);
            // SAFETY: each chunk index is claimed once and stride >= r_cnt + 8, so partial slices are disjoint.
            let loc = unsafe { core::slice::from_raw_parts_mut(pp.ptr().add(ci * stride), r_cnt) };
            for (ti, ta) in a.iter().enumerate() {
                let br = ti * W; let lim = (r_cnt - br).min(W);
                for s in s0..s1 {
                    let off = s * 24 * W;
                    for k in 0..24 {
                        let o = off + k * W;
                        for l in 0..lim { let v = ta.data[o + l] as f64; loc[br + l] += v * v; }
                    }
                }
            }
        }
    });
    let mut sum = vec![0.0f64; r_cnt];
    for ci in 0..nchunks { for r in 0..r_cnt { sum[r] += partials[ci * stride + r]; } }
    sum
}

fn par_mrhs_sites<F: Fn(usize, usize) + Sync>(h: usize, f: F) {
    let chunk = 256usize;
    let nthr = if h > chunk { pool::threads() } else { 1 };
    let next = AtomicUsize::new(0);
    pool::run(nthr, &|| {
        loop {
            let s0 = next.fetch_add(chunk, Ordering::Relaxed);
            if s0 >= h { break; }
            f(s0, (s0 + chunk).min(h));
        }
    });
}

/// Run `f` once per item on the pool, one item (RHS) at a time per participant.
pub(super) fn par_rhs<I: Iterator + Send>(n: usize, items: I, f: impl Fn(I::Item) + Sync) {
    let items = Mutex::new(items);
    pool::run(pool::threads().min(n), &|| loop {
        let Some(it) = items.lock().unwrap().next() else { break }; // the guard drops here, before the work
        f(it);
    });
}

/// Multi-RHS even-odd mixed-precision BiCGStab (`W=4` tiles for up to 4 sources, `W=8` above).
/// `converged` guarantees an exact unpreconditioned f64 residual `<= tol` for EVERY individual RHS. One whose numbers leave the
/// range stops alone and returns its best iterate. `max_iters` bounds the BiCGStab steps of up to two operator applications each,
/// which all RHS share: at most `2 * max_iters` applications and at most `max_iters + 200`, as `bismuth.h` says.
pub fn solve_mrhs_bicgstab(op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize) -> (Vec<Vec<Spinor>>, SolveStats) {
    let _timer = crate::monitor::enter("solver.solve_mrhs_bicgstab");
    if bs.len() <= 4 {
        solve_mrhs_impl::<4>(op, bs, tol, max_iters, |op, x, y, t| op.apply_schur_f32_w4(&x[0], &mut y[0], &mut t[0]))
    } else {
        solve_mrhs_impl::<8>(op, bs, tol, max_iters, DiracOp::apply_schur_batch_f32)
    }
}

fn solve_mrhs_impl<const W: usize>(
    op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize,
    apply_schur: fn(&DiracOp, &[MrhsHalf<f32, W>], &mut [MrhsHalf<f32, W>], &mut [MrhsHalf<f32, W>]),
) -> (Vec<Vec<Spinor>>, SolveStats) {
    let nrhs = bs.len();
    let (v, h) = (op.lat.vol, op.lat.half);
    if nrhs == 0 {
        return (Vec::new(), SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: 0.0, converged: true });
    }
    let field = |n: usize| -> Vec<Vec<Spinor>> { (0..nrhs).map(|_| vec![[[[0.0; 2]; 3]; 4]; n]).collect() };
    let failed = || (field(v), SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
    if !tol.is_finite() || tol < 0.0 { return failed(); }
    for (r, b) in bs.iter().enumerate() { assert_eq!(b.len(), v, "solve_mrhs_bicgstab: bs[{r}].len() != vol"); }
    let nb = (nrhs + W - 1) / W;
    let stride = 24 * W;
    let (mut xes, mut bts, mut re64) = (field(h), field(h), field(h));
    let (mut bmaxs, mut bns) = (vec![0.0f64; nrhs], vec![1.0f64; nrhs]);
    par_rhs(nrhs, bs.iter().zip(&mut bmaxs).zip(&mut bns).zip(&mut xes).zip(&mut bts).zip(&mut re64), |(((((b, bm), bn), xe), bt), w)| {
        *bm = spinor_max_abs(b);
        if !(*bm > 0.0) { return; } // zero, or NaN for a nonfinite source
        // As `eo_prepare_rhs` on b / bm, with the still unused `w` and `xe` as scratch.
        scale_to(&b[h..], 1.0 / *bm, w);
        op.apply_clover(1, true, w, xe);
        op.apply_hop(0, xe, bt);
        scale_to(&b[..h], 1.0 / *bm, w);
        for (t, e) in bt.iter_mut().flatten().flatten().zip(w.iter().flatten().flatten()) { *t = csub(*e, *t); }
        xe.fill([[[0.0; 2]; 3]; 4]);
        *bn = fmax_nan(scaled_norm(bt), 1e-300);
    });
    // A nonfinite source fails alone: it stays inactive, returns x = 0 and makes the reported residual NaN.
    let mut active: Vec<bool> = bmaxs.iter().zip(&bns).map(|(&bm, bn)| bm > 0.0 && bn.is_finite()).collect();

    let mk = || -> Vec<MrhsHalf<f32, W>> { (0..nb).map(|_| MrhsHalf::<f32, W>::zeros(h)).collect() };
    let (mut r_v, mut r0_v, mut p_v, mut vv_v, mut s_v, mut t_v, mut dx_v, mut to_v) = (mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk());
    let (mut x64, mut y64, mut o64) = (MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h));
    let (mut matvecs, mut restarts) = (0usize, 0usize);
    let (mut marks, mut marked_at) = (vec![f64::INFINITY; nrhs], 0usize);
    let (mut best, mut best_rel) = (vec![Vec::new(); nrhs], vec![f64::INFINITY; nrhs]);

    while matvecs < max_iters && active.iter().any(|&a| a) {
        restarts += 1;
        let mut scales = vec![1.0; nrhs];
        let mut max_rel = 0.0f64;
        // At the first restart x is exactly zero, so the residual is b.
        // On later restarts reuse one four-lane FP64 workspace per group.
        if restarts > 1 {
            for b0 in (0..nrhs).step_by(4) {
                let end = (b0 + 4).min(nrhs);
                if !active[b0..end].contains(&true) {
                    continue;
                }
                let sources: Vec<_> = xes[b0..end].iter().map(Vec::as_slice).collect();
                x64.pack_from(&sources);
                op.apply_schur_f64_w4(&x64, &mut y64, &mut o64);
                let lanes = re64[b0..end].iter_mut().enumerate();
                par_rhs(end - b0, lanes, |(lane, residual)| {
                    let rows = residual.iter_mut().zip(&bts[b0 + lane]);
                    for ((out, b), y) in rows.zip(y64.data.chunks_exact(96)) {
                        let values = b.iter().flatten().flatten().zip(y.chunks_exact(4));
                        for (dst, (&v, row)) in out.iter_mut().flatten().flatten().zip(values) {
                            *dst = v - row[lane];
                        }
                    }
                });
            }
        }
        let residual = if restarts == 1 { &bts } else { &re64 };
        par_rhs(nrhs, scales.iter_mut().enumerate(), |(r, sc)| {
            if active[r] {
                *sc = scaled_norm(&residual[r]);
            }
        });
        for r in 0..nrhs {
            if active[r] {
                let rel = scales[r] / bns[r];
                active[r] = rel.is_finite() && rel > tol * 0.5;
                if !rel.is_finite() { continue; } // it stops alone, with its best iterate
                max_rel = max_rel.max(rel);
                if rel < 0.5 * marks[r] { (marks[r], marked_at) = (rel, matvecs); }
                if active[r] && rel < best_rel[r] { best_rel[r] = rel; best[r].clone_from(&xes[r]); }
            }
        }
        if !active.contains(&true) || matvecs - marked_at >= STALL {
            break;
        }

        // Fill consecutive site groups once, including inactive and padding lanes.
        let words = stride * 256;
        for ti in 0..nb {
            let br = ti * W;
            let end = (br + W).min(nrhs);
            let tiles = r_v[ti]
                .data
                .chunks_mut(words)
                .zip(r0_v[ti].data.chunks_mut(words))
                .zip(p_v[ti].data.chunks_mut(words))
                .zip(vv_v[ti].data.chunks_mut(words))
                .zip(dx_v[ti].data.chunks_mut(words));
            par_rhs(h.div_ceil(256), tiles.enumerate(), |(j, buffers)| {
                let ((((out, r0), p), v), dx) = buffers;
                out.fill(0.0);
                for r in (br..end).filter(|&r| active[r]) {
                    let inv = 1.0 / scales[r];
                    for (site, x) in out.chunks_exact_mut(stride).zip(&residual[r][j * 256..]) {
                        let values = x.iter().flatten().flatten();
                        for (row, &value) in site.chunks_exact_mut(W).zip(values) {
                            row[r - br] = (value * inv) as f32;
                        }
                    }
                }
                r0.copy_from_slice(out);
                p.fill(0.0);
                v.fill(0.0);
                dx.fill(0.0);
            });
        }

        let mut rho = vec![[1.0, 0.0]; nrhs];
        let mut alpha = vec![[1.0, 0.0]; nrhs];
        let mut omega = vec![[1.0, 0.0]; nrhs];
        let mut inner_act = active.clone();
        let inner_target = (tol * 0.25 / max_rel).max(2e-6);
        let max_inner = (max_iters - matvecs).min(200);

        for _ in 0..max_inner {
            let rho_new = dot_mrhs(&r0_v, &r_v, nrhs);
            let mut beta = vec![[0.0; 2]; nrhs];
            for r in 0..nrhs {
                if !inner_act[r] { continue; }
                if broken(rho_new[r]) { inner_act[r] = false; continue; }
                beta[r] = cmul(cdiv(rho_new[r], rho[r]), cdiv(alpha[r], omega[r]));
            }
            if inner_act.iter().all(|&a| !a) { break; }
            let p_ptrs: Vec<SyncPtr<f32>> = p_v.iter_mut().map(|v| SyncPtr(v.data.as_mut_ptr())).collect();
            let r_ptrs: Vec<SyncPtr<f32>> = r_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
            let v_ptrs: Vec<SyncPtr<f32>> = vv_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
            par_mrhs_sites(h, |s0, s1| {
                for ti in 0..nb {
                    let br = ti * W; let lim = (nrhs - br).min(W);
                    let (pp, rp, vp) = (p_ptrs[ti].ptr(), r_ptrs[ti].ptr(), v_ptrs[ti].ptr());
                    for s in s0..s1 {
                        let off = s * stride;
                        for kc in 0..12 {
                            let (ro, io) = (off + kc * 2 * W, off + (kc * 2 + 1) * W);
                            for l in 0..lim {
                                let r = br + l;
                                // SAFETY: disjoint [s0, s1) site slices across threads.
                                unsafe {
                                    if !inner_act[r] { *pp.add(ro+l) = 0.0; *pp.add(io+l) = 0.0; continue; }
                                    let (om, bt_) = (omega[r], beta[r]);
                                    let pr = *pp.add(ro+l) as f64 - (om[0]*(*vp.add(ro+l) as f64) - om[1]*(*vp.add(io+l) as f64));
                                    let pi = *pp.add(io+l) as f64 - (om[0]*(*vp.add(io+l) as f64) + om[1]*(*vp.add(ro+l) as f64));
                                    *pp.add(ro+l) = (*rp.add(ro+l) as f64 + bt_[0]*pr - bt_[1]*pi) as f32;
                                    *pp.add(io+l) = (*rp.add(io+l) as f64 + bt_[0]*pi + bt_[1]*pr) as f32;
                                }
                            }
                        }
                    }
                }
            });
            apply_schur(op, &p_v, &mut vv_v, &mut to_v);
            matvecs += 1;
            let r0v = dot_mrhs(&r0_v, &vv_v, nrhs);
            for r in 0..nrhs {
                if !inner_act[r] { alpha[r] = [0.0, 0.0]; continue; }
                if broken(r0v[r]) { inner_act[r] = false; alpha[r] = [0.0, 0.0]; continue; }
                alpha[r] = cdiv(rho_new[r], r0v[r]);
            }
            let s_ptrs: Vec<SyncPtr<f32>> = s_v.iter_mut().map(|v| SyncPtr(v.data.as_mut_ptr())).collect();
            let r_ptrs: Vec<SyncPtr<f32>> = r_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
            let v_ptrs: Vec<SyncPtr<f32>> = vv_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
            par_mrhs_sites(h, |s0, s1| {
                for ti in 0..nb {
                    let br = ti * W; let lim = (nrhs - br).min(W);
                    let (sp_, rp, vp) = (s_ptrs[ti].ptr(), r_ptrs[ti].ptr(), v_ptrs[ti].ptr());
                    for s in s0..s1 {
                        let off = s * stride;
                        for kc in 0..12 {
                            let (ro, io) = (off + kc * 2 * W, off + (kc * 2 + 1) * W);
                            for l in 0..lim {
                                let r = br + l; let al = alpha[r];
                                // SAFETY: disjoint [s0, s1) site slices.
                                unsafe {
                                    *sp_.add(ro+l) = (*rp.add(ro+l) as f64 - (al[0]*(*vp.add(ro+l) as f64) - al[1]*(*vp.add(io+l) as f64))) as f32;
                                    *sp_.add(io+l) = (*rp.add(io+l) as f64 - (al[0]*(*vp.add(io+l) as f64) + al[1]*(*vp.add(ro+l) as f64))) as f32;
                                }
                            }
                        }
                    }
                }
            });
            let sn = norm2_mrhs(&s_v, nrhs);
            let mut need_t = false;
            for r in 0..nrhs {
                if !sn[r].is_finite() { inner_act[r] = false; } // it keeps what it had before this step
                if inner_act[r] && sn[r].sqrt() > inner_target { need_t = true; }
            }
            if !need_t {
                let dx_ptrs: Vec<SyncPtr<f32>> = dx_v.iter_mut().map(|v| SyncPtr(v.data.as_mut_ptr())).collect();
                let p_ptrs: Vec<SyncPtr<f32>> = p_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
                par_mrhs_sites(h, |s0, s1| {
                    for ti in 0..nb {
                        let br = ti * W; let lim = (nrhs - br).min(W);
                        let (dxp, pp) = (dx_ptrs[ti].ptr(), p_ptrs[ti].ptr());
                        for s in s0..s1 { let off = s * stride; for kc in 0..12 {
                            let (ro, io) = (off + kc * 2 * W, off + (kc * 2 + 1) * W);
                            for l in 0..lim {
                                let r = br + l; if !inner_act[r] { continue; }
                                let al = alpha[r];
                                // SAFETY: disjoint [s0, s1) site slices.
                                unsafe {
                                    *dxp.add(ro+l) = (*dxp.add(ro+l) as f64 + al[0]*(*pp.add(ro+l) as f64) - al[1]*(*pp.add(io+l) as f64)) as f32;
                                    *dxp.add(io+l) = (*dxp.add(io+l) as f64 + al[0]*(*pp.add(io+l) as f64) + al[1]*(*pp.add(ro+l) as f64)) as f32;
                                }
                            }
                        }}
                    }
                });
                break;
            }
            apply_schur(op, &s_v, &mut t_v, &mut to_v);
            matvecs += 1;
            let ts = dot_mrhs(&t_v, &s_v, nrhs);
            let tt = norm2_mrhs(&t_v, nrhs);
            for r in 0..nrhs {
                if !inner_act[r] { omega[r] = [0.0, 0.0]; continue; }
                if sn[r].sqrt() <= inner_target || !(tt[r] >= 1e-30 && tt[r].is_finite() && ts[r][0].is_finite() && ts[r][1].is_finite()) { omega[r] = [0.0, 0.0]; }
                else { omega[r] = [ts[r][0] / tt[r], ts[r][1] / tt[r]]; }
            }
            let dx_ptrs: Vec<SyncPtr<f32>> = dx_v.iter_mut().map(|v| SyncPtr(v.data.as_mut_ptr())).collect();
            let r_ptrs: Vec<SyncPtr<f32>> = r_v.iter_mut().map(|v| SyncPtr(v.data.as_mut_ptr())).collect();
            let p_ptrs: Vec<SyncPtr<f32>> = p_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
            let s_ptrs: Vec<SyncPtr<f32>> = s_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
            let t_ptrs: Vec<SyncPtr<f32>> = t_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
            par_mrhs_sites(h, |s0, s1| {
                for ti in 0..nb {
                    let br = ti * W; let lim = (nrhs - br).min(W);
                    let (dxp, rp, pp, sp_, tp) = (dx_ptrs[ti].ptr(), r_ptrs[ti].ptr(), p_ptrs[ti].ptr(), s_ptrs[ti].ptr(), t_ptrs[ti].ptr());
                    for s in s0..s1 { let off = s * stride; for kc in 0..12 {
                        let (ro, io) = (off + kc * 2 * W, off + (kc * 2 + 1) * W);
                        for l in 0..lim {
                            let r = br + l; if !inner_act[r] { continue; }
                            let (al, om) = (alpha[r], omega[r]);
                            // SAFETY: disjoint [s0, s1) site slices.
                            unsafe {
                                let (pr, pi, sr, si, tr, ti_) = (*pp.add(ro+l) as f64, *pp.add(io+l) as f64, *sp_.add(ro+l) as f64, *sp_.add(io+l) as f64, *tp.add(ro+l) as f64, *tp.add(io+l) as f64);
                                *dxp.add(ro+l) = (*dxp.add(ro+l) as f64 + al[0]*pr - al[1]*pi + om[0]*sr - om[1]*si) as f32;
                                *dxp.add(io+l) = (*dxp.add(io+l) as f64 + al[0]*pi + al[1]*pr + om[0]*si + om[1]*sr) as f32;
                                *rp.add(ro+l) = (sr - (om[0]*tr - om[1]*ti_)) as f32;
                                *rp.add(io+l) = (si - (om[0]*ti_ + om[1]*tr)) as f32;
                            }
                        }
                    }}
                }
            });
            let rn = norm2_mrhs(&r_v, nrhs);
            for r in 0..nrhs {
                if !inner_act[r] { continue; }
                rho[r] = rho_new[r];
                if !rn[r].is_finite() || rn[r].sqrt() <= inner_target || omega[r][0].hypot(omega[r][1]) < 1e-30 { inner_act[r] = false; }
            }
            if inner_act.iter().all(|&a| !a) { break; }
        }
        // Unpack f32 increments back into exact f64 solution xes
        par_rhs(nrhs, xes.iter_mut().enumerate(), |(r, x)| {
            if active[r] {
                for (site, dx) in x.iter_mut().zip(dx_v[r / W].data.chunks_exact(stride)) {
                    for (v, row) in site.iter_mut().flatten().flatten().zip(dx.chunks_exact(W)) {
                        *v += scales[r] * row[r % W] as f64;
                    }
                }
            }
        });
    }

    drop((r_v, r0_v, p_v, vv_v, s_v, t_v, dx_v, to_v, x64, y64, o64)); // free the Krylov work before allocating x
    let (mut xs, mut res) = (vec![Vec::new(); nrhs], vec![0.0f64; nrhs]);
    par_rhs(nrhs, xs.iter_mut().zip(&mut res).zip(bs).zip(&bmaxs).zip(&xes).zip(&mut bts).zip(&mut re64), |((((((x, rr), b), &bm), xe), bo), w)| {
        *x = vec![[[[0.0; 2]; 3]; 4]; v];
        if bm > 0.0 {
            scale_to(&b[h..], 1.0 / bm, bo);
            op.eo_reconstruct_x(bo, xe, x, w);
            x.iter_mut().flatten().flatten().flatten().for_each(|z| *z *= bm);
        }
        *rr = true_rel_residual(op, x, b);
    });
    for r in 0..nrhs {
        if !(res[r] <= tol) { res[r] = keep_best(op, &bs[r], bmaxs[r], &best[r], &mut xs[r], res[r]); }
    }
    let max_true = res.iter().fold(0.0, |m, &rr| fmax_nan(m, rr));
    (xs, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: max_true, converged: max_true.is_finite() && max_true <= tol })
}

#[test]
fn mrhs_dot_reduces_chunks_in_fixed_index_order() {
    let h = 1024;
    let (mut a, mut b) = (MrhsHalf::<f32, 8>::zeros(h), MrhsHalf::<f32, 8>::zeros(h));
    for &(site, av, bv) in &[
        (0usize, 1.0e10f32, 1.0e10f32),
        (256, 1.0, 1.0),
        (512, 1.0e10, -1.0e10),
        (768, 1.0, 1.0),
    ] {
        a.data[site * 192] = av;
        b.data[site * 192] = bv;
    }
    for _ in 0..8 {
        let got = dot_mrhs(core::slice::from_ref(&a), core::slice::from_ref(&b), 1);
        assert_eq!(got[0][0].to_bits(), 1.0f64.to_bits());
        assert_eq!(got[0][1].to_bits(), 0.0f64.to_bits());
    }
}

/// Right-preconditioned FGMRES(m) on the even-odd Schur complement with FP64 MGS2 Gram.
/// `precond(r_e, z_e)` may be variable/nonlinear (SAP smoother or Adaptive Two-Grid MG!).
pub fn solve_fgmres_precond<F>(
    op: &DiracOp, b: &[Spinor], m: usize, tol: f64, max_outer: usize, mut precond: F,
) -> (Vec<Spinor>, SolveStats)
where
    F: FnMut(&[Spinor], &mut [Spinor]),
{
    let _timer = crate::monitor::enter("solver.solve_fgmres_precond");
    let (v_vol, h) = (op.lat.vol, op.lat.half);
    assert_eq!(b.len(), v_vol, "solve_fgmres_precond: b.len() != vol");
    let mut x = vec![[[[0.0; 2]; 3]; 4]; v_vol];
    let bmax = spinor_max_abs(b);
    if !bmax.is_finite() || !tol.is_finite() || tol < 0.0 || m == 0 {
        return (x, SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
    }
    if bmax == 0.0 {
        return (x, SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: 0.0, converged: true });
    }
    let inv_b = 1.0 / bmax;
    let b_sc: Vec<Spinor> = b.iter().map(|s| core::array::from_fn(|sp| core::array::from_fn(|c| [s[sp][c][0]*inv_b, s[sp][c][1]*inv_b]))).collect();
    let mut xe = vec![[[[0.0; 2]; 3]; 4]; h];
    let (mut bt, mut tmp_o, mut tmp_o2) = (vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h]);
    op.eo_prepare_rhs(&b_sc, &mut bt, &mut tmp_o);
    let bn = scaled_norm(&bt);
    if !bn.is_finite() {
        return (x, SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
    }
    let bn_den = bn.max(1e-300);

    let (mut matvecs, mut restarts) = (0usize, 0usize);
    let mut r = vec![[[[0.0; 2]; 3]; 4]; h];
    let (mut mark, mut marked_at) = (f64::INFINITY, 0usize);
    let (mut best, mut best_rel) = (Vec::new(), f64::INFINITY);
    while matvecs < max_outer {
        restarts += 1;
        op.apply_schur_ee(&xe, &mut r, &mut tmp_o, &mut tmp_o2);
        for i in 0..h { for sp in 0..4 { for co in 0..3 { r[i][sp][co] = csub(bt[i][sp][co], r[i][sp][co]); } } }
        let beta0 = scaled_norm(&r);
        if !beta0.is_finite() || beta0 / bn_den <= tol * 0.5 || beta0 == 0.0 { break; }
        if beta0 / bn_den < 0.5 * mark { (mark, marked_at) = (beta0 / bn_den, matvecs); } else if matvecs - marked_at >= STALL { break; }

        if beta0 / bn_den < best_rel { best_rel = beta0 / bn_den; best.clone_from(&xe); }
        let mut v_basis = vec![vec![[[[0.0; 2]; 3]; 4]; h]; m + 1];
        let mut z_basis = vec![vec![[[[0.0; 2]; 3]; 4]; h]; m];
        for i in 0..h { for sp in 0..4 { for co in 0..3 {
            v_basis[0][i][sp][co] = [r[i][sp][co][0] / beta0, r[i][sp][co][1] / beta0];
        }}}
        let mut hess = vec![vec![[0.0; 2]; m]; m + 1];
        let mut g_rhs = vec![[0.0; 2]; m + 1];
        g_rhs[0] = [beta0, 0.0];
        let (mut cs, mut sn) = (vec![0.0; m], vec![[0.0; 2]; m]);
        let mut k_done = 0;

        for j in 0..m {
            if matvecs >= max_outer { break; }
            precond(&v_basis[j], &mut z_basis[j]);
            op.apply_schur_ee(&z_basis[j], &mut v_basis[j + 1], &mut tmp_o, &mut tmp_o2);
            matvecs += 1;
            // Modified Gram-Schmidt with full reorthogonalization in FP64 (Sol [NUMERICS])
            for _pass in 0..2 {
                for i in 0..=j {
                    let mut hij = [0.0; 2];
                    for s in 0..h { for sp in 0..4 { for co in 0..3 {
                        hij = cadd(hij, cmul(cconj(v_basis[i][s][sp][co]), v_basis[j + 1][s][sp][co]));
                    }}}
                    hess[i][j] = cadd(hess[i][j], hij);
                    for s in 0..h { for sp in 0..4 { for co in 0..3 {
                        v_basis[j + 1][s][sp][co] = csub(v_basis[j + 1][s][sp][co], cmul(hij, v_basis[i][s][sp][co]));
                    }}}
                }
            }
            let h_next = spinor_norm2(&v_basis[j + 1]).sqrt();
            hess[j + 1][j] = [h_next, 0.0];
            // A breakdown leaves only the rounding errors of the new vector, whose size depends on the preconditioner.
            let before = hess[..=j].iter().fold(h_next, |n, row| n.hypot(row[j][0]).hypot(row[j][1]));
            if !before.is_finite() { break; } // this column is lost, the ones before it are not
            let grows = h_next > 1e-14 * before;
            if grows {
                for s in 0..h { for sp in 0..4 { for co in 0..3 {
                    v_basis[j + 1][s][sp][co][0] /= h_next;
                    v_basis[j + 1][s][sp][co][1] /= h_next;
                }}}
            }
            // Apply previous Givens rotations
            for i in 0..j {
                let t0 = cadd([cs[i]*hess[i][j][0], cs[i]*hess[i][j][1]], cmul(sn[i], hess[i+1][j]));
                let t1 = csub([cs[i]*hess[i+1][j][0], cs[i]*hess[i+1][j][1]], cmul(cconj(sn[i]), hess[i][j]));
                hess[i][j] = t0; hess[i+1][j] = t1;
            }
            // Compute new Givens rotation eliminating hess[j+1][j]
            let a = hess[j][j]; let b_ = hess[j+1][j];
            let an = a[0].hypot(a[1]); let bn_ = b_[0].hypot(b_[1]);
            let r_len = an.hypot(bn_);
            if r_len > 0.0 {
                cs[j] = an / r_len;
                let phase = if an > 0.0 { [a[0] / an, a[1] / an] } else { [1.0, 0.0] };
                // sn such that cs*a + sn*b = r_len*phase and -conj(sn)*a + cs*b = 0 -> sn = phase * conj(b) / r_len
                sn[j] = cmul(phase, [b_[0] / r_len, -b_[1] / r_len]);
                hess[j][j] = [r_len * phase[0], r_len * phase[1]];
                hess[j+1][j] = [0.0, 0.0];
                let g0 = cadd([cs[j]*g_rhs[j][0], cs[j]*g_rhs[j][1]], cmul(sn[j], g_rhs[j+1]));
                let g1 = csub([cs[j]*g_rhs[j+1][0], cs[j]*g_rhs[j+1][1]], cmul(cconj(sn[j]), g_rhs[j]));
                g_rhs[j] = g0; g_rhs[j+1] = g1;
            }
            k_done = j + 1;
            if !grows || g_rhs[j+1][0].hypot(g_rhs[j+1][1]) / bn_den <= tol * 0.4 { break; } // without a new vector there is no next column
        }
        if k_done == 0 { break; } // the next cycle would be the same
        // Back-solve upper triangular H y = g
        let mut y = vec![[0.0; 2]; k_done];
        for i in (0..k_done).rev() {
            let mut sum = g_rhs[i];
            for j in (i + 1)..k_done { sum = csub(sum, cmul(hess[i][j], y[j])); }
            y[i] = cdiv(sum, hess[i][i]);
        }
        for j in 0..k_done {
            for s in 0..h { for sp in 0..4 { for co in 0..3 {
                xe[s][sp][co] = cadd(xe[s][sp][co], cmul(y[j], z_basis[j][s][sp][co]));
            }}}
        }
    }
    op.eo_reconstruct_x(&b_sc[h..], &xe, &mut x, &mut tmp_o);
    for s in &mut x { for sp in s { for c in sp { c[0] *= bmax; c[1] *= bmax; } } }
    let mut true_res = true_rel_residual(op, &x, b);
    if !(true_res <= tol) { true_res = keep_best(op, b, bmax, &best, &mut x, true_res); }
    (x, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: true_res, converged: true_res.is_finite() && true_res <= tol })
}

#[test]
fn subnormal_sources_are_solved_or_honestly_rejected() {
    let op = DiracOp::new(&super::GaugeField::thermalized(super::Lattice::new([4; 4]), 5.8, 3, 0x68a1), 0.15, 1.769);
    let zero = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
    let src = |z: f64| { let mut b = zero.clone(); b[1][2][0][0] = z; b[op.lat.half + 3][0][1][1] = -z; b };
    // The x of the first two sources has too few bits for 1e-10: the residual must be finite and the solve not converged.
    for (z, tol, ok) in [(f64::from_bits(1), 1e-10, false), (1e-315, 1e-10, false), (1e-315, 1e-6, true), (1e-309, 1e-10, true), (1e300, 1e-10, true)] {
        let b = src(z);
        assert_eq!(true_rel_residual(&op, &zero, &b), 1.0);
        let (xs, multi) = solve_mrhs_bicgstab(&op, &[b.clone(), zero.clone(), src(1.0)], tol, 500);
        assert_eq!(xs[1], zero);
        let (x1, single) = solve_single_bicgstab(&op, &b, tol, 500);
        let (xg, gmres) = solve_fgmres_precond(&op, &b, 24, tol, 500, |r, z| z.copy_from_slice(r));
        for (x, st) in [(&xs[0], multi), (&x1, single), (&xg, gmres)] {
            assert!(st.max_true_rel_res.is_finite() && st.converged == ok && true_rel_residual(&op, x, &b) <= st.max_true_rel_res, "{z:e}: {st:?}");
        }
    }
    let (xs, st) = solve_mrhs_bicgstab(&op, &[src(1.0), src(f64::NAN)], 1e-10, 500);
    assert!(!st.converged && st.max_true_rel_res.is_nan() && xs[1] == zero);
    assert!(true_rel_residual(&op, &xs[0], &src(1.0)) <= 1e-10, "the finite source must still be solved");
    // An error whose square is too small for a number is still an error.
    let mut b = zero.clone();
    op.apply_full(&src(1.0), &mut b);
    let length = b.iter().flatten().flatten().flatten().fold(0.0, |sum: f64, v| sum.hypot(*v));
    let free = b.iter().position(|s| s[0][0][0] == 0.0).unwrap();
    b[free][0][0][0] = 1e-200;
    assert!((true_rel_residual(&op, &src(1.0), &b) * length / 1e-200 - 1.0).abs() < 1e-12);
}

/// Without links the operator is the clover term, so every site is a system of its own, and a site that overflows in f32
/// harms only the sources that touch it.
#[test]
fn a_source_that_overflows_does_not_stop_the_others() {
    let mut op = DiracOp::new(&super::GaugeField::thermalized(super::Lattice::new([4; 4]), 5.8, 3, 0x68a1), 0.15, 1.769);
    let bad = 7;
    op.links12_f32.iter_mut().for_each(|l| *l = [0.0; 12]);
    op.links12_f64.iter_mut().for_each(|l| *l = [0.0; 12]);
    op.clover_f32[bad].d = [[3e38; 6]; 2];
    let source = |site: usize| { let mut b = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol]; b[site] = [[[1.0, -0.5], [0.25, 2.0], [-1.5, 0.75]]; 4]; b };
    for nrhs in [3, 11] {
        let sources: Vec<_> = (0..nrhs).map(|r| source(if r == 1 { bad } else { 20 + r })).collect();
        let (xs, st) = solve_mrhs_bicgstab(&op, &sources, 1e-11, 400);
        assert!(!st.converged && st.inner_matvecs <= 600, "{st:?}");
        for (r, (x, b)) in xs.iter().zip(&sources).enumerate() {
            let res = true_rel_residual(&op, x, b);
            assert!(if r == 1 { res <= 1.0 } else { res <= 1e-11 }, "{nrhs}, source {r}: {res:e}");
        }
    }
    let (x, st) = solve_single_bicgstab(&op, &source(bad), 1e-11, 50);
    assert!(!st.converged && st.max_true_rel_res <= 1.0 && x.iter().flatten().flatten().flatten().all(|v| v.is_finite()), "{st:?}");
}

#[test]
fn the_limits_in_the_header_hold() {
    let op = DiracOp::new(&super::GaugeField::thermalized(super::Lattice::new([4; 4]), 5.8, 3, 0x68a1), 0.15, 1.769);
    let mut b = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
    b[1][2][0][0] = 1.0;
    for most in 0..12 {
        // A BiCGStab step has up to two applications, a step of FGMRES has one.
        let bicgstab = [solve_single_bicgstab(&op, &b, 1e-10, most).1, solve_mrhs_bicgstab(&op, &[b.clone(), b.clone()], 1e-10, most).1];
        for st in bicgstab { assert!((most..=2 * most).contains(&st.inner_matvecs) && !st.converged && st.max_true_rel_res <= 1.0, "{most}: {st:?}") }
        let st = solve_fgmres_precond(&op, &b, 5, 1e-10, most, |r, z| z.copy_from_slice(r)).1;
        assert!(st.inner_matvecs == most && !st.converged && st.max_true_rel_res <= 1.0, "{most}: {st:?}");
    }
    // A limit below the applications that a solve needs is enough if it covers the steps.
    for sources in [vec![b.clone()], vec![b.clone(); 2]] {
        let needed = solve_mrhs_bicgstab(&op, &sources, 1e-10, 1000).1.inner_matvecs;
        let st = solve_mrhs_bicgstab(&op, &sources, 1e-10, needed - 2).1;
        assert!(st.converged && st.inner_matvecs > needed - 2, "{needed}: {st:?}");
    }
}

#[test]
fn a_cycle_without_a_new_direction_ends() {
    // Without links and clover term the operator is a multiple of the identity: one vector spans the whole space.
    let mut op = DiracOp::new(&super::GaugeField::thermalized(super::Lattice::new([4; 4]), 5.8, 3, 0x68a1), 0.15, 0.0);
    op.links12_f64.iter_mut().for_each(|l| *l = [0.0; 12]);
    let mut b = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
    b[1][2][0][0] = 1.0;
    // A tolerance of 0 lets only the breakdown end a cycle.
    let (x, st) = solve_fgmres_precond(&op, &b, 24, 0.0, 30, |r, z| z.copy_from_slice(r));
    assert!(st.max_true_rel_res < 1e-15 && x.iter().flatten().flatten().flatten().all(|v| v.is_finite()), "{st:?}");
    // A preconditioner that fails from its third call on: what the first two gave is kept, and it is not asked for ever.
    let (op, mut calls) = (DiracOp::new(&super::GaugeField::thermalized(super::Lattice::new([4; 4]), 5.8, 3, 0x68a1), 0.15, 1.769), 0);
    let (_, st) = solve_fgmres_precond(&op, &b, 24, 1e-10, 5000, |r, z| { calls += 1; z.copy_from_slice(r); if calls > 2 { z[0][0][0][0] = f64::NAN } });
    assert!(calls < 6 && st.max_true_rel_res < 0.9, "{calls} {st:?}");
}
