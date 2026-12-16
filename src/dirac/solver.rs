//! Mixed-precision even-odd Dirac solvers (CPU):
//! - Fair optimized single-RHS `f64` outer / `f32` inner BiCGStab baseline
//! - Multi-RHS `f64` outer / `f32` inner `mRHS-BiCGStab` (`W=8` AVX2 batches, independent per-RHS locking)
//! - Right-preconditioned `FGMRES(m)` (FP64 MGS2 Gram) for SAP and Adaptive Two-Grid MG.

use super::mrhs::MrhsHalf;
use super::op::{DiracOp, Spinor};
use super::{cadd, cconj, cmul, csub, C64};
use crate::pool;
use core::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)] struct SyncPtr<T>(*mut T);
impl<T> SyncPtr<T> { #[inline(always)] fn ptr(self) -> *mut T { self.0 } }
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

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

#[inline(always)]
fn fmax_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

// Keep zero and nonfinite inputs distinct. A subnormal maximum can have
// an infinite reciprocal. The smallest normal scale still maps the least
// subnormal to 2^-52, safely above underflow when squared.
fn spinor_scale(x: &[Spinor]) -> f64 {
    let mut mx = 0.0f64;
    for s in x { for sp in s { for c in sp {
        if !c[0].is_finite() || !c[1].is_finite() { return f64::NAN; }
        mx = mx.max(c[0].abs()).max(c[1].abs());
    }}}
    if mx.is_subnormal() { f64::MIN_POSITIVE } else { mx }
}

pub fn spinor_norm2(x: &[Spinor]) -> f64 {
    x.iter().flat_map(|s| s.iter().flat_map(|c| c.iter())).map(|z| z[0]*z[0] + z[1]*z[1]).sum()
}

fn scaled_norm(x: &[Spinor]) -> f64 {
    let mx = spinor_scale(x);
    if !mx.is_finite() { return f64::NAN; }
    if mx == 0.0 { return 0.0; }
    let inv = 1.0 / mx;
    let s: f64 = x.iter().flat_map(|s| s.iter().flat_map(|c| c.iter()))
        .map(|z| { let (a, b) = (z[0]*inv, z[1]*inv); a*a + b*b }).sum();
    mx * s.sqrt()
}

pub fn true_rel_residual(op: &DiracOp, x: &[Spinor], b: &[Spinor]) -> f64 {
    assert_eq!(x.len(), op.lat.vol);
    assert_eq!(b.len(), op.lat.vol);
    let bs = spinor_scale(b);
    if bs <= f64::MIN_POSITIVE {
        let xs = spinor_scale(x);
        if xs <= f64::MIN_POSITIVE && (bs != 0. || xs != 0.) {
            // Lift before applying D so quantization of D*x cannot hide an
            // error. The common binary shift cancels in the ratio. At least
            // one scaled component is now >= 2^-52, so this recurs only once.
            let lift = |v: &[Spinor]| {
                let mut y = v.to_vec();
                for a in y.iter_mut().flatten().flatten().flatten() { *a *= 1. / f64::MIN_POSITIVE; }
                y
            };
            return true_rel_residual(op, &lift(x), &lift(b));
        }
    }
    let mut dx = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
    op.apply_full(x, &mut dx);
    let mx = fmax_nan(spinor_scale(&dx), bs);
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
    if den == 0.0 { if num == 0.0 { 0.0 } else { f64::INFINITY } } else { (num / den).sqrt() }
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
    let (v, h) = (op.lat.vol, op.lat.half);
    assert_eq!(b.len(), v, "solve_single_bicgstab: b.len() != vol");
    let mut x = vec![[[[0.0; 2]; 3]; 4]; v];
    let bmax = spinor_scale(b);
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

    while matvecs < max_iters && restarts < 12 {
        restarts += 1;
        op.apply_schur_ee(&xe, &mut re64, &mut tmp_o, &mut tmp_o2);
        for i in 0..h { for sp in 0..4 { for co in 0..3 {
            re64[i][sp][co] = csub(bt[i][sp][co], re64[i][sp][co]);
        }}}
        let scale = scaled_norm(&re64);
        let rel = scale / bn_den;
        if !rel.is_finite() || rel <= tol * 0.5 || scale == 0.0 { break; }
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
            if rho_new[0].hypot(rho_new[1]) < 1e-30 { break; }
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
            if r0v[0].hypot(r0v[1]) < 1e-30 { break; }
            alpha = cdiv(rho_new, r0v);
            for i in 0..h { for k in (0..24).step_by(2) {
                s[i][k] = (r[i][k] as f64 - (alpha[0]*vv[i][k] as f64 - alpha[1]*vv[i][k+1] as f64)) as f32;
                s[i][k+1] = (r[i][k+1] as f64 - (alpha[0]*vv[i][k+1] as f64 + alpha[1]*vv[i][k] as f64)) as f32;
            }}
            if norm2_f32_single(&s).sqrt() <= inner_target {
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
            if tt < 1e-30 { break; }
            omega = [ts[0] / tt, ts[1] / tt];
            for i in 0..h { for k in (0..24).step_by(2) {
                dx[i][k] = (dx[i][k] as f64 + alpha[0]*p[i][k] as f64 - alpha[1]*p[i][k+1] as f64 + omega[0]*s[i][k] as f64 - omega[1]*s[i][k+1] as f64) as f32;
                dx[i][k+1] = (dx[i][k+1] as f64 + alpha[0]*p[i][k+1] as f64 + alpha[1]*p[i][k] as f64 + omega[0]*s[i][k+1] as f64 + omega[1]*s[i][k] as f64) as f32;
                r[i][k] = (s[i][k] as f64 - (omega[0]*t[i][k] as f64 - omega[1]*t[i][k+1] as f64)) as f32;
                r[i][k+1] = (s[i][k+1] as f64 - (omega[0]*t[i][k+1] as f64 + omega[1]*t[i][k] as f64)) as f32;
            }}
            rho = rho_new;
            if norm2_f32_single(&r).sqrt() <= inner_target || omega[0].hypot(omega[1]) < 1e-30 { break; }
        }
        for i in 0..h { for k in 0..24 {
            xe[i][k/6][(k%6)/2][k%2] += scale * dx[i][k] as f64;
        }}
    }
    op.eo_reconstruct_x(&b_sc[h..], &xe, &mut x, &mut tmp_o);
    for s in &mut x { for sp in s { for c in sp { c[0] *= bmax; c[1] *= bmax; } } }
    let true_res = true_rel_residual(op, &x, b);
    (x, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: true_res, converged: true_res.is_finite() && true_res <= tol })
}

fn dot_mrhs<const W: usize>(a: &[MrhsHalf<f32, W>], b: &[MrhsHalf<f32, W>], r_cnt: usize) -> Vec<C64> {
    let h = a[0].half;
    let chunk = 256usize;
    // A one-chunk reduction has no parallel work to expose.  Running it on
    // the caller avoids publishing a pool job whose other participants can
    // only contend for an already-claimed chunk.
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
            // SAFETY: every chunk index is claimed once, so these flat
            // partial slices are disjoint while workers fill them.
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
    for ci in 0..nchunks { for r in 0..r_cnt {
        sum[r][0] += partials[ci * stride + r][0];
        sum[r][1] += partials[ci * stride + r][1];
    }}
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
            // SAFETY: each claimed chunk owns one disjoint partial slice.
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

#[inline]
fn mrhs_site_span(h: usize, nthr: usize, chunk: usize) -> usize {
    let nthr = nthr.max(1);
    if h == 0 || nthr == 1 { return h }
    let (full, tail) = (h / chunk, h % chunk);
    if full < nthr { return chunk.min(h).max(tail) }
    let (waves, extra) = (full / nthr, full % nthr);
    let full_span = (waves + usize::from(extra != 0)) * chunk;
    if tail == 0 { full_span } else { full_span.max(waves * chunk + tail) }
}

#[inline]
fn mrhs_site_chunk(h: usize, nthr: usize) -> usize {
    if h <= 256 || nthr <= 1 { return 256 }
    // The pool claims equal-sized jobs dynamically.  Minimize its predicted
    // critical path over SIMD-friendly candidates; on a tie, take the larger
    // chunk to reduce atomic claims and dispatch overhead.
    let mut best = 128usize;
    let mut best_span = mrhs_site_span(h, nthr, best);
    for chunk in [192usize, 256] {
        let span = mrhs_site_span(h, nthr, chunk);
        if span < best_span || (span == best_span && chunk > best) {
            best = chunk;
            best_span = span;
        }
    }
    best
}

#[inline]
fn mrhs_site_workers(h: usize, requested: usize, chunk: usize) -> usize {
    if h <= 256 { 1 } else { requested.max(1).min(h.div_ceil(chunk)) }
}

fn par_mrhs_sites<F: Fn(usize, usize) + Sync>(h: usize, f: F) {
    let requested = if h > 256 { pool::threads() } else { 1 };
    let chunk = mrhs_site_chunk(h, requested);
    let nthr = mrhs_site_workers(h, requested, chunk);
    let next = AtomicUsize::new(0);
    pool::run(nthr, &|| {
        loop {
            let s0 = next.fetch_add(chunk, Ordering::Relaxed);
            if s0 >= h { break; }
            f(s0, (s0 + chunk).min(h));
        }
    });
}

trait F32Schur<const W: usize> {
    fn apply(op: &DiracOp, x: &[MrhsHalf<f32, W>], y: &mut [MrhsHalf<f32, W>], t: &mut [MrhsHalf<f32, W>]);
}
impl F32Schur<8> for DiracOp {
    fn apply(op: &DiracOp, x: &[MrhsHalf<f32, 8>], y: &mut [MrhsHalf<f32, 8>], t: &mut [MrhsHalf<f32, 8>]) { op.apply_schur_batch_f32(x, y, t); }
}
impl F32Schur<4> for DiracOp {
    fn apply(op: &DiracOp, x: &[MrhsHalf<f32, 4>], y: &mut [MrhsHalf<f32, 4>], t: &mut [MrhsHalf<f32, 4>]) {
        assert_eq!(x.len(), 1); op.apply_schur_f32_w4(&x[0], &mut y[0], &mut t[0]);
    }
}

/// Multi-RHS even-odd mixed-precision BiCGStab using compact W=4 tiles for up to four sources.
/// Guarantees exact unpreconditioned f64 residual `<= tol` for EVERY individual RHS.
pub fn solve_mrhs_bicgstab(op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize) -> (Vec<Vec<Spinor>>, SolveStats) {
    if bs.len() <= 4 { solve_mrhs_impl::<4>(op, bs, tol, max_iters) }
    else { solve_mrhs_impl::<8>(op, bs, tol, max_iters) }
}

fn solve_mrhs_impl<const W: usize>(op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize) -> (Vec<Vec<Spinor>>, SolveStats)
where DiracOp: F32Schur<W>
{
    let nrhs = bs.len();
    let (v, h) = (op.lat.vol, op.lat.half);
    if nrhs == 0 {
        return (Vec::new(), SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: 0.0, converged: true });
    }
    let zeros = || vec![vec![[[[0.0; 2]; 3]; 4]; v]; nrhs];
    if !tol.is_finite() || tol < 0.0 {
        return (zeros(), SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
    }
    let mut bmaxs = vec![0.0f64; nrhs];
    let mut b_sc = zeros();
    for r in 0..nrhs {
        assert_eq!(bs[r].len(), v, "solve_mrhs_bicgstab: bs[{r}].len() != vol");
        let bm = spinor_scale(&bs[r]);
        if !bm.is_finite() {
            return (zeros(), SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
        }
        bmaxs[r] = bm;
        if bm > 0.0 {
            let inv = 1.0 / bm;
            for i in 0..v { for sp in 0..4 { for co in 0..3 {
                b_sc[r][i][sp][co] = [bs[r][i][sp][co][0]*inv, bs[r][i][sp][co][1]*inv];
            }}}
        }
    }
    let nb = (nrhs + W - 1) / W;
    let mut xes = vec![vec![[[[0.0; 2]; 3]; 4]; h]; nrhs];
    let mut bts = vec![vec![[[[0.0; 2]; 3]; 4]; h]; nrhs];
    let mut tmp_o = vec![[[[0.0;2];3];4]; h];
    let mut bns = vec![0.0; nrhs];
    let mut active = vec![true; nrhs];
    for r in 0..nrhs {
        if bmaxs[r] == 0.0 { active[r] = false; bns[r] = 1.0; continue; }
        op.eo_prepare_rhs(&b_sc[r], &mut bts[r], &mut tmp_o);
        let bn = scaled_norm(&bts[r]);
        if !bn.is_finite() {
            return (zeros(), SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: f64::NAN, converged: false });
        }
        bns[r] = bn.max(1e-300);
    }

    let mk = || -> Vec<MrhsHalf<f32, W>> { (0..nb).map(|_| MrhsHalf::<f32, W>::zeros(h)).collect() };
    let (mut r_v, mut r0_v, mut p_v, mut vv_v, mut s_v, mut t_v, mut dx_v, mut to_v) = (mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk());
    let (mut x64, mut y64, mut o64) = (MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h));
    let mut re64 = vec![vec![[[[0.0;2];3];4]; h]; nrhs];
    let (mut matvecs, mut restarts) = (0usize, 0usize);

    while matvecs < max_iters && restarts < 12 && active.iter().any(|&a| a) {
        restarts += 1;
        let mut scales = vec![1.0; nrhs];
        let mut max_rel = 0.0f64;
        // 24-core AVX2 f64 W=4 outer Schur residual!
        for b0 in (0..nrhs).step_by(4) {
            let lim = (nrhs - b0).min(4);
            if (0..lim).all(|k| !active[b0 + k]) { continue; }
            let xrefs: Vec<&[Spinor]> = (0..lim).map(|k| xes[b0 + k].as_slice()).collect();
            x64.pack_from(&xrefs);
            op.apply_schur_f64_w4(&x64, &mut y64, &mut o64);
            let mut rmut: Vec<&mut [Spinor]> = re64[b0..b0 + lim].iter_mut().map(|v| v.as_mut_slice()).collect();
            y64.unpack_to(&mut rmut);
        }
        let mut any_nonfinite = false;
        for r in 0..nrhs {
            if !active[r] { continue; }
            for i in 0..h { for sp in 0..4 { for co in 0..3 {
                re64[r][i][sp][co] = csub(bts[r][i][sp][co], re64[r][i][sp][co]);
            }}}
            let sc = scaled_norm(&re64[r]);
            let rel = sc / bns[r];
            if !rel.is_finite() { any_nonfinite = true; break; }
            if rel <= tol * 0.5 || sc == 0.0 { active[r] = false; scales[r] = 0.0; }
            else { scales[r] = sc; max_rel = fmax_nan(max_rel, rel); }
        }
        if any_nonfinite || active.iter().all(|&a| !a) { break; }

        // Pack scaled residuals into compact SIMD tiles.
        for ti in 0..nb {
            let br = ti * W; let lim = (nrhs - br).min(W);
            r_v[ti].data.fill(0.0); r0_v[ti].data.fill(0.0); p_v[ti].data.fill(0.0); vv_v[ti].data.fill(0.0); dx_v[ti].data.fill(0.0);
            for l in 0..lim {
                let r = br + l;
                if !active[r] { continue; }
                let inv_sc = 1.0 / scales[r];
                for s in 0..h {
                    let off = s * 24 * W;
                    for sp in 0..4 { for co in 0..3 {
                        let k = (sp*3 + co)*2;
                        let z = re64[r][s][sp][co];
                        let (vr, vi) = ((z[0]*inv_sc) as f32, (z[1]*inv_sc) as f32);
                        r_v[ti].data[off + k*W + l] = vr; r0_v[ti].data[off + k*W + l] = vr;
                        r_v[ti].data[off + (k+1)*W + l] = vi; r0_v[ti].data[off + (k+1)*W + l] = vi;
                    }}
                }
            }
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
                if rho_new[r][0].hypot(rho_new[r][1]) < 1e-30 { inner_act[r] = false; continue; }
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
                        let off = s * 24 * W;
                        for kc in 0..12 {
                            let (ro, io) = (off + kc*2*W, off + (kc*2+1)*W);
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
            <DiracOp as F32Schur<W>>::apply(op, &p_v, &mut vv_v, &mut to_v);
            matvecs += 1;
            let r0v = dot_mrhs(&r0_v, &vv_v, nrhs);
            for r in 0..nrhs {
                if !inner_act[r] { alpha[r] = [0.0, 0.0]; continue; }
                if r0v[r][0].hypot(r0v[r][1]) < 1e-30 { inner_act[r] = false; alpha[r] = [0.0, 0.0]; continue; }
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
                        let off = s * 24 * W;
                        for kc in 0..12 {
                            let (ro, io) = (off + kc*2*W, off + (kc*2+1)*W);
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
                if inner_act[r] && sn[r].sqrt() > inner_target { need_t = true; }
            }
            if !need_t {
                let dx_ptrs: Vec<SyncPtr<f32>> = dx_v.iter_mut().map(|v| SyncPtr(v.data.as_mut_ptr())).collect();
                let p_ptrs: Vec<SyncPtr<f32>> = p_v.iter().map(|v| SyncPtr(v.data.as_ptr() as *mut f32)).collect();
                par_mrhs_sites(h, |s0, s1| {
                    for ti in 0..nb {
                        let br = ti * W; let lim = (nrhs - br).min(W);
                        let (dxp, pp) = (dx_ptrs[ti].ptr(), p_ptrs[ti].ptr());
                        for s in s0..s1 { let off = s * 24 * W; for kc in 0..12 {
                            let (ro, io) = (off + kc*2*W, off + (kc*2+1)*W);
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
            <DiracOp as F32Schur<W>>::apply(op, &s_v, &mut t_v, &mut to_v);
            matvecs += 1;
            let ts = dot_mrhs(&t_v, &s_v, nrhs);
            let tt = norm2_mrhs(&t_v, nrhs);
            for r in 0..nrhs {
                if !inner_act[r] { omega[r] = [0.0, 0.0]; continue; }
                if sn[r].sqrt() <= inner_target || tt[r] < 1e-30 { omega[r] = [0.0, 0.0]; }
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
                    for s in s0..s1 { let off = s * 24 * W; for kc in 0..12 {
                        let (ro, io) = (off + kc*2*W, off + (kc*2+1)*W);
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
                if rn[r].sqrt() <= inner_target || omega[r][0].hypot(omega[r][1]) < 1e-30 { inner_act[r] = false; }
            }
            if inner_act.iter().all(|&a| !a) { break; }
        }
        // Unpack f32 increments back into exact f64 solution xes
        for ti in 0..nb {
            let br = ti * W; let lim = (nrhs - br).min(W);
            for l in 0..lim {
                let r = br + l; if !active[r] { continue; }
                let sc = scales[r];
                for s in 0..h { let off = s * 24 * W; for sp in 0..4 { for co in 0..3 {
                    let k = (sp*3 + co)*2;
                    xes[r][s][sp][co][0] += sc * dx_v[ti].data[off + k*W + l] as f64;
                    xes[r][s][sp][co][1] += sc * dx_v[ti].data[off + (k+1)*W + l] as f64;
                }}}
            }
        }
    }

    // Reconstruct into the scaled input. Only its odd half is still needed,
    // and the last outer residual is dead. Zero sources are already zero.
    let mut xs = b_sc;
    let mut max_true = 0.0f64;
    for r in 0..nrhs {
        if bmaxs[r] > 0.0 {
            re64[r].copy_from_slice(&xs[r][h..]);
            op.eo_reconstruct_x(&re64[r], &xes[r], &mut xs[r], &mut tmp_o);
            let bm = bmaxs[r];
            for s in &mut xs[r] { for sp in s { for c in sp { c[0] *= bm; c[1] *= bm; } } }
        }
        max_true = fmax_nan(max_true, true_rel_residual(op, &xs[r], &bs[r]));
    }
    (xs, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: max_true, converged: max_true.is_finite() && max_true <= tol })
}

#[test]
fn mrhs_dot_reduces_chunks_in_fixed_index_order() {
    let h = 1024;
    let (mut a, mut b) = (MrhsHalf::<f32, 8>::zeros(h), MrhsHalf::<f32, 8>::zeros(h));
    for (site, av, bv) in [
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

#[test]
fn mrhs_site_chunks_balance_six_way_work_without_small_case_regression() {
    for (h, expected_chunk, expected_jobs, expected_workers) in [
        (256usize, 256usize, 1usize, 1usize),
        (512, 128, 4, 4),
        (768, 128, 6, 6),
        (1024, 192, 6, 6),
        (1216, 256, 5, 5),
        (1536, 256, 6, 6),
        (2048, 192, 11, 6),
        (4096, 256, 16, 6),
    ] {
        let chunk = mrhs_site_chunk(h, 6);
        assert_eq!(chunk, expected_chunk, "half volume {h}");
        assert_eq!(h.div_ceil(chunk), expected_jobs, "half volume {h}");
        assert_eq!(mrhs_site_workers(h, 6, chunk), expected_workers,
                   "half volume {h}");
        assert_eq!(chunk % 64, 0);
        assert!((128..=256).contains(&chunk));
    }
    assert_eq!(mrhs_site_chunk(4096, 1), 256);

    for nthr in [2usize, 4, 6, 8, 24, 64] {
        for h in 257usize..=4096 {
            let chosen = mrhs_site_chunk(h, nthr);
            let chosen_span = mrhs_site_span(h, nthr, chosen);
            let workers = mrhs_site_workers(h, nthr, chosen);
            assert!((1..=nthr).contains(&workers));
            assert!(workers <= h.div_ceil(chosen));
            for candidate in [128usize, 192, 256] {
                let span = mrhs_site_span(h, nthr, candidate);
                assert!(chosen_span < span || (chosen_span == span && chosen >= candidate),
                        "h={h} threads={nthr} chosen={chosen} candidate={candidate}");
            }
        }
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
    let (v_vol, h) = (op.lat.vol, op.lat.half);
    assert_eq!(b.len(), v_vol, "solve_fgmres_precond: b.len() != vol");
    let mut x = vec![[[[0.0; 2]; 3]; 4]; v_vol];
    let bmax = spinor_scale(b);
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
    while matvecs < max_outer && restarts < 30 {
        restarts += 1;
        op.apply_schur_ee(&xe, &mut r, &mut tmp_o, &mut tmp_o2);
        for i in 0..h { for sp in 0..4 { for co in 0..3 { r[i][sp][co] = csub(bt[i][sp][co], r[i][sp][co]); } } }
        let beta0 = scaled_norm(&r);
        if !beta0.is_finite() || beta0 / bn_den <= tol * 0.5 || beta0 == 0.0 { break; }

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
            if h_next > 1e-14 {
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
            if r_len > 1e-30 {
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
            if g_rhs[j+1][0].hypot(g_rhs[j+1][1]) / bn_den <= tol * 0.4 { break; }
        }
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
    let true_res = true_rel_residual(op, &x, b);
    (x, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: true_res, converged: true_res.is_finite() && true_res <= tol })
}

#[test]
fn mrhs_reconstruction_preserves_zero_sources_and_error_returns() {
    use crate::dirac::{GaugeField, Lattice};
    let lat = Lattice::new([4; 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 3, 0x68a1);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let zero = vec![[[[0.; 2]; 3]; 4]; lat.vol];
    let mut bs = vec![zero.clone(); 3];
    bs[0][lat.half+1][0][2] = [3., -2.];
    bs[2][1][2][0] = [1e-60, -4e-60];
    let (xs, st) = solve_mrhs_bicgstab(&op, &bs, 1e-10, 500);
    assert!(st.converged);
    assert_eq!(xs[1], zero);
    for r in [0, 2] { assert!(true_rel_residual(&op, &xs[r], &bs[r]) <= 1e-10); }

    bs[2][0][0][0][1] = f64::NAN;
    let (failed, st) = solve_mrhs_bicgstab(&op, &bs, 1e-10, 500);
    assert!(!st.converged && st.max_true_rel_res.is_nan());
    assert!(failed.iter().all(|x| *x == zero));
}

#[test]
fn subnormal_sources_keep_finite_residuals() {
    use crate::dirac::{GaugeField, Lattice};
    let lat = Lattice::new([4; 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 3, 0x68a1);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let zero = vec![[[[0.; 2]; 3]; 4]; lat.vol];
    let mut b = zero.clone();
    b[1][2][0][0] = f64::from_bits(1);
    assert_eq!(true_rel_residual(&op, &zero, &b), 1.);
    assert_eq!(scaled_norm(&b), f64::from_bits(1));
    assert!(!solve_single_bicgstab(&op, &b, 1e-10, 500).1.converged);

    b[1][2][0][0] = f64::from_bits(1 << 44);
    assert_eq!(true_rel_residual(&op, &zero, &b), 1.);
    let (xs, multi) = solve_mrhs_bicgstab(&op, &[b.clone(), zero.clone()], 1e-10, 500);
    assert_eq!(xs[1], zero);
    let (_, single) = solve_single_bicgstab(&op, &b, 1e-10, 500);
    let (_, gmres) = solve_fgmres_precond(&op, &b, 24, 1e-10, 500, |x, y| y.copy_from_slice(x));
    for stats in [single, multi, gmres] {
        assert!(stats.converged && stats.max_true_rel_res <= 1e-10);
    }
}
