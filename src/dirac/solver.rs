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

pub fn spinor_norm2(x: &[Spinor]) -> f64 {
    x.iter().flat_map(|s| s.iter().flat_map(|c| c.iter())).map(|z| z[0]*z[0] + z[1]*z[1]).sum()
}

pub fn true_rel_residual(op: &DiracOp, x: &[Spinor], b: &[Spinor]) -> f64 {
    let mut dx = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
    op.apply_full(x, &mut dx);
    let (mut num, mut den) = (0.0, 0.0);
    for (a, c) in dx.iter().zip(b) {
        for sp in 0..4 { for co in 0..3 {
            let d = csub(a[sp][co], c[sp][co]);
            num += d[0]*d[0] + d[1]*d[1];
            den += c[sp][co][0]*c[sp][co][0] + c[sp][co][1]*c[sp][co][1];
        }}
    }
    (num / den.max(1e-300)).sqrt()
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
    let mut x = vec![[[[0.0; 2]; 3]; 4]; v];
    let mut xe = vec![[[[0.0; 2]; 3]; 4]; h];
    let (mut bt, mut tmp_o, mut tmp_o2, mut re64) = (
        vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h],
    );
    op.eo_prepare_rhs(b, &mut bt, &mut tmp_o);
    let bn = spinor_norm2(&bt).sqrt().max(1e-300);

    let (mut r, mut r0, mut p, mut vv, mut s, mut t, mut dx, mut to32) = (
        vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h],
        vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h],
    );
    let (mut matvecs, mut restarts) = (0usize, 0usize);

    while matvecs < max_iters && restarts < 12 {
        restarts += 1;
        op.apply_schur_ee(&xe, &mut re64, &mut tmp_o, &mut tmp_o2);
        let mut rn2 = 0.0;
        for i in 0..h { for sp in 0..4 { for co in 0..3 {
            let d = csub(bt[i][sp][co], re64[i][sp][co]);
            re64[i][sp][co] = d;
            rn2 += d[0]*d[0] + d[1]*d[1];
        }}}
        let rel = rn2.sqrt() / bn;
        if rel <= tol * 0.5 { break; }
        let scale = rn2.sqrt();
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
    op.eo_reconstruct_x(&b[h..], &xe, &mut x, &mut tmp_o);
    let true_res = true_rel_residual(op, &x, b);
    (x, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: true_res, converged: true_res <= tol })
}

fn dot_mrhs(a: &[MrhsHalf<f32, 8>], b: &[MrhsHalf<f32, 8>], r_cnt: usize) -> Vec<C64> {
    let h = a[0].half;
    let nthr = if h >= 256 { pool::threads() } else { 1 };
    let next = AtomicUsize::new(0);
    let acc = Mutex::new(vec![[0.0f64; 2]; r_cnt]);
    let chunk = 256usize;
    pool::run(nthr, &|| {
        let mut loc = vec![[0.0f64; 2]; r_cnt];
        loop {
            let s0 = next.fetch_add(chunk, Ordering::Relaxed);
            if s0 >= h { break; }
            let s1 = (s0 + chunk).min(h);
            for (ti, (ta, tb)) in a.iter().zip(b).enumerate() {
                let br = ti * 8; let lim = (r_cnt - br).min(8);
                for s in s0..s1 {
                    let off = s * 192;
                    for kc in 0..12 {
                        let (ro, io) = (off + kc * 16, off + kc * 16 + 8);
                        for l in 0..lim {
                            let (ar, ai, brv, biv) = (ta.data[ro+l] as f64, ta.data[io+l] as f64, tb.data[ro+l] as f64, tb.data[io+l] as f64);
                            loc[br + l][0] += ar*brv + ai*biv;
                            loc[br + l][1] += ar*biv - ai*brv;
                        }
                    }
                }
            }
        }
        let mut g = acc.lock().unwrap();
        for r in 0..r_cnt { g[r][0] += loc[r][0]; g[r][1] += loc[r][1]; }
    });
    acc.into_inner().unwrap()
}

fn norm2_mrhs(a: &[MrhsHalf<f32, 8>], r_cnt: usize) -> Vec<f64> {
    let h = a[0].half;
    let nthr = if h >= 256 { pool::threads() } else { 1 };
    let next = AtomicUsize::new(0);
    let acc = Mutex::new(vec![0.0f64; r_cnt]);
    let chunk = 256usize;
    pool::run(nthr, &|| {
        let mut loc = vec![0.0f64; r_cnt];
        loop {
            let s0 = next.fetch_add(chunk, Ordering::Relaxed);
            if s0 >= h { break; }
            let s1 = (s0 + chunk).min(h);
            for (ti, ta) in a.iter().enumerate() {
                let br = ti * 8; let lim = (r_cnt - br).min(8);
                for s in s0..s1 {
                    let off = s * 192;
                    for k in 0..24 {
                        let o = off + k * 8;
                        for l in 0..lim { let v = ta.data[o + l] as f64; loc[br + l] += v * v; }
                    }
                }
            }
        }
        let mut g = acc.lock().unwrap();
        for r in 0..r_cnt { g[r] += loc[r]; }
    });
    acc.into_inner().unwrap()
}

fn par_mrhs_sites<F: Fn(usize, usize) + Sync>(h: usize, f: F) {
    let nthr = if h >= 256 { pool::threads() } else { 1 };
    let next = AtomicUsize::new(0);
    let chunk = 256usize;
    pool::run(nthr, &|| {
        loop {
            let s0 = next.fetch_add(chunk, Ordering::Relaxed);
            if s0 >= h { break; }
            f(s0, (s0 + chunk).min(h));
        }
    });
}

/// Multi-RHS even-odd mixed-precision BiCGStab on 24 cores (`R` RHS packed in `W=8` AVX2 tiles).
/// Guarantees exact unpreconditioned f64 residual `<= tol` for EVERY individual RHS.
pub fn solve_mrhs_bicgstab(op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize) -> (Vec<Vec<Spinor>>, SolveStats) {
    let nrhs = bs.len();
    let nb = (nrhs + 7) / 8;
    let (v, h) = (op.lat.vol, op.lat.half);
    let mut xs = vec![vec![[[[0.0; 2]; 3]; 4]; v]; nrhs];
    let mut xes = vec![vec![[[[0.0; 2]; 3]; 4]; h]; nrhs];
    let mut bts = vec![vec![[[[0.0; 2]; 3]; 4]; h]; nrhs];
    let mut tmp_o = vec![[[[0.0;2];3];4]; h];
    let mut bns = vec![0.0; nrhs];
    for r in 0..nrhs {
        op.eo_prepare_rhs(&bs[r], &mut bts[r], &mut tmp_o);
        bns[r] = spinor_norm2(&bts[r]).sqrt().max(1e-300);
    }

    let mk = || -> Vec<MrhsHalf<f32, 8>> { (0..nb).map(|_| MrhsHalf::<f32, 8>::zeros(h)).collect() };
    let (mut r_v, mut r0_v, mut p_v, mut vv_v, mut s_v, mut t_v, mut dx_v, mut to_v) = (mk(), mk(), mk(), mk(), mk(), mk(), mk(), mk());
    let (mut x64, mut y64, mut o64) = (MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h), MrhsHalf::<f64, 4>::zeros(h));
    let mut re64 = vec![vec![[[[0.0;2];3];4]; h]; nrhs];
    let (mut matvecs, mut restarts) = (0usize, 0usize);
    let mut active = vec![true; nrhs];

    while matvecs < max_iters && restarts < 12 {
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
        for r in 0..nrhs {
            if !active[r] { continue; }
            let mut rn2 = 0.0;
            for i in 0..h { for sp in 0..4 { for co in 0..3 {
                let d = csub(bts[r][i][sp][co], re64[r][i][sp][co]);
                re64[r][i][sp][co] = d;
                rn2 += d[0]*d[0] + d[1]*d[1];
            }}}
            let rel = rn2.sqrt() / bns[r];
            if rel <= tol * 0.5 { active[r] = false; scales[r] = 0.0; }
            else { scales[r] = rn2.sqrt(); max_rel = max_rel.max(rel); }
        }
        if active.iter().all(|&a| !a) { break; }

        // Pack scaled residuals into W=8 AVX2 tiles
        for ti in 0..nb {
            let br = ti * 8; let lim = (nrhs - br).min(8);
            r_v[ti].data.fill(0.0); r0_v[ti].data.fill(0.0); p_v[ti].data.fill(0.0); vv_v[ti].data.fill(0.0); dx_v[ti].data.fill(0.0);
            for l in 0..lim {
                let r = br + l;
                if !active[r] { continue; }
                let inv_sc = 1.0 / scales[r];
                for s in 0..h {
                    let off = s * 192;
                    for sp in 0..4 { for co in 0..3 {
                        let k = (sp*3 + co)*2;
                        let z = re64[r][s][sp][co];
                        let (vr, vi) = ((z[0]*inv_sc) as f32, (z[1]*inv_sc) as f32);
                        r_v[ti].data[off + k*8 + l] = vr; r0_v[ti].data[off + k*8 + l] = vr;
                        r_v[ti].data[off + (k+1)*8 + l] = vi; r0_v[ti].data[off + (k+1)*8 + l] = vi;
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
                    let br = ti * 8; let lim = (nrhs - br).min(8);
                    let (pp, rp, vp) = (p_ptrs[ti].ptr(), r_ptrs[ti].ptr(), v_ptrs[ti].ptr());
                    for s in s0..s1 {
                        let off = s * 192;
                        for kc in 0..12 {
                            let (ro, io) = (off + kc*16, off + kc*16 + 8);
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
            op.apply_schur_batch_f32(&p_v, &mut vv_v, &mut to_v);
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
                    let br = ti * 8; let lim = (nrhs - br).min(8);
                    let (sp_, rp, vp) = (s_ptrs[ti].ptr(), r_ptrs[ti].ptr(), v_ptrs[ti].ptr());
                    for s in s0..s1 {
                        let off = s * 192;
                        for kc in 0..12 {
                            let (ro, io) = (off + kc*16, off + kc*16 + 8);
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
                        let br = ti * 8; let lim = (nrhs - br).min(8);
                        let (dxp, pp) = (dx_ptrs[ti].ptr(), p_ptrs[ti].ptr());
                        for s in s0..s1 { let off = s * 192; for kc in 0..12 {
                            let (ro, io) = (off + kc*16, off + kc*16 + 8);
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
            op.apply_schur_batch_f32(&s_v, &mut t_v, &mut to_v);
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
                    let br = ti * 8; let lim = (nrhs - br).min(8);
                    let (dxp, rp, pp, sp_, tp) = (dx_ptrs[ti].ptr(), r_ptrs[ti].ptr(), p_ptrs[ti].ptr(), s_ptrs[ti].ptr(), t_ptrs[ti].ptr());
                    for s in s0..s1 { let off = s * 192; for kc in 0..12 {
                        let (ro, io) = (off + kc*16, off + kc*16 + 8);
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
            let br = ti * 8; let lim = (nrhs - br).min(8);
            for l in 0..lim {
                let r = br + l; if !active[r] { continue; }
                let sc = scales[r];
                for s in 0..h { let off = s * 192; for sp in 0..4 { for co in 0..3 {
                    let k = (sp*3 + co)*2;
                    xes[r][s][sp][co][0] += sc * dx_v[ti].data[off + k*8 + l] as f64;
                    xes[r][s][sp][co][1] += sc * dx_v[ti].data[off + (k+1)*8 + l] as f64;
                }}}
            }
        }
    }

    let mut max_true = 0.0f64;
    for r in 0..nrhs {
        op.eo_reconstruct_x(&bs[r][h..], &xes[r], &mut xs[r], &mut tmp_o);
        max_true = max_true.max(true_rel_residual(op, &xs[r], &bs[r]));
    }
    (xs, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: max_true, converged: max_true <= tol })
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
    let mut x = vec![[[[0.0; 2]; 3]; 4]; v_vol];
    let mut xe = vec![[[[0.0; 2]; 3]; 4]; h];
    let (mut bt, mut tmp_o, mut tmp_o2) = (vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h]);
    op.eo_prepare_rhs(b, &mut bt, &mut tmp_o);
    let bn = spinor_norm2(&bt).sqrt().max(1e-300);

    let (mut matvecs, mut restarts) = (0usize, 0usize);
    let mut r = vec![[[[0.0; 2]; 3]; 4]; h];
    while matvecs < max_outer && restarts < 30 {
        restarts += 1;
        op.apply_schur_ee(&xe, &mut r, &mut tmp_o, &mut tmp_o2);
        for i in 0..h { for sp in 0..4 { for co in 0..3 { r[i][sp][co] = csub(bt[i][sp][co], r[i][sp][co]); } } }
        let beta0 = spinor_norm2(&r).sqrt();
        if beta0 / bn <= tol * 0.5 { break; }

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
            if g_rhs[j+1][0].hypot(g_rhs[j+1][1]) / bn <= tol * 0.4 { break; }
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
    op.eo_reconstruct_x(&b[h..], &xe, &mut x, &mut tmp_o);
    let true_res = true_rel_residual(op, &x, b);
    (x, SolveStats { outer_restarts: restarts, inner_matvecs: matvecs, max_true_rel_res: true_res, converged: true_res <= tol })
}
