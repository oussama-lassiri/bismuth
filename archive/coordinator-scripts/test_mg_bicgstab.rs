extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::{DiracOp, Spinor}, gauge::Rng, mg::TwoGridMg};

fn cdot(a: &[Spinor], b: &[Spinor]) -> [f64; 2] {
    let (mut r, mut i) = (0.0, 0.0);
    for s in 0..a.len() { for sp in 0..4 { for c in 0..3 {
        r += a[s][sp][c][0]*b[s][sp][c][0] + a[s][sp][c][1]*b[s][sp][c][1];
        i += a[s][sp][c][0]*b[s][sp][c][1] - a[s][sp][c][1]*b[s][sp][c][0];
    }}}
    [r, i]
}
fn cdiv(a: [f64;2], b: [f64;2]) -> [f64;2] { let d = b[0]*b[0]+b[1]*b[1]; [(a[0]*b[0]+a[1]*b[1])/d, (a[1]*b[0]-a[0]*b[1])/d] }
fn cmul(a: [f64;2], b: [f64;2]) -> [f64;2] { [a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]] }

fn apply_poly(op: &DiracOp, deg: usize, r: &[Spinor], z: &mut [Spinor]) {
    let hv = op.lat.half;
    let mut y0 = vec![[[[0.0;2];3];4]; hv];
    let mut t1 = vec![[[[0.0;2];3];4]; hv];
    let mut t2 = vec![[[[0.0;2];3];4]; hv];
    let mut t3 = vec![[[[0.0;2];3];4]; hv];
    op.apply_clover(0, true, r, &mut y0);
    z.copy_from_slice(&y0);
    for _ in 1..deg {
        op.apply_hop(1, z, &mut t1);
        op.apply_clover(1, true, &t1, &mut t2);
        op.apply_hop(0, &t2, &mut t3);
        op.apply_clover(0, true, &t3, z);
        for s in 0..hv { for sp in 0..4 { for c in 0..3 {
            z[s][sp][c][0] += y0[s][sp][c][0]; z[s][sp][c][1] += y0[s][sp][c][1];
        }}}
    }
}
fn cdot_f32(a: &[[f32;2]], b: &[[f32;2]]) -> [f64;2] {
    let (mut r, mut i) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (ar, ai, br, bi) = (x[0] as f64, x[1] as f64, y[0] as f64, y[1] as f64);
        r += ar*br + ai*bi; i += ar*bi - ai*br;
    }
    [r, i]
}
fn solve_coarse_bicg(mg: &TwoGridMg, rc: &[[f32;2]], max_mv: usize, tol_c: f64) -> Vec<[f32;2]> {
    let n = rc.len();
    let mut x = vec![[0.0f32;2]; n];
    let mut r = rc.to_vec();
    let r0 = rc.to_vec();
    let mut p = r.clone();
    let mut v = vec![[0.0f32;2]; n];
    let mut s = vec![[0.0f32;2]; n];
    let mut t = vec![[0.0f32;2]; n];
    let bn = cdot_f32(rc, rc)[0].sqrt();
    if bn == 0.0 { return x; }
    let mut rho = cdot_f32(&r0, &r);
    for _ in 0..(max_mv/2) {
        mg.apply_coarse_f32(1, &p, &mut v);
        let rv = cdot_f32(&r0, &v);
        let d = rv[0]*rv[0] + rv[1]*rv[1]; if d == 0.0 { break; }
        let al = [(rho[0]*rv[0]+rho[1]*rv[1])/d, (rho[1]*rv[0]-rho[0]*rv[1])/d];
        for i in 0..n {
            s[i] = [r[i][0] - (al[0]*v[i][0] as f64 - al[1]*v[i][1] as f64) as f32,
                    r[i][1] - (al[0]*v[i][1] as f64 + al[1]*v[i][0] as f64) as f32];
        }
        mg.apply_coarse_f32(1, &s, &mut t);
        let ts = cdot_f32(&t, &s); let tt = cdot_f32(&t, &t)[0]; if tt == 0.0 { break; }
        let om = [ts[0]/tt, ts[1]/tt];
        for i in 0..n {
            x[i][0] += (al[0]*p[i][0] as f64 - al[1]*p[i][1] as f64 + om[0]*s[i][0] as f64 - om[1]*s[i][1] as f64) as f32;
            x[i][1] += (al[0]*p[i][1] as f64 + al[1]*p[i][0] as f64 + om[0]*s[i][1] as f64 + om[1]*s[i][0] as f64) as f32;
            r[i] = [s[i][0] - (om[0]*t[i][0] as f64 - om[1]*t[i][1] as f64) as f32,
                    s[i][1] - (om[0]*t[i][1] as f64 + om[1]*t[i][0] as f64) as f32];
        }
        if cdot_f32(&r, &r)[0].sqrt() <= tol_c * bn { break; }
        let rho_new = cdot_f32(&r0, &r);
        let d1 = rho[0]*rho[0]+rho[1]*rho[1]; let d2 = om[0]*om[0]+om[1]*om[1];
        if d1 == 0.0 || d2 == 0.0 { break; }
        let q1 = [(rho_new[0]*rho[0]+rho_new[1]*rho[1])/d1, (rho_new[1]*rho[0]-rho_new[0]*rho[1])/d1];
        let q2 = [(al[0]*om[0]+al[1]*om[1])/d2, (al[1]*om[0]-al[0]*om[1])/d2];
        let bt = [q1[0]*q2[0]-q1[1]*q2[1], q1[0]*q2[1]+q1[1]*q2[0]];
        rho = rho_new;
        for i in 0..n {
            let pv0 = p[i][0] as f64 - (om[0]*v[i][0] as f64 - om[1]*v[i][1] as f64);
            let pv1 = p[i][1] as f64 - (om[0]*v[i][1] as f64 + om[1]*v[i][0] as f64);
            p[i] = [r[i][0] + (bt[0]*pv0 - bt[1]*pv1) as f32, r[i][1] + (bt[0]*pv1 + bt[1]*pv0) as f32];
        }
    }
    x
}

fn mg_poly_vcycle(mg: &TwoGridMg, op: &DiracOp, deg: usize, ci: usize, tol_c: f64, re: &[Spinor], ze: &mut [Spinor]) {
    let hv = op.lat.half;
    let mut rc = vec![[0.0f32; 2]; mg.cvol * mg.nc];
    for cid in 0..mg.cvol {
        for dof in 0..mg.nc {
            let mut s = [0.0f64; 2];
            for (li, &id) in mg.blk_sites[cid].iter().enumerate() {
                if id < hv {
                    for sp in 0..4 { for c in 0..3 {
                        let p = mg.p_basis[cid][dof][li][sp][c]; let rv = re[id][sp][c];
                        s[0] += p[0]*rv[0] + p[1]*rv[1]; s[1] += p[0]*rv[1] - p[1]*rv[0];
                    }}
                }
            }
            rc[cid * mg.nc + dof] = [s[0] as f32, s[1] as f32];
        }
    }
    let ec = solve_coarse_bicg(mg, &rc, ci, tol_c);
    for s in ze.iter_mut() { *s = [[[0.0;2];3];4]; }
    for cid in 0..mg.cvol {
        for dof in 0..mg.nc {
            let e = [ec[cid * mg.nc + dof][0] as f64, ec[cid * mg.nc + dof][1] as f64];
            for (li, &id) in mg.blk_sites[cid].iter().enumerate() {
                if id < hv {
                    for sp in 0..4 { for c in 0..3 {
                        let p = mg.p_basis[cid][dof][li][sp][c];
                        ze[id][sp][c][0] += e[0]*p[0] - e[1]*p[1];
                        ze[id][sp][c][1] += e[0]*p[1] + e[1]*p[0];
                    }}
                }
            }
        }
    }
    let mut sz = vec![[[[0.0;2];3];4]; hv];
    let mut t1 = vec![[[[0.0;2];3];4]; hv];
    let mut t2 = vec![[[[0.0;2];3];4]; hv];
    op.apply_schur_ee(ze, &mut sz, &mut t1, &mut t2);
    let mut res = vec![[[[0.0;2];3];4]; hv];
    for s in 0..hv { for sp in 0..4 { for c in 0..3 { res[s][sp][c] = [re[s][sp][c][0] - sz[s][sp][c][0], re[s][sp][c][1] - sz[s][sp][c][1]]; }}}
    let mut corr = vec![[[[0.0;2];3];4]; hv];
    apply_poly(op, deg, &res, &mut corr);
    for s in 0..hv { for sp in 0..4 { for c in 0..3 { ze[s][sp][c][0] += corr[s][sp][c][0]; ze[s][sp][c][1] += corr[s][sp][c][1]; }}}
}

// Right-preconditioned BiCGStab on S (M y) = b_tilde -> x = M y!
fn rprec_bicgstab<F: FnMut(&[Spinor], &mut [Spinor])>(op: &DiracOp, b_full: &[Spinor], mut precond: F, max_mv: usize) -> (usize, f64) {
    let hv = op.lat.half;
    let mut b_tilde = vec![[[[0.0;2];3];4]; hv];
    let mut t1 = vec![[[[0.0;2];3];4]; hv];
    let mut t2 = vec![[[[0.0;2];3];4]; hv];
    op.eo_prepare_rhs(b_full, &mut b_tilde, &mut t1);
    let bn = cdot(&b_tilde, &b_tilde)[0].sqrt();
    let mut x = vec![[[[0.0;2];3];4]; hv];
    let mut r = b_tilde.clone();
    let r0 = b_tilde.clone();
    let mut p = vec![[[[0.0;2];3];4]; hv];
    let mut ph = vec![[[[0.0;2];3];4]; hv];
    let mut v = vec![[[[0.0;2];3];4]; hv];
    let mut s = vec![[[[0.0;2];3];4]; hv];
    let mut sh = vec![[[[0.0;2];3];4]; hv];
    let mut t = vec![[[[0.0;2];3];4]; hv];
    let mut rho = [1.0, 0.0]; let mut alpha = [1.0, 0.0]; let mut omega = [1.0, 0.0];
    let mut mv = 0;
    let mut rel = 1.0;
    while mv < max_mv {
        let rho_new = cdot(&r0, &r);
        let beta = cmul(cdiv(rho_new, rho), cdiv(alpha, omega));
        rho = rho_new;
        for i in 0..hv { for sp in 0..4 { for c in 0..3 {
            let pv = [p[i][sp][c][0] - (omega[0]*v[i][sp][c][0] - omega[1]*v[i][sp][c][1]),
                      p[i][sp][c][1] - (omega[0]*v[i][sp][c][1] + omega[1]*v[i][sp][c][0])];
            p[i][sp][c] = [r[i][sp][c][0] + beta[0]*pv[0] - beta[1]*pv[1],
                           r[i][sp][c][1] + beta[0]*pv[1] + beta[1]*pv[0]];
        }}}
        precond(&p, &mut ph);
        op.apply_schur_ee(&ph, &mut v, &mut t1, &mut t2); mv += 1;
        alpha = cdiv(rho, cdot(&r0, &v));
        for i in 0..hv { for sp in 0..4 { for c in 0..3 {
            s[i][sp][c] = [r[i][sp][c][0] - (alpha[0]*v[i][sp][c][0] - alpha[1]*v[i][sp][c][1]),
                           r[i][sp][c][1] - (alpha[0]*v[i][sp][c][1] + alpha[1]*v[i][sp][c][0])];
        }}}
        rel = cdot(&s, &s)[0].sqrt() / bn;
        if rel <= 1e-10 { break; }
        precond(&s, &mut sh);
        op.apply_schur_ee(&sh, &mut t, &mut t1, &mut t2); mv += 1;
        let ts = cdot(&t, &s); let tt = cdot(&t, &t)[0];
        omega = [ts[0]/tt, ts[1]/tt];
        for i in 0..hv { for sp in 0..4 { for c in 0..3 {
            x[i][sp][c][0] += alpha[0]*ph[i][sp][c][0] - alpha[1]*ph[i][sp][c][1] + omega[0]*sh[i][sp][c][0] - omega[1]*sh[i][sp][c][1];
            x[i][sp][c][1] += alpha[0]*ph[i][sp][c][1] + alpha[1]*ph[i][sp][c][0] + omega[0]*sh[i][sp][c][1] + omega[1]*sh[i][sp][c][0];
            r[i][sp][c] = [s[i][sp][c][0] - (omega[0]*t[i][sp][c][0] - omega[1]*t[i][sp][c][1]),
                           s[i][sp][c][1] - (omega[0]*t[i][sp][c][1] + omega[1]*t[i][sp][c][0])];
        }}}
        rel = cdot(&r, &r)[0].sqrt() / bn;
        if rel <= 1e-10 { break; }
    }
    (mv, rel)
}

fn main() {
    let gf = GaugeField::thermalized(Lattice::new([16, 8, 8, 8]), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, -0.33, 1.769);
    let mut rng = Rng(0x9999);
    let b: Vec<_> = (0..op.lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect();
    for &(bdims, nvec) in &[([2,2,2,2], 8)] {
        let mg = TwoGridMg::setup(&op, bdims, nvec, 3, 0x5e70);
        for &(deg, ci, tc) in &[(4, 8, 0.12), (4, 12, 0.12), (4, 16, 0.05), (4, 24, 0.02), (2, 12, 0.12), (2, 16, 0.05)] {
            let (mv, rel) = rprec_bicgstab(&op, &b, |re, ze| mg_poly_vcycle(&mg, &op, deg, ci, tc, re, ze), 120);
            println!("RPrec-BiCGStab MG {:?} nvec={} Poly-{} ci={:2} tc={:.2}: vcycles={:3} | fused K-hops={:4} | res={:.2e}",
                     bdims, nvec, deg, ci, tc, mv, mv * (deg + 1), rel);
        }
    }
}
