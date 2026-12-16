extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::{DiracOp, Spinor}, gauge::Rng, mg::TwoGridMg, solver::solve_fgmres_precond};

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

fn apply_k(op: &DiracOp, x: &[Spinor], y: &mut [Spinor], t1: &mut [Spinor], t2: &mut [Spinor], t3: &mut [Spinor]) {
    op.apply_hop(1, x, t1);
    op.apply_clover(1, true, t1, t2);
    op.apply_hop(0, t2, t3);
    op.apply_clover(0, true, t3, y);
}

fn test_poly_bicg(op: &DiracOp, b_full: &[Spinor], deg: usize) {
    let hv = op.lat.half;
    let mut b_tilde = vec![[[[0.0;2];3];4]; hv];
    let mut t1 = vec![[[[0.0;2];3];4]; hv];
    let mut t2 = vec![[[[0.0;2];3];4]; hv];
    let mut t3 = vec![[[[0.0;2];3];4]; hv];
    op.eo_prepare_rhs(b_full, &mut b_tilde, &mut t1);
    let mut rhs = vec![[[[0.0;2];3];4]; hv];
    op.apply_clover(0, true, &b_tilde, &mut rhs); // solve (I - K^deg) y = A_ee^{-1} b_tilde
    let bn = cdot(&rhs, &rhs)[0].sqrt();
    let mut x = vec![[[[0.0;2];3];4]; hv];
    let mut r = rhs.clone();
    let r0 = rhs.clone();
    let mut p = vec![[[[0.0;2];3];4]; hv];
    let mut v = vec![[[[0.0;2];3];4]; hv];
    let mut s = vec![[[[0.0;2];3];4]; hv];
    let mut t = vec![[[[0.0;2];3];4]; hv];
    let mut tmp = vec![[[[0.0;2];3];4]; hv];
    let mut rho = [1.0, 0.0]; let mut alpha = [1.0, 0.0]; let mut omega = [1.0, 0.0];
    let mut apply_op = |inp: &[Spinor], out: &mut [Spinor]| {
        tmp.copy_from_slice(inp);
        for _ in 0..deg { apply_k(op, &tmp, out, &mut t1, &mut t2, &mut t3); tmp.copy_from_slice(out); }
        for i in 0..hv { for sp in 0..4 { for c in 0..3 {
            out[i][sp][c] = [inp[i][sp][c][0] - tmp[i][sp][c][0], inp[i][sp][c][1] - tmp[i][sp][c][1]];
        }}}
    };
    let mut mv = 0;
    for _ in 0..400 {
        let rho_new = cdot(&r0, &r);
        let beta = cmul(cdiv(rho_new, rho), cdiv(alpha, omega));
        rho = rho_new;
        for i in 0..hv { for sp in 0..4 { for c in 0..3 {
            let pv = [p[i][sp][c][0] - (omega[0]*v[i][sp][c][0] - omega[1]*v[i][sp][c][1]),
                      p[i][sp][c][1] - (omega[0]*v[i][sp][c][1] + omega[1]*v[i][sp][c][0])];
            p[i][sp][c] = [r[i][sp][c][0] + beta[0]*pv[0] - beta[1]*pv[1],
                           r[i][sp][c][1] + beta[0]*pv[1] + beta[1]*pv[0]];
        }}}
        apply_op(&p, &mut v); mv += 1;
        alpha = cdiv(rho, cdot(&r0, &v));
        for i in 0..hv { for sp in 0..4 { for c in 0..3 {
            s[i][sp][c] = [r[i][sp][c][0] - (alpha[0]*v[i][sp][c][0] - alpha[1]*v[i][sp][c][1]),
                           r[i][sp][c][1] - (alpha[0]*v[i][sp][c][1] + alpha[1]*v[i][sp][c][0])];
        }}}
        if cdot(&s, &s)[0].sqrt() / bn <= 1e-10 { break; }
        apply_op(&s, &mut t); mv += 1;
        let ts = cdot(&t, &s); let tt = cdot(&t, &t)[0];
        omega = [ts[0]/tt, ts[1]/tt];
        for i in 0..hv { for sp in 0..4 { for c in 0..3 {
            x[i][sp][c][0] += alpha[0]*p[i][sp][c][0] - alpha[1]*p[i][sp][c][1] + omega[0]*s[i][sp][c][0] - omega[1]*s[i][sp][c][1];
            x[i][sp][c][1] += alpha[0]*p[i][sp][c][1] + alpha[1]*p[i][sp][c][0] + omega[0]*s[i][sp][c][1] + omega[1]*s[i][sp][c][0];
            r[i][sp][c] = [s[i][sp][c][0] - (omega[0]*t[i][sp][c][0] - omega[1]*t[i][sp][c][1]),
                           s[i][sp][c][1] - (omega[0]*t[i][sp][c][1] + omega[1]*t[i][sp][c][0])];
        }}}
        if cdot(&r, &r)[0].sqrt() / bn <= 1e-10 { break; }
    }
    println!("Poly-{:2} BiCGStab: mv={:3} | total K-hops={:4} | BiCG-sweeps={:3}", deg, mv, mv * deg, mv / 2);
}

fn main() {
    let gf = GaugeField::thermalized(Lattice::new([16, 8, 8, 8]), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, -0.33, 1.769);
    let mut rng = Rng(0x9999);
    let b: Vec<_> = (0..op.lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect();
    for &deg in &[1, 2, 4, 8, 12, 16, 20, 24] {
        test_poly_bicg(&op, &b, deg);
    }
}
