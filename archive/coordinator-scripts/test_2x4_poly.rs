extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::{DiracOp, Spinor}, gauge::Rng, mg::TwoGridMg, solver::solve_fgmres_precond};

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

fn main() {
    let gf = GaugeField::thermalized(Lattice::new([16, 8, 8, 8]), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, -0.33, 1.769);
    let mut rng = Rng(0x9999);
    let b: Vec<_> = (0..op.lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect();
    // Compare pure Poly-deg FGMRES(16) vs 2^4 MG (precondition_schur_vcycle)
    for &deg in &[1, 2, 4, 8] {
        let (_, st) = solve_fgmres_precond(&op, &b, 16, 1e-10, 200, |re, ze| apply_poly(&op, deg, re, ze));
        println!("Pure Poly-{} FGMRES(16): outer={:3} | total K-hops={:4} res={:.2e}", deg, st.inner_matvecs, st.inner_matvecs * deg, st.max_true_rel_res);
    }
}
