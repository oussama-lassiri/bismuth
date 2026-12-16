extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::DiracOp, gauge::Rng, mg::TwoGridMg, solver::solve_fgmres_precond};

fn test_cfg(op: &DiracOp, bdims: [usize; 4], nvec: usize) {
    let t0 = std::time::Instant::now();
    let mg = TwoGridMg::setup(op, bdims, nvec, 3, 0x5e70);
    let setup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut rng = Rng(0x9999);
    let b: Vec<_> = (0..op.lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect();
    let (_, st) = solve_fgmres_precond(op, &b, 24, 1e-10, 120, |re, ze| mg.precondition_schur_vcycle(op, re, ze));
    let coarsen = (bdims[0]*bdims[1]*bdims[2]*bdims[3]*12)/(2*nvec);
    println!("bdims={:?} nvec={:2} (coarsen={:3}x) setup={:5.0}ms | FGMRES(24) outer={:3} res={:.2e}",
             bdims, nvec, coarsen, setup_ms, st.inner_matvecs, st.max_true_rel_res);
}

fn main() {
    let gf = GaugeField::thermalized(Lattice::new([16, 8, 8, 8]), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, -0.33, 1.769);
    test_cfg(&op, [2, 2, 2, 2], 12);
    test_cfg(&op, [2, 2, 2, 2], 8);
    test_cfg(&op, [2, 2, 2, 2], 4);
    test_cfg(&op, [4, 2, 2, 2], 8);
    test_cfg(&op, [4, 4, 2, 2], 8);
    test_cfg(&op, [4, 4, 4, 4], 8);
}
