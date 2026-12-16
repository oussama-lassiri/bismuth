extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::DiracOp, gauge::Rng, mg::TwoGridMg, solver::{solve_fgmres_precond, solve_single_bicgstab}};

fn main() {
    for &(beta, sweeps, m0, label) in &[
        (5.8, 12, -0.33, "bench_dirac Light (beta=5.8, 12sw)"),
        (6.0, 20, -0.45, "smooth QCD Light  (beta=6.0, 20sw)"),
    ] {
        let gf = GaugeField::thermalized(Lattice::new([16, 8, 8, 8]), beta, sweeps, 0x5017);
        let op = DiracOp::new(&gf, m0, 1.769);
        let mut rng = Rng(0x9999);
        let b: Vec<_> = (0..op.lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect();
        let (_, st_bicg) = solve_single_bicgstab(&op, &b, 1e-10, 1500);
        println!("\n=== {} <P>={:.3} m0={} | Plain BiCGStab iters={} ===", label, gf.avg_plaquette(), m0, st_bicg.inner_matvecs);
        for &(bdims, nvec) in &[([2,2,2,2], 6), ([2,2,2,2], 8), ([4,2,2,2], 8), ([4,4,4,4], 8)] {
            let mg = TwoGridMg::setup(&op, bdims, nvec, 3, 0x5e70);
            let (_, st_mg) = solve_fgmres_precond(&op, &b, 24, 1e-10, 120, |re, ze| mg.precondition_schur_vcycle(&op, re, ze));
            println!("  MG bdims={:?} nvec={:2} -> FGMRES(24) outer={:3} ({:.1}x cut) res={:.2e}",
                     bdims, nvec, st_mg.inner_matvecs, st_bicg.inner_matvecs as f64 / st_mg.inner_matvecs.max(1) as f64, st_mg.max_true_rel_res);
        }
    }
}
