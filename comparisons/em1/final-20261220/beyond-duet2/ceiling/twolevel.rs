//! twolevel GAUGE mass csw bt bx by bz nvec setup_sweeps k spin
//! Idealised step count of a two-level method on one real input: the project's CPU two-grid solver
//! (SAP smoother, chiral aggregates, coarse GMRES to 0.05) as preconditioner of FGMRES(24), tolerance 1e-10.
use bismuth::dirac::{mg::TwoGridMg, op::DiracOp, solver::{solve_fgmres_precond, true_rel_residual}, GaugeField};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mass, csw) = (a[1].parse::<f64>().unwrap(), a[2].parse::<f64>().unwrap());
    let bd: [usize; 4] = std::array::from_fn(|i| a[3 + i].parse().unwrap());
    let (nvec, sweeps, k, spin): (usize, usize, usize, usize) = (a[7].parse().unwrap(), a[8].parse().unwrap(), a[9].parse().unwrap(), a[10].parse().unwrap());
    let gf = GaugeField::from_openqcd_file(std::path::Path::new(&a[0]), false).unwrap();
    let op = DiracOp::new(&gf, mass, csw);
    use std::os::unix::fs::FileExt;
    let d = op.lat.dims;
    let v3 = d[1] * d[2] * d[3];
    let t0: usize = std::env::var("T0").map_or(24, |v| v.parse().unwrap());
    let f = std::fs::File::open(std::env::var("BASIS").unwrap()).unwrap();
    let col = v3 * 3 * 16;
    let mut buf = vec![0u8; col];
    f.read_exact_at(&mut buf, (t0 * 200 * col + k * col) as u64).unwrap();
    let mut b = vec![[[[0.0f64; 2]; 3]; 4]; op.lat.vol];
    for (i, s) in buf.chunks_exact(48).enumerate() {
        let site = &mut b[op.lat.eo_of_lex[t0 * v3 + i]][spin];
        for (c, z) in site.iter_mut().zip(s.chunks_exact(16)) {
            *c = [f64::from_le_bytes(z[..8].try_into().unwrap()), f64::from_le_bytes(z[8..].try_into().unwrap())];
        }
    }
    let t = Instant::now();
    let mg = TwoGridMg::setup(&op, bd, nvec, sweeps, 0x5e70);
    let setup = t.elapsed().as_secs_f64();
    let mut cycles = 0usize;
    let t = Instant::now();
    let (x, st) = solve_fgmres_precond(&op, &b, 24, 1e-10, 200, |re, ze| { cycles += 1; mg.precondition_schur_vcycle(&op, re, ze) });
    println!("TWOLEVEL blocks {bd:?} nvec {nvec} sweeps {sweeps} k {k} spin {spin}: outer {} restarts {} vcycles {cycles} residual {:.3e} true {:.3e} converged {} setup {setup:.1}s solve {:.1}s",
        st.inner_matvecs, st.outer_restarts, st.max_true_rel_res, true_rel_residual(&op, &x, &b), st.converged, t.elapsed().as_secs_f64());
}
