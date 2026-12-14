use bismuth::dirac::{GaugeField, Lattice};
use bismuth::dirac::op::{DiracOp, Spinor};
use bismuth::dirac::solver::true_rel_residual;

fn main() {
    let b = [1., 1e-50, 0.];
    let (x, global, _) = bismuth::solve_f64_ir(1, 3, &[1.], &b).unwrap();
    let column = ((x[1] - b[1]) / b[1]).abs();
    println!("dense_iterative_refinement rhs={b:?} x={x:?} global={global:.16e} column_relative={column:.16e}");
    let lat = Lattice::new([4; 4]);
    let f = GaugeField::unit(lat.clone());
    let op = DiracOp::new(&f, 0.15, 1.769);
    let x: Vec<Spinor> = vec![[[[0.; 2]; 3]; 4]; lat.vol];
    let mut b = x.clone();
    for (i, bits) in [1, 1 << 20, 1 << 38, 1 << 43, 1 << 44, 1 << 50].into_iter().enumerate() {
        b[1][0][0][0] = f64::from_bits(bits);
        println!("zero_dirac_guess case={i} rhs={bits:016x} residual={:.16e}", true_rel_residual(&op, &x, &b));
    }
}
