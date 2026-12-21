// Real Arnoldi on the FP64 even-to-even hopping pair, not the full Dirac matrix.
use bismuth::dirac::{
    op::{DiracOp, Spinor},
    GaugeField,
};
fn flat(x: &[Spinor]) -> &[f64] {
    x.as_flattened().as_flattened().as_flattened()
}
fn data(x: &mut [Spinor]) -> &mut [f64] {
    x.as_flattened_mut().as_flattened_mut().as_flattened_mut()
}
fn dot(x: &[Spinor], y: &[Spinor]) -> f64 {
    flat(x).iter().zip(flat(y)).map(|(a, b)| a * b).sum()
}
fn main() {
    let g = GaugeField::from_openqcd_file(std::path::Path::new("0x526600"), false).unwrap();
    let op = DiracOp::new(&g, -0.33, 1.769);
    let mut a = vec![[[[0.; 2]; 3]; 4]; op.lat.half];
    let mut t = a.clone();
    let mut b = a.clone();
    let mut seed = 12345678u64;
    let scale = 1. / (flat(&a).len() as f64).sqrt();
    for v in data(&mut a) {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = if seed >> 63 == 1 { scale } else { -scale };
    }
    let mut basis = vec![a.clone()];
    for _ in 0..96 {
        op.apply_hop(1, basis.last().unwrap(), &mut t);
        op.apply_clover(1, true, &t, &mut b);
        op.apply_hop(0, &b, &mut t);
        op.apply_clover(0, true, &t, &mut a);
        let mut h = vec![0.; basis.len()];
        for _ in 0..2 {
            for (col, v) in basis.iter().enumerate() {
                let c = dot(&a, v);
                h[col] += c;
                for (r, x) in data(&mut a).iter_mut().zip(flat(v)) {
                    *r -= c * x;
                }
            }
        }
        let norm = dot(&a, &a).sqrt();
        assert!(norm.is_finite() && norm > 0.);
        h.push(norm);
        println!("{h:?}");
        for r in data(&mut a) {
            *r /= norm;
        }
        basis.push(a.clone());
    }
}
