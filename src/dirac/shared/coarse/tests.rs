use super::*;
use crate::dirac::{gauge::Rng, BoundaryCond, GaugeField};

#[test]
fn packed_small_operator_matches_projected_full_equation() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([12, 8, 4, 4]), 5.8, 2, 810);
    let mut random = Rng(113);
    for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
        let op = DiracOp::new_with_bc(&gf, -0.33, 1.769, bc);
        let mut p = Patches::new(&op, [4; 4]);
        for n in [8, 12] {
            let g = Grid::build(&mut p, n, None).unwrap();
            let x: Vec<Batch> = (0..g.rows.len() * 2 * n)
                .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| random.sym() as f32)))
                .collect();
            let mut y = vec![EMPTY; x.len()];
            g.apply(&x, &mut y);
            let mut z = vec![ZERO; p.ids.len()];
            g.basis.expand(&x, &mut z);
            let identity = g.basis.restrict(&z);
            assert!(relative(&x, &identity) < 3e-6);
            let mut full = vec![ZERO; z.len()];
            for l in 0..8 {
                let mut input = vec![[[[0.; 2]; 3]; 4]; z.len()];
                let mut output = input.clone();
                for (&id, site) in p.ids.iter().zip(&z) {
                    for (dst, row) in input[id].iter_mut().flatten().flatten().zip(site) {
                        *dst = row[l] as f64;
                    }
                }
                op.apply_full(&input, &mut output);
                for (&id, site) in p.ids.iter().zip(&mut full) {
                    for (&v, row) in output[id].iter().flatten().flatten().zip(site) {
                        row[l] = v as f32;
                    }
                }
            }
            let expected = g.basis.restrict(&full);
            let err = relative(&expected, &y);
            assert!(err < 5e-6, "{bc:?} n={n}: {err}");
            p.subtract_image(&z, &mut full);
            assert!(full.iter().flatten().flatten().all(|v| v.abs() < 2e-6));
        }
    }
}

fn relative(expected: &[Batch], actual: &[Batch]) -> f64 {
    let mut num = 0.;
    let mut den = 0.;
    for (&x, &y) in expected
        .iter()
        .flatten()
        .flatten()
        .zip(actual.iter().flatten().flatten())
    {
        num += ((x - y) as f64).powi(2);
        den += (x as f64).powi(2);
    }
    (num / den).sqrt()
}
