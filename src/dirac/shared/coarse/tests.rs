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

#[test]
fn elimination_reconstructs_both_colors_and_rejects_bad_blocks() {
    // Complex, nonsymmetric diagonal blocks and two faces to the same neighbor.
    // Upper block triangular, so the exact Schur complement after scaling is I.
    let mut rows: Vec<_> = (0..2)
        .map(|i| {
            let mut row = Row {
                neighbours: [i; 9],
                matrix: vec![[0.; 2]; 36],
            };
            row.matrix[..4].copy_from_slice(&[[0., 0.], [1., 1.], [2., 0.], [0., -1.]]);
            row
        })
        .collect();
    rows[0].neighbours[1..3].fill(1);
    rows[0].matrix[4] = [1., 2.];
    rows[0].matrix[10] = [-1., 1.];
    let expected: Vec<Batch> = (1..=4)
        .map(|j| std::array::from_fn(|k| std::array::from_fn(|l| (j * l + k) as f32)))
        .collect();
    let mut b = vec![EMPTY; 4];
    for i in 0..2 {
        let k = 2 * i;
        for l in 0..8 {
            let [x, y] = expected[k];
            let [u, v] = expected[k + 1];
            b[k][0][l] = u[l] - v[l];
            b[k][1][l] = u[l] + v[l];
            b[k + 1][0][l] = 2. * x[l] + v[l];
            b[k + 1][1][l] = 2. * y[l] - u[l];
        }
    }
    for l in 0..8 {
        let [x, y] = expected[2];
        b[0][0][l] += x[l] - 2. * y[l];
        b[0][1][l] += 2. * x[l] + y[l];
        b[1][0][l] -= x[l] + y[l];
        b[1][1][l] += x[l] - y[l];
    }
    for colors in [[0, 1], [1, 0]] {
        let reduced = schur::Schur::build(&rows, 2, &colors).unwrap();
        let (actual, steps) = reduced.solve(b.clone());
        assert_eq!(steps, 1);
        assert!(relative(&expected, &actual) < 1e-6);
    }
    rows[0].neighbours[1] = 0;
    assert!(schur::Schur::build(&rows, 2, &[0, 1]).is_err());
    rows[0].neighbours[1] = 1;
    for value in [0., 1e-9, f32::NAN] {
        rows[1].matrix[..4].copy_from_slice(&[[1., 0.], [0.; 2], [0.; 2], [value, 0.]]);
        assert!(schur::Schur::build(&rows, 2, &[0, 1]).is_err());
    }
}
