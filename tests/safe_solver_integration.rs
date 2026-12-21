use bismuth::{CTranspose, Layout::ColMajor, Uplo::Lower};

fn add([a, b]: [f64; 2], [c, d]: [f64; 2]) -> [f64; 2] { [a + c, b + d] }
fn mul([a, b]: [f64; 2], [c, d]: [f64; 2]) -> [f64; 2] { [a * c - b * d, a * d + b * c] }
fn close(x: [f64; 2], y: [f64; 2]) {
    assert!((x[0] - y[0]).hypot(x[1] - y[1]) < 1e-12, "{x:?} vs {y:?}");
}

#[test]
fn compact_and_dense_solves() {
    let n = 3;
    let a = [[2., 1.], [1., 1.], [0., 0.], [0., 0.], [2., 0.], [1., 0.], [1., 0.], [0., 0.], [3., 1.]];
    let mut gram = [[f64::NAN; 2]; 9];
    bismuth::zherk(ColMajor, Lower, CTranspose::ConjTrans, n, n, 1., &a, n, 0., &mut gram, n);
    let exact = [[1., -2.], [0., 1.], [3., 1.]];
    let mut rhs = [[0., 0.]; 3];
    for i in 0..n {
        for j in 0..n {
            let coefficient = if i >= j { gram[i + j*n] } else { let [r, x] = gram[j + i*n]; [r, -x] };
            rhs[i] = add(rhs[i], mul(coefficient, exact[j]));
        }
    }
    bismuth::zpotrf(Lower, n, &mut gram, n).unwrap();
    bismuth::zpotrs(Lower, n, 1, &gram, n, &mut rhs, n);
    for (x, y) in rhs.into_iter().zip(exact) { close(x, y); }

    let mut design = [1., 1., 1., 0., 1., 2.];
    let mut samples = [1., 3., 5.];
    bismuth::orthogonal::dgels(CTranspose::NoTrans, 3, 2, 1, &mut design, 3, &mut samples, 3).unwrap();
    close([samples[0], samples[1]], [1., 2.]);

    let mut x = [2., 9., 8.];
    bismuth::tridiagonal::dgtsv(3, 1, &mut [1., 1.], &mut [0., 1., 2.], &mut [1., 2.], &mut x, 3).unwrap();
    assert_eq!(x, [1., 2., 3.]);
    let mut ab = [f64::NAN, f64::NAN, 0., 1., f64::NAN, 1., 1., 1., f64::NAN, 2., 2., f64::NAN];
    let mut piv = [0; 3];
    let mut x = [2., 9., 8.];
    bismuth::band_lu::dgbsv(3, 1, 1, 1, &mut ab, 4, &mut piv, &mut x, 3).unwrap();
    assert_eq!(x, [1., 2., 3.]);
    assert_eq!(piv[0], 1);
}

#[test]
fn complex_spectral_residuals() {
    use bismuth::svd::{zgesvd, SvdVectors::Thin};
    let a = [[2., 0.], [0., 1.], [0., -1.], [2., 0.]];
    let mut vectors = a;
    vectors[2] = [f64::NAN; 2];
    let mut values = [0.; 2];
    bismuth::zheev(ColMajor, Lower, true, 2, &mut vectors, 2, &mut values).unwrap();
    close(values, [1., 3.]);
    for (v, lambda) in vectors.chunks_exact(2).zip(values) {
        for i in 0..2 {
            let av = add(mul(a[i], v[0]), mul(a[i + 2], v[1]));
            close(av, v[i].map(|x| lambda * x));
        }
    }

    let a = [[2., 1.], [1., -1.], [0., 1.], [1., 0.], [3., -1.], [1., 2.]];
    let svd = zgesvd(3, 2, &a, 3, Thin, Thin).unwrap();
    for j in 0..2 {
        for i in 0..3 {
            let p = |k| mul(svd.u[i + 3*k], mul([svd.values[k], 0.], svd.vh[k + 2*j]));
            close(add(p(0), p(1)), a[i + 3*j]);
        }
    }
}
