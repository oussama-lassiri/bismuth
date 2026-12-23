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

#[test]
fn least_squares_residual_rows_keep_the_scale_of_b() {
    // The best fit of rows 0 and 2 (8 and 4) is 6, rows 1 and 3 fit exactly: the residual norm is sqrt(8).
    for power in [0, 700, -700, 1000, -1000] {
        let s = 2f64.powi(power);
        for scale_a in [1.0, 2f64.powi(600), 2f64.powi(-600)] {
            let mut a = [1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0].map(|v| v * scale_a);
            let mut b = [8.0, 2.0, 4.0, 2.0].map(|v| v * s);
            bismuth::orthogonal::dgels(CTranspose::NoTrans, 4, 2, 1, &mut a, 4, &mut b, 4).unwrap();
            let norm = (b[2] / s).hypot(b[3] / s);
            assert!((norm - 8f64.sqrt()).abs() < 1e-14, "2^{power}, {scale_a:e}: {norm}");
        }
    }
}

#[test]
fn least_squares_keeps_unknowns_in_different_units_apart() {
    use bismuth::orthogonal::{dgelqf, dgels, dgeqrf};
    // diag(p, q) with a row or column of zeros, and right-hand sides made for x = [1, 2] and [1e-100, 1].
    for (p, q) in [(1e200, 1e-200), (1e-200, 1e200), (1e300, 1.0), (1.0, 1e-300)] {
        for (trans, m, n) in [(CTranspose::NoTrans, 3, 2), (CTranspose::ConjTrans, 3, 2), (CTranspose::NoTrans, 2, 3), (CTranspose::ConjTrans, 2, 3)] {
            let mut a = [0.0; 6];
            (a[0], a[m + 1]) = (p, q);
            let (mut factors, mut tau) = (a, [0.0; 2]);
            if m > n { dgeqrf(m, n, &mut factors, m, &mut tau) } else { dgelqf(m, n, &mut factors, m, &mut tau) }
            let mut b = [p, 2.0 * q, 0.0, 1e-100 * p, q, 0.0];
            dgels(trans, m, n, 2, &mut a, m, &mut b, 3).unwrap();
            for (x, want) in b.iter().zip([1.0, 2.0, 0.0, 1e-100, 1.0, 0.0]) { assert!((x - want).abs() <= 1e-14 * want, "{p:e} {q:e} {m} x {n}: {b:?}") }
            assert_eq!(a, factors);
        }
    }
    // Results in range whose scaled right-hand sides or intermediate results may leave it. The columns of `a` come first.
    let (wide, tall) = (CTranspose::ConjTrans, CTranspose::NoTrans);
    for (trans, m, n, a, b, want) in [
        (wide, 1, 1, vec![1e-300], vec![1.5e8], vec![1.5e308]), (tall, 1, 2, vec![1e-300, 0.0], vec![1.5e8, 0.0], vec![1.5e308, 0.0]),
        (wide, 2, 2, vec![1e-300, 0.0, 0.0, 1e-149], vec![1e8, 1e-306], vec![1e308, 1e-157]),
        (tall, 2, 2, vec![1e250, 0.0, 1e250, 1.0], vec![0.0, 1e240], vec![-1e240, 1e240]),
        (tall, 2, 2, vec![1e300, 0.0, 1e300, 1e100], vec![0.0, 1e300], vec![-1e200, 1e200]),
        (wide, 2, 2, vec![1e250, 1e250, 0.0, 1.0], vec![0.0, 1e240], vec![-1e240, 1e240]),
    ] {
        let (mut a, mut b) = (a, b);
        dgels(trans, m, n, 1, &mut a, m, &mut b, m.max(n)).unwrap();
        for (x, want) in b.iter().zip(&want) { assert!((x - want).abs() <= 1e-14 * want.abs(), "{b:?}, not {want:?}") }
    }
    let (mut a, mut b) = ([1.0, 0.0], [1e200, 1e200, 1e-200, 1e-200]);
    dgels(CTranspose::NoTrans, 2, 1, 2, &mut a, 2, &mut b, 2).unwrap();
    assert_eq!(b, [1e200, 1e200, 1e-200, 1e-200]);
}
