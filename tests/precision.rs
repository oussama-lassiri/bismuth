use bismuth::{
    complex::{meson_correlators, meson_correlators_low_memory, MesonOp::Diagonal},
    solve_f64_ir,
};

#[test]
fn imaginary_trace_can_be_wrong_without_being_zero() {
    for n in [2, 4, 8] {
        let big = 2f64.powi(60);
        let mut f = vec![[0.; 2]; n * n];
        f[0] = [big, 128.];
        f[n * n - 1] = [-big, -129.];
        let mut r = vec![[0.; 2]; n * n];
        for i in 0..n {
            r[i * (n + 1)] = [1., 0.];
        }
        let weights = vec![1.; n];
        let ops = [Diagonal(&weights)];
        let mut out = [[0.; 2]];
        for (a, b) in [(&f, &r), (&r, &f)] {
            meson_correlators(n, &ops, &ops, a, b, &mut vec![], &mut out);
            assert_eq!(out[0], [0., 1.], "n={n}");
            out.fill([f64::NAN; 2]);
            meson_correlators_low_memory(n, &ops, &ops, a, b, &mut vec![], &mut out);
            assert_eq!(out[0], [0., 1.], "compact n={n}");
        }
    }
}

#[test]
fn independent_columns_cannot_hide_a_lost_solution() {
    for tiny in [1e-50, 1e-20, 1e-8, f64::MIN_POSITIVE, f64::from_bits(3)] {
        for b in [[1., tiny, 0.], [tiny, 0., 1.]] {
            let (x, residual, _) = solve_f64_ir(1, 3, &[1.], &b).unwrap();
            assert!(residual <= 1e-14);
            for (v, w) in x.iter().zip(b) {
                assert!((v - w).abs() <= w.abs() * 1e-14, "{b:?} -> {x:?}");
            }
        }
    }
}

#[test]
fn scale_columns_without_masking_the_need_to_refine() {
    // Dividing the second RHS by its maximum still leaves an inexact f32 solve.
    let a = [3., 1., 1., 2.];
    for scale in [1e-200, 1e-50, 1e-20, 1e-8] {
        let b = [3., 1., 5. * scale, 5. * scale, 0., 0.];
        let (x, _, _) = solve_f64_ir(2, 3, &a, &b).unwrap();
        for (v, w) in x.iter().zip([1., 0., scale, 2. * scale, 0., 0.]).skip(2) {
            assert!((v - w).abs() <= scale * 1e-13, "{b:?} -> {x:?}");
        }
    }
}

#[test]
fn cancellation_across_chunks_with_different_weights() {
    let n = 66;
    let mut f = vec![[0.; 2]; n * n];
    let mut r = vec![[0.; 2]; n * n];
    f[0] = [2f64.powi(59), 64.];
    f[n * n - 1] = [-2f64.powi(60), -129.];
    r[0] = [1., 0.];
    r[n * n - 1] = [1., 0.];
    let mut d = vec![1.; n];
    d[0] = 2.;
    let e = vec![1.; n];
    let mut out = [[0.; 2]; 2];
    meson_correlators(
        n,
        &[Diagonal(&e), Diagonal(&d)],
        &[Diagonal(&e)],
        &f,
        &r,
        &mut vec![],
        &mut out,
    );
    assert_eq!(out[1], [0., 1.]);
    assert_eq!(out[0], [2f64.powi(59), 65.]);
}

#[test]
fn report_describes_the_returned_iterate() {
    use bismuth::solve_f64_ir_report;
    let (x, r) = solve_f64_ir_report(1, 3, &[3.], &[0., 1e-50, 0.]).unwrap();
    assert!(r.corrections > 0 && !r.used_f64);
    assert_eq!(r.worst_column, Some(1));
    assert_eq!(r.residual, r.worst_column_residual);
    assert!(r.residual <= 1e-14);
    assert!((x[1] * 3. - 1e-50).abs() <= 2e-64);
    let (x, r) = solve_f64_ir_report(1, 2, &[1e-60], &[1e-60, 2e-60]).unwrap();
    assert!(r.used_f64);
    assert_eq!(x, vec![1., 2.]);
    let (_, r) = solve_f64_ir_report(1, 0, &[1.], &[]).unwrap();
    assert_eq!(r.worst_column, None);
}
