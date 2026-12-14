use bismuth::{gemm_f64, getrf_f64, with_max_threads, Layout::ColMajor, Transpose::NoTrans};

#[test]
fn separate_budgets_on_concurrent_app_threads() {
    let gate = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for cap in [1, 4] {
            let gate = &gate;
            scope.spawn(move || {
                let n = 181;
                let lhs = vec![cap as f64; n * n];
                let rhs = vec![2.; n * n];
                let mut out = vec![0.; n * n];
                with_max_threads(cap, || {
                    gate.wait();
                    gemm_f64(
                        ColMajor, NoTrans, NoTrans, n, n, n, 1., &lhs, n, &rhs, n, 0., &mut out, n,
                    );
                });
                assert!(out.iter().all(|&x| x == (2 * n * cap) as f64));
            });
        }
    });
}

#[test]
fn square_lu_with_padding_and_row_swaps() {
    for n in [373, 384, 385] {
        let ld = n + 3;
        let mut a = vec![0.; ld * n - 3];
        for i in 0..n {
            a[i * ld + (i + 1) % n] = 2.;
            if i + 1 < n {
                a[i * ld + (i + 2) % n] = 1.;
            }
        }
        let mut piv = vec![0; n];
        with_max_threads(4, || getrf_f64(n, n, &mut a, ld, &mut piv)).unwrap();
        for j in 0..n {
            assert_eq!(piv[j], (j + 1).min(n - 1));
            for i in 0..n {
                let expected = if i == j {
                    2.
                } else if i == j + 1 {
                    0.5
                } else {
                    0.
                };
                assert_eq!(a[i + j * ld], expected);
            }
        }
    }
}
