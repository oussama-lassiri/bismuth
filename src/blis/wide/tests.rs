use super::{gemm, kernel};

macro_rules! check {
    ($name:ident, $ty:ty, $mr:literal, $kernel:ident, $tol:literal) => {
        #[test]
        fn $name() {
            #[cfg(target_arch = "x86_64")]
            let enabled = std::is_x86_feature_detected!("avx512f");
            #[cfg(not(target_arch = "x86_64"))]
            let enabled = kernel::available();
            #[cfg(target_arch = "riscv64")]
            let enabled = enabled && kernel::thread_enabled();
            if !enabled {
                return;
            }

            // Cover multiple MC/NC/KC blocks, both tails and full tiles,
            // minimal buffer lengths, and all stored operand orientations.
            let (m, n, k) = (129, 259, 271);
            let input = |rows, cols, ld, seed| {
                let mut x = vec![<$ty>::NAN; ld * (cols - 1) + rows];
                for j in 0..cols {
                    for i in 0..rows {
                        x[j * ld + i] = ((i * 13 + j * 7 + seed) % 31) as $ty / 19. - 0.75;
                    }
                }
                x
            };
            for ta in [false, true] {
                for tb in [false, true] {
                    let (ar, ac) = if ta { (k, m) } else { (m, k) };
                    let (br, bc) = if tb { (n, k) } else { (k, n) };
                    let (lda, ldb, ldc) = (ar + 1, br + 2, m + 3);
                    let a = input(ar, ac, lda, 2);
                    let b = input(br, bc, ldb, 5);
                    for (alpha, beta) in [(-0.3, 0.), (0.25, -0.75), (0., 0.5)] {
                        let mut actual = input(m, n, ldc, 3);
                        if beta == 0. {
                            actual.fill(<$ty>::NAN);
                        }
                        let mut expected = actual.clone();
                        crate::reference::gemm(ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut expected, ldc);
                        // SAFETY: checked the ISA (and RVV task permission), and buffers have valid BLAS lengths.
                        unsafe { gemm::<$ty, $mr>(kernel::$kernel, ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut actual, ldc) };
                        for (i, (&x, &y)) in actual.iter().zip(&expected).enumerate() {
                            if i % ldc < m {
                                assert!((x - y).abs() <= $tol, "{ta} {tb} ({alpha}, {beta}), {i}: {x} != {y}");
                            } else {
                                assert_eq!(x.to_bits(), y.to_bits(), "padding at {i}");
                            }
                        }
                    }
                }
            }
            let mut c = [<$ty>::NAN; 1];
            // SAFETY: ISA checked above; the empty reduction requires no input elements.
            unsafe { gemm::<$ty, $mr>(kernel::$kernel, false, false, 1, 1, 0, 1., &[], 1, &[], 1, 0., &mut c, 1) };
            assert_eq!(c, [0.]);
        }
    };
}

check!(packed_f64, f64, 8, bismuth_ukr_f64_8x4, 1e-10);
check!(packed_f32, f32, 16, bismuth_ukr_f32_16x4, 1e-4);

#[test]
fn large_beta_update_preserves_finite_cancellation_across_panels() {
    if !super::available() { return }
    #[cfg(target_arch = "riscv64")]
    if !kernel::thread_enabled() { return }

    const K: usize = 513;
    let t = 2f32.powi(36);
    let a = [t; K];
    let mut b = [t; K];
    b[256..512].fill(-t);
    b[512] = 0.;
    crate::pool::run(1, &|| {
        let mut c = [f32::MAX];
        (super::OPS.f32)(false, false, 1, 1, K, t, &a, 1, &b, K, 1., &mut c, 1);
        assert_eq!(c, [f32::MAX]);
    });

    const DEPTH: usize = 1 << 20;
    let a = vec![t; DEPTH + 512];
    let mut b = a.clone();
    b[256..512].fill(0.);
    b[DEPTH + 256..].fill(-t);
    crate::pool::run(1, &|| {
        let mut c = [f32::NAN];
        (super::OPS.f32)(false, false, 1, 1, a.len(), t, &a, 1, &b, b.len(), 0., &mut c, 1);
        assert_eq!(c, [(DEPTH - 256) as f32 * t.powi(3)]);
    });
}

#[test]
fn public_row_major_dispatch() {
    use crate::{gemm_f32, gemm_f64, Layout::RowMajor, Transpose::{NoTrans, Trans}};

    // Minimal row-major slices, with padding only between live rows.
    let a = [1., 2., f64::NAN, 3., 4.];
    let b = [5., 6., f64::NAN, 7., 8., f64::NAN, 9., 10.];
    let mut c = [f64::NAN; 7];
    gemm_f64(RowMajor, NoTrans, Trans, 2, 3, 2, 1., &a, 3, &b, 3, 0., &mut c, 4);
    assert_eq!(&c[..3], &[17., 23., 29.]);
    assert!(c[3].is_nan());
    assert_eq!(&c[4..], &[39., 53., 67.]);

    let (a, b) = (a.map(|x| x as f32), b.map(|x| x as f32));
    let mut c = [f32::NAN; 7];
    gemm_f32(RowMajor, NoTrans, Trans, 2, 3, 2, 1., &a, 3, &b, 3, 0., &mut c, 4);
    assert_eq!(&c[..3], &[17., 23., 29.]);
    assert!(c[3].is_nan());
    assert_eq!(&c[4..], &[39., 53., 67.]);
}
