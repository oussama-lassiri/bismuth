extern crate bismuth;
use bismuth::{Uplo, potrf_f64, potrs_f64};

fn unit(s: &mut u64) -> f64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*s ^ (*s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn main() {
    let mut s = 0xD23A_1234_5678u64;
    for n in [513usize, 520, 600, 1025, 1536] {
        let lda = n + 7;
        let mut a = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..=j {
                let v = unit(&mut s) + if i == j { n as f64 + 2.0 } else { 0.0 };
                a[i + j * n] = v;
                a[j + i * n] = v;
            }
        }
        let na = (0..n).map(|i| (0..n).map(|j| a[i + j * n].abs()).sum::<f64>()).fold(0.0, f64::max);
        for uplo in [Uplo::Lower, Uplo::Upper] {
            let up = uplo == Uplo::Upper;
            let len = lda * (n - 1) + n;
            let ins = |q: usize| q % lda < n && if up { q % lda <= q / lda } else { q % lda >= q / lda };
            let mut f: Vec<f64> = (0..len).map(|q| if ins(q) { a[q % lda + q / lda * n] } else { f64::NAN }).collect();
            assert_eq!(potrf_f64(uplo, n, &mut f, lda), Ok(()), "n={n} {uplo:?}");
            for q in 0..len { if !ins(q) { assert!(f[q].is_nan(), "clobbered sentinel at q={q} n={n} {uplo:?}"); } }
            let mut b: Vec<f64> = (0..n * 3).map(|_| unit(&mut s)).collect();
            let b0 = b.clone();
            potrs_f64(uplo, n, 3, &f, lda, &mut b, n);
            let mut max_r = 0.0f64;
            let nx = (0..n).map(|i| (0..3).map(|j| b[i + j * n].abs()).sum::<f64>()).fold(0.0, f64::max);
            let nb = (0..n).map(|i| (0..3).map(|j| b0[i + j * n].abs()).sum::<f64>()).fold(0.0, f64::max);
            for j in 0..3 {
                for i in 0..n {
                    let mut sum = 0.0;
                    for k in 0..n { sum += a[i + k * n] * b[k + j * n]; }
                    max_r = max_r.max((b0[i + j * n] - sum).abs());
                }
            }
            let rel = max_r / ((na * nx + nb) * (n + 1) as f64 * f64::EPSILON);
            assert!(rel < 1.0, "n={n} {uplo:?} rel={rel:e}");
            for (k, v) in [(0, -1.0), (47, 0.0), (48, -0.5), (n / 2, 0.0), (n - 1, f64::NAN)] {
                let mut bad = a.clone();
                bad[k + k * n] = v;
                let mut fb: Vec<f64> = (0..len).map(|q| if ins(q) { bad[q % lda + q / lda * n] } else { f64::NAN }).collect();
                assert_eq!(potrf_f64(uplo, n, &mut fb, lda), Err(k), "n={n} {uplo:?} k={k} v={v}");
            }
            println!("OK n={n} {uplo:?} rel={rel:.3e}");
        }
    }
}
