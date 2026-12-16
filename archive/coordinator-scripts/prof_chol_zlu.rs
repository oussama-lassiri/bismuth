extern crate bismuth;
use bismuth::{potrf_f64, trsm_f64, syrk_f64, zgetrf, Layout::ColMajor, Side, Uplo, Transpose, Diag};
use std::time::Instant;

fn main() {
    for &n in &[1024usize, 1536, 2048, 4096] {
        // Measure dpotrf total + phase sums (panel potrf_1t, trsm_24t, syrk_24t) for nb=64, 96, 128, 192
        let mut a0 = vec![0.0f64; n * n];
        for j in 0..n { for i in 0..n { a0[j*n + i] = if i == j { n as f64 + 10.0 } else { 0.001 / ((i + j + 1) as f64) }; } }
        let mut a = a0.clone();
        potrf_f64(Uplo::Lower, n, &mut a, n).unwrap(); // warmup
        let mut best_tot = 1e9f64;
        for _ in 0..5 {
            a.copy_from_slice(&a0);
            let t0 = Instant::now();
            potrf_f64(Uplo::Lower, n, &mut a, n).unwrap();
            best_tot = best_tot.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        // Estimate phase sums for nb = if n <= 2048 { 128 } else { 192 }
        let nb = if n <= 2048 { 128 } else { 192 };
        let (mut t_pot, mut t_trs, mut t_syr) = (0.0, 0.0, 0.0);
        a.copy_from_slice(&a0);
        let mut w = vec![0.0f64; nb * nb];
        for j in (0..n).step_by(nb) {
            let m = n - j;
            let b = &mut a[j + j*n..];
            if m < 2 * nb {
                let t0 = Instant::now();
                potrf_f64(Uplo::Lower, m, b, n).unwrap();
                t_pot += t0.elapsed().as_secs_f64() * 1e3;
                break;
            }
            let t0 = Instant::now();
            potrf_f64(Uplo::Lower, nb, b, n).unwrap();
            t_pot += t0.elapsed().as_secs_f64() * 1e3;
            let (left, right) = b.split_at_mut(nb * n);
            let r = m - nb;
            let t1 = Instant::now();
            for k in 0..nb { w[k*nb+k..][..nb-k].copy_from_slice(&left[k*n+k..][..nb-k]); }
            trsm_f64(ColMajor, Side::Right, Uplo::Lower, Transpose::Trans, Diag::NonUnit, r, nb, 1.0, &w, nb, &mut left[nb..], n);
            t_trs += t1.elapsed().as_secs_f64() * 1e3;
            let t2 = Instant::now();
            syrk_f64(ColMajor, Uplo::Lower, Transpose::NoTrans, r, nb, -1.0, &left[nb..], n, 1.0, &mut right[nb..], n);
            t_syr += t2.elapsed().as_secs_f64() * 1e3;
        }
        println!("dpotrf n={:4} (nb={:3}): best_tot={:6.3}ms | potrf_diag={:5.3}ms ({:4.1}%) | trsm={:5.3}ms ({:4.1}%) | syrk={:5.3}ms ({:4.1}%)",
                 n, nb, best_tot, t_pot, 100.0*t_pot/(t_pot+t_trs+t_syr), t_trs, 100.0*t_trs/(t_pot+t_trs+t_syr), t_syr, 100.0*t_syr/(t_pot+t_trs+t_syr));
    }
}
