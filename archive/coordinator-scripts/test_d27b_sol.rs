extern crate bismuth;
use bismuth::{Uplo, potrf_f64};
use bismuth::dirac::{GaugeField, Lattice};
use std::io::Write;

fn main() {
    // 1. Sol Cholesky repro 1: n=513, A[192,192] = 2^56 + 16, row-192 cols 0,48,96,144 = 2,2,2,2^28 -> Err(192) on both UPLO!
    let n = 513usize;
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let mut a = vec![0.0f64; n * n];
        for i in 0..n { a[i * n + i] = 1.0; }
        a[192 * n + 192] = (1u64 << 56) as f64 + 16.0;
        for (c, v) in [(0, 2.0), (48, 2.0), (96, 2.0), (144, (1u64 << 28) as f64)] {
            a[c * n + 192] = v;
            a[192 * n + c] = v;
        }
        assert_eq!(potrf_f64(uplo, n, &mut a, n), Err(192), "2^56+16 repro failed for {uplo:?}");
    }
    // 2. Sol Cholesky repro 2: n=513, diag 4 except pivot 49 = -1 -> Err(49) AND pivot 48 == 2.0!
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let mut a = vec![0.0f64; n * n];
        for i in 0..n { a[i * n + i] = if i == 49 { -1.0 } else { 4.0 }; }
        assert_eq!(potrf_f64(uplo, n, &mut a, n), Err(49), "Err(49) failed for {uplo:?}");
        assert_eq!(a[48 * n + 48], 2.0, "completed prefix pivot 48 missing for {uplo:?}");
    }
    // 3. Sol openQCD I/O repro 1: 24-byte header with [1<<30; 4] must return Err, not panic!
    let p1 = std::path::Path::new("/tmp/sol_bad_dims.cnfg");
    {
        let mut f = std::fs::File::create(p1).unwrap();
        for _ in 0..4 { f.write_all(&(1i32 << 30).to_le_bytes()).unwrap(); }
        f.write_all(&3.0f64.to_le_bytes()).unwrap();
    }
    assert!(GaugeField::from_openqcd_file(p1, false).is_err(), "overflow dims accepted");
    // 4. Sol openQCD I/O repro 2: NaN plaquette header must return Err!
    let lat = Lattice::new([4, 4, 4, 4]);
    let gf = GaugeField::unit(lat.clone());
    let p2 = std::path::Path::new("/tmp/sol_nan_plaq.cnfg");
    gf.to_openqcd_file(p2, false).unwrap();
    let mut bytes = std::fs::read(p2).unwrap();
    bytes[16..24].copy_from_slice(&f64::NAN.to_le_bytes());
    std::fs::write(p2, &bytes).unwrap();
    assert!(GaugeField::from_openqcd_file(p2, false).is_err(), "NaN plaq accepted");
    // 5. Sol openQCD I/O repro 3: all -I (det = -1, U(3) not SU(3)) must return Err!
    let mut gf_neg = GaugeField::unit(lat);
    for l in &mut gf_neg.links { for i in 0..3 { l[i][i][0] = -1.0; } }
    let p3 = std::path::Path::new("/tmp/sol_neg_id.cnfg");
    gf_neg.to_openqcd_file(p3, false).unwrap();
    assert!(GaugeField::from_openqcd_file(p3, false).is_err(), "-I (det=-1) accepted");
    let _ = std::fs::remove_file(p1); let _ = std::fs::remove_file(p2); let _ = std::fs::remove_file(p3);
    println!("SOL_RUST_REPRO_PASS");
}
