#![cfg(feature = "bench")]
use bismuth::{dl::Lib, trsm_f32, trsm_f64, Diag, Layout, Side, Transpose, Uplo};
use core::ffi::c_int;
use std::sync::Mutex;
type Cblas<T> = unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, c_int, c_int, T, *const T, c_int, *mut T, c_int);
type Trsm<T> = fn(Layout, Side, Uplo, Transpose, Diag, usize, usize, T, &[T], usize, &mut [T], usize);
type Flags = (Layout, Side, Uplo, Transpose, Diag);
/// Held by each test for its whole run: OpenBLAS's thread setter mutates unsynchronized globals.
static OPENBLAS: Mutex<()> = Mutex::new(());
const SENTINEL: f64 = -7777.25;
const SHAPES: [(usize, usize); 7] = [(1, 1), (5, 3), (8, 9), (9, 8), (17, 64), (65, 33), (130, 20)];
fn lcg(s: &mut u64, lo: f64, hi: f64) -> f64 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    lo + (hi - lo) * ((*s >> 11) as f64 / (1u64 << 53) as f64)
}
fn flags(i: usize) -> Flags {
    ([Layout::ColMajor, Layout::RowMajor][i & 1], [Side::Left, Side::Right][i >> 1 & 1], [Uplo::Upper, Uplo::Lower][i >> 2 & 1],
     [Transpose::NoTrans, Transpose::Trans][i >> 3 & 1], [Diag::NonUnit, Diag::Unit][i >> 4 & 1])
}
fn tri<T: Copy>(s: &mut u64, cast: fn(f64) -> T, col: bool, lower: bool, dim: usize, lda: usize,
                diag: impl Fn(&mut u64, usize) -> f64) -> Vec<T> {
    let mut a = vec![cast(f64::NAN); lda * (dim - 1) + dim];
    for i in 0..dim { for k in 0..dim {
        let v = if i == k { diag(s, i) } else if (i > k) == lower { lcg(s, -1.0, 1.0) / dim as f64 } else { continue };
        a[if col { i + k * lda } else { i * lda + k }] = cast(v);
    } }
    a
}
/// Solves B (`m x n`, `ldb`, padding SENTINEL) with OpenBLAS and with bismuth on identical inputs: (ours, OpenBLAS)
/// logical X as f64 in column-major order, or an error if bismuth wrote B's padding.
#[allow(clippy::too_many_arguments)]
fn both<T: Copy + Into<f64>>(ob: Cblas<T>, ours: Trsm<T>, cast: fn(f64) -> T, (l, s, u, t, d): Flags, m: usize, n: usize,
                             alpha: f64, a: &[T], lda: usize, b: &[T], ldb: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (mut got, mut want, col) = (b.to_vec(), b.to_vec(), l == Layout::ColMajor);
    // SAFETY: a and want hold the minimal BLAS lengths for these flags, m, n, lda, ldb (all far inside c_int), and the
    // OPENBLAS lock held by the calling test makes its thread the only one using OpenBLAS.
    unsafe { ob(101 + col as c_int, 141 + (s == Side::Right) as c_int, 121 + (u == Uplo::Lower) as c_int,
                111 + (t == Transpose::Trans) as c_int, 131 + (d == Diag::Unit) as c_int, m as c_int, n as c_int,
                cast(alpha), a.as_ptr(), lda as c_int, want.as_mut_ptr(), ldb as c_int) };
    ours(l, s, u, t, d, m, n, cast(alpha), a, lda, &mut got, ldb);
    if let Some(k) = (0..b.len()).find(|&k| k % ldb >= if col { m } else { n } && got[k].into().to_bits() != SENTINEL.to_bits()) {
        return Err(format!("B padding modified at {k}: {}", got[k].into()));
    }
    let x = |v: &[T]| (0..m * n).map(|ij| v[if col { ij % m + ij / m * ldb } else { ij % m * ldb + ij / m }].into()).collect();
    Ok((x(&got), x(&want)))
}
fn trsm_suite<T: Copy + Into<f64>>(eps: f64, cast: fn(f64) -> T, ours: Trsm<T>, sym: &str, lo: f64) {
    let _lock = OPENBLAS.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the OPENBLAS lock makes this test thread the only one using OpenBLAS; this precedes every other call.
    unsafe { Lib::blas().set_threads(1) };
    // SAFETY: OpenBLAS's cblas_dtrsm / cblas_strsm have exactly the Cblas<f64> / Cblas<f32> signature.
    let ob: Cblas<T> = unsafe { Lib::blas().sym(sym) };
    let (mut fails, mut cases, mut seed) = (Vec::new(), 0, 0xB3C0_7001u64);
    let amax = |v: &[f64]| v.iter().fold(0.0f64, |x, y| x.max(y.abs())); // NaN-blind: finiteness is checked separately
    let nf = |v: &[f64]| v.iter().filter(|v| !v.is_finite()).count();
    for (fi, (m, n), pad) in (0..32).flat_map(|f| SHAPES.into_iter().flat_map(move |s| [0, 2].map(move |p| (f, s, p)))) {
        let (f, tag) = (flags(fi), format!("{:?} {m}x{n} pad {pad}", flags(fi)));
        let (col, dim) = (f.0 == Layout::ColMajor, if f.1 == Side::Left { m } else { n });
        let ((minor, major), lda) = (if col { (m, n) } else { (n, m) }, dim + pad);
        let a = tri(&mut seed, cast, col, f.2 == Uplo::Lower, dim, lda, |s, _| if f.4 == Diag::Unit { f64::NAN } else { lcg(s, 1.0, 2.0) });
        let b: Vec<T> = (0..(minor + pad) * (major - 1) + minor)
            .map(|k| cast(if k % (minor + pad) < minor { lcg(&mut seed, -1.0, 1.0) } else { SENTINEL })).collect();
        if (m, n, pad) == (9, 8, 2) { // alpha 0, A all NaN: B's logical entries become exactly 0, its padding stays
            cases += 1;
            match both(ob, ours, cast, f, m, n, 0.0, &vec![cast(f64::NAN); a.len()], lda, &b, minor + pad) {
                Ok((g, _)) if g.iter().all(|&v| v == 0.0) => {}
                r => fails.push(format!("{tag} alpha 0: {}", r.err().unwrap_or_else(|| "B not all exactly 0".into()))),
            }
        }
        cases += 1;
        let why = match both(ob, ours, cast, f, m, n, 0.75, &a, lda, &b, minor + pad) {
            Ok((g, w)) if !g.iter().chain(&w).all(|v| v.is_finite()) => format!("non-finite X: {} ours, {} OpenBLAS", nf(&g), nf(&w)),
            Ok((g, w)) => {
                let (err, tol) = (g.iter().zip(&w).fold(0.0f64, |e, (g, w)| e.max((g - w).abs())), 20.0 * eps * dim as f64 * amax(&w));
                if err <= tol { continue } else { format!("err {err:e} > tol {tol:e}") }
            }
            Err(e) => e,
        };
        fails.push(format!("{tag}: {why}"));
    }
    let (dim, nrhs, f) = (128, 4, (Layout::ColMajor, Side::Left, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit));
    let a = tri(&mut seed, cast, true, true, dim, dim, |_, i| lo.powf(i as f64 / (dim - 1) as f64));
    let b: Vec<T> = (0..dim * nrhs).map(|_| cast(lcg(&mut seed, -1.0, 1.0))).collect();
    let a_max = amax(&a.iter().map(|&v| v.into()).collect::<Vec<f64>>());
    let res = |x: &[f64]| (0..dim * nrhs).map(|ij| { let (i, j) = (ij % dim, ij / dim);
        ((0..=i).map(|k| a[i + k * dim].into() * x[k + j * dim]).sum::<f64>() - 0.75 * b[ij].into()).abs()
    }).fold(0.0f64, f64::max) / (a_max * amax(x));
    cases += 1;
    match both(ob, ours, cast, f, dim, nrhs, 0.75, &a, dim, &b, dim).map(|(g, w)| (nf(&g), nf(&w), res(&g), res(&w))) {
        Ok((0, 0, rg, rw)) if rg <= 4.0 * rw + 4.0 * eps * eps => println!("{sym} accuracy: residual {rg:e}, OpenBLAS {rw:e}"),
        Ok((ng, nw, rg, rw)) => fails.push(format!("accuracy: residual {rg:e} vs 4 x OpenBLAS {rw:e} + 4 eps², non-finite {ng}/{nw}")),
        Err(e) => fails.push(format!("accuracy: {e}")),
    }
    println!("{sym}: {cases} cases, {} failed", fails.len());
    assert!(fails.is_empty(), "{} of {cases} cases failed:\n{}", fails.len(), fails[..fails.len().min(10)].join("\n"));
}
#[test]
fn trsm_vs_openblas_f64() { trsm_suite::<f64>(f64::EPSILON, |x| x, trsm_f64, "cblas_dtrsm", 1e-6) }
#[test]
fn trsm_vs_openblas_f32() { trsm_suite::<f32>(f32::EPSILON as f64, |x| x as f32, trsm_f32, "cblas_strsm", 1e-3) }
