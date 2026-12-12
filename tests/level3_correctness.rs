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
// Include the first parallel right-side solve and partial row strips in both storage layouts.
const SHAPES: [(usize, usize); 10] = [
    (1, 1), (5, 3), (8, 9), (9, 8), (17, 64), (65, 33), (130, 20), (128, 64), (129, 257), (257, 129),
];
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
use bismuth::{gemm_f32, gemm_f64, syrk_f32, syrk_f64, batch::*, Transpose::{NoTrans, Trans}};
type CSyrk<T> = unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, T, *const T, c_int, T, *mut T, c_int);
type Syrk<T> = fn(Layout, Uplo, Transpose, usize, usize, T, &[T], usize, T, &mut [T], usize);
type Gemm<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Batched<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[&[T]], usize, &[&[T]], usize, T, &mut [&mut [T]], usize);
type Strided<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, usize, &[T], usize, usize, T, &mut [T], usize, usize, usize);
/// (ld, minimal length) of an `r x c` matrix whose leading dimension has `pad` extra slots, by the gemm storage rule.
fn store(col: bool, r: usize, c: usize, pad: usize) -> (usize, usize) {
    let ((minor, major), ld) = (if col { (r, c) } else { (c, r) }, if col { r } else { c }.max(1) + pad);
    (ld, if minor == 0 || major == 0 { 0 } else { ld * (major - 1) + minor })
}
fn syrk_suite<T: Copy + Into<f64>>(eps: f64, cast: fn(f64) -> T, bits: fn(T) -> u64, snan: T, big: i32, ours: Syrk<T>, sym: &str) {
    let _lock = OPENBLAS.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the OPENBLAS lock makes this test thread the only one using OpenBLAS; this precedes every other call.
    unsafe { Lib::blas().set_threads(1) };
    // SAFETY: OpenBLAS's cblas_dsyrk / cblas_ssyrk have exactly the CSyrk<f64> / CSyrk<f32> signature.
    let ob: CSyrk<T> = unsafe { Lib::blas().sym(sym) };
    let (mut fails, mut cases, mut seed) = (Vec::<String>::new(), 0, 0xB3E0_5112u64);
    for (fi, (n, k), pad) in (0..8).flat_map(|f| [(1, 1), (5, 3), (9, 17), (65, 7), (129, 33), (130, 65), (303, 193), (257, 513)].into_iter().flat_map(move |s| [0, 3].map(move |p| (f, s, p)))) {
        let (col, up, tr) = (fi & 1 == 0, fi & 2 == 0, fi & 4 != 0);
        let (l, u, t) = ([Layout::ColMajor, Layout::RowMajor][fi & 1], [Uplo::Upper, Uplo::Lower][fi >> 1 & 1], [NoTrans, Trans][fi >> 2]);
        let (tag, _) = (format!("{l:?} {u:?} {t:?} n {n} k {k} pad {pad}"), cases += 5);
        let lda_len = |k: usize| if tr { store(col, k, n, pad) } else { store(col, n, k, pad) };
        let ((lda, alen), (ldc, clen)) = (lda_len(k), store(col, n, n, pad));
        let in_tri = |x: usize| { let (r, s) = (x % ldc, x / ldc); let (i, j) = if col { (r, s) } else { (s, r) }; r < n && if up { i <= j } else { i >= j } };
        let a: Vec<T> = (0..alen).map(|x| cast(if x % lda < if col == tr { k } else { n } { lcg(&mut seed, -1.0, 1.0) } else { f64::NAN })).collect();
        for (alpha, beta, fill) in [(0.75, 0.5, None), (-1.0, 1.0, None), (-1.25, 0.0, Some(f64::NAN))] { // beta 0: NaN in C is overwritten
            let c0: Vec<T> = (0..clen).map(|x| cast(if !in_tri(x) { SENTINEL } else { fill.unwrap_or_else(|| lcg(&mut seed, -1.0, 1.0)) })).collect();
            let (mut got, mut want) = (c0.clone(), c0.clone());
            // SAFETY: a, want have minimal CBLAS lengths for these flags and sizes (far inside c_int); the lock gives sole use.
            unsafe { ob(101 + col as c_int, 121 + !up as c_int, 111 + tr as c_int, n as c_int, k as c_int, cast(alpha),
                        a.as_ptr(), lda as c_int, cast(beta), want.as_mut_ptr(), ldc as c_int) };
            ours(l, u, t, n, k, cast(alpha), &a, lda, cast(beta), &mut got, ldc);
            let (g, w): (Vec<f64>, Vec<f64>) = (0..clen).filter(|&x| in_tri(x)).map(|x| (got[x].into(), want[x].into())).unzip();
            let err = g.iter().zip(&w).fold(0.0f64, |e, (g, w)| e.max((g - w).abs()));
            if let Some(x) = (0..clen).find(|&x| !in_tri(x) && bits(got[x]) != bits(c0[x])) {
                fails.push(format!("{tag} beta {beta}: opposite triangle or padding modified at {x}"));
            } else if err > 8.0 * eps * (k as f64 + 2.0) || !g.iter().chain(&w).all(|v| v.is_finite()) { // max is NaN-blind
                fails.push(format!("{tag} beta {beta}: err {err:e}, {} non-finite", g.iter().chain(&w).filter(|v| !v.is_finite()).count()));
            }
        }
        let c0: Vec<T> = (0..clen).map(|x| if in_tri(x) { snan } else { cast(SENTINEL) }).collect();
        for (kk, alpha, a) in [(k, 0.0, vec![cast(f64::NAN); alen]), (0, 1.0, vec![])] { // beta 1: C bit-identical, sNaN too
            let mut got = c0.clone();
            ours(l, u, t, n, kk, cast(alpha), &a, lda_len(kk).0, cast(1.0), &mut got, ldc);
            if got.iter().zip(&c0).any(|(g, c)| bits(*g) != bits(*c)) { fails.push(format!("{tag} k {kk} alpha {alpha} beta 1: C changed")) }
        }
    }
    for fi in 0..4 { // sparse k = 513: 257 squares of 2^big would overflow before alpha = 2^-16 scales them
        let (l, u) = ([Layout::ColMajor, Layout::RowMajor][fi & 1], [Uplo::Upper, Uplo::Lower][fi >> 1]);
        let a: Vec<T> = (0..513).map(|p| cast(if p % 2 == 0 { 2f64.powi(big) } else { 0.0 })).collect();
        let (mut c, want, _) = (vec![cast(f64::NAN)], 257.0 * 2f64.powi(2 * big - 16), cases += 1);
        ours(l, u, Trans, 1, 513, cast(2f64.powi(-16)), &a, if fi & 1 == 0 { 513 } else { 1 }, cast(0.0), &mut c, 1);
        if c[0].into() != want { fails.push(format!("sparse overflow {l:?} {u:?}: {} != {want:e}", c[0].into())) }
    }
    // The first K panel alone overflows if beta*C is added before cancellation.
    let (n, k, e) = (256, 1024, if big == 60 { 126 } else { 1022 });
    let mut a = vec![cast(0.); n*k];
    for j in 0..k { a[j*n] = cast(1.); a[j*n+1] = cast(if j < 512 { 1. } else { -1. }); }
    for (u, i) in [(Uplo::Upper,n), (Uplo::Lower,1)] {
        let mut c = vec![cast(0.); n*n];
        c[i] = cast(3. * 2f64.powi(e));
        ours(Layout::ColMajor, u, NoTrans, n, k, cast(2f64.powi(e-8)), &a, n, cast(1.), &mut c, n);
        assert_eq!(c[i].into(), 3. * 2f64.powi(e));
        cases += 1;
    }
    println!("{sym}: {cases} cases, {} failed", fails.len());
    assert!(fails.is_empty(), "{} of {cases} cases failed:\n{}", fails.len(), fails[..fails.len().min(10)].join("\n"));
}
#[test]
fn syrk_against_openblas() {
    syrk_suite::<f64>(f64::EPSILON, |x| x, f64::to_bits, f64::from_bits(0x7FF0_0000_0000_0001), 508, syrk_f64, "cblas_dsyrk");
    syrk_suite::<f32>(f32::EPSILON as f64, |x| x as f32, |x| x.to_bits() as u64, f32::from_bits(0x7F80_0001), 60, syrk_f32, "cblas_ssyrk");
}
/// Both batch APIs against one gemm per item, bit-exact over all of C (strided gaps included).
fn batch_suite<T: Copy + Send + Sync>(cast: fn(f64) -> T, bits: fn(T) -> u64, gemm: Gemm<T>, batched: Batched<T>, strided: Strided<T>) {
    let mut seed = 0xB3E0_BA7Cu64;
    let mut rnd = |n: usize| -> Vec<T> { (0..n).map(|_| cast(lcg(&mut seed, -1.0, 1.0))).collect() };
    let same = |x: &[T], y: &[T]| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| bits(*p) == bits(*q));
    // (64, 64, 64, 16): batch * m * n * k = 2^22 >= 2^20 takes the pool path on more than one thread.
    for (fi, (m, n, k, batch)) in (0..8).flat_map(|f| [(5, 7, 3, 6), (64, 64, 64, 16), (3, 2, 0, 4), (9, 1, 5, 1)].map(move |s| (f, s))) {
        let (col, l, ta, tb) = (fi & 1 == 0, [Layout::ColMajor, Layout::RowMajor][fi & 1], [NoTrans, Trans][fi >> 1 & 1], [NoTrans, Trans][fi >> 2]);
        let ((ar, ac), (br, bc)) = (if ta == Trans { (k, m) } else { (m, k) }, if tb == Trans { (n, k) } else { (k, n) });
        let ((lda, alen), (ldb, blen), (ldc, clen)) = (store(col, ar, ac, 1), store(col, br, bc, 2), store(col, m, n, 1));
        let (sb, sc, tag) = (blen + 1, clen + 2, format!("{l:?} {ta:?} {tb:?} {m}x{n}x{k} batch {batch}")); // gaps stay untouched
        let (a, b, c0) = (rnd((alen + 3) * batch), rnd(sb * batch), rnd(sc * batch));
        for sa in [alen + 3, 0] { // 0: every item broadcasts A item 0
            let (mut want, mut got, mut got2) = (c0.clone(), c0.clone(), c0.clone());
            for i in 0..batch { gemm(l, ta, tb, m, n, k, cast(0.75), &a[i * sa..], lda, &b[i * sb..], ldb, cast(-0.5), &mut want[i * sc..], ldc) }
            strided(l, ta, tb, m, n, k, cast(0.75), &a, lda, sa, &b, ldb, sb, cast(-0.5), &mut got, ldc, sc, batch);
            assert!(same(&got, &want), "strided {tag} stride_a {sa}: differs from per-item gemm");
            let (ai, bi): (Vec<&[T]>, Vec<&[T]>) = (0..batch).map(|i| (&a[i * sa..][..alen], &b[i * sb..][..blen])).unzip();
            batched(l, ta, tb, m, n, k, cast(0.75), &ai, lda, &bi, ldb, cast(-0.5), &mut got2.chunks_mut(sc).map(|c| &mut c[..clen]).collect::<Vec<_>>(), ldc);
            assert!(same(&got2, &want), "batched {tag} stride_a {sa}: differs from per-item gemm");
        }
    }
    let (keep, ones) = (rnd(8), [cast(1.0); 4]);
    let mut c = keep.clone();
    strided(Layout::ColMajor, NoTrans, NoTrans, 2, 2, 2, cast(1.0), &[], 2, 4, &[], 2, 4, cast(0.0), &mut c, 2, 4, 0);
    batched(Layout::ColMajor, NoTrans, NoTrans, 2, 2, 2, cast(1.0), &[], 2, &[], 2, cast(0.0), &mut [], 2);
    assert!(same(&c, &keep), "empty batch modified C");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| // stride_c 3 < C extent 4: items would overlap
        strided(Layout::ColMajor, NoTrans, NoTrans, 2, 2, 1, cast(1.0), &ones, 2, 2, &ones, 1, 2, cast(0.0), &mut c, 2, 3, 2)));
    let msg = r.err().and_then(|e| e.downcast_ref::<String>().cloned()).unwrap_or_default();
    assert!(msg.contains("stride_c") && same(&c, &keep), "overlapping C: panic {msg:?}, C unchanged {}", same(&c, &keep));
}
#[test]
fn batch_against_gemm() {
    batch_suite::<f64>(|x| x, f64::to_bits, gemm_f64, gemm_batched_f64, gemm_strided_batched_f64);
    batch_suite::<f32>(|x| x as f32, |x| x.to_bits() as u64, gemm_f32, gemm_batched_f32, gemm_strided_batched_f32);
}
