//! zgemm / cgemm vs OpenBLAS cblas_zgemm / cblas_cgemm (loaded through bismuth::dl): all 9 flag pairs x both layouts x
//! 5 shapes x {minimal, +3} leading dimensions x beta {0 with C all NaN, [0.5, -0.25]}, alpha [1.25, 0.5]. Pass: the
//! normwise complex-modulus bound below, every entry finite, C padding (sentinel) untouched, A/B padding NaN never read.
//! Plus one extreme-range case per precision (entries ~ (MAX/8)^(1/2), k = 4) that 3M's planes would overflow on.
#![cfg(feature = "bench")]
use bismuth::{cgemm, dl::Lib, zgemm, CTranspose::{self, *}, Layout};
use std::sync::Once;
type Bi<T> = fn(Layout, CTranspose, CTranspose, usize, usize, usize, [T; 2], &[[T; 2]], usize, &[[T; 2]], usize, [T; 2],
                &mut [[T; 2]], usize);
/// cblas_[zc]gemm: (layout, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc), blasint = i32, complex as void*.
type Ob<T> = unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, *const [T; 2], *const [T; 2], i32, *const [T; 2], i32,
                                  *const [T; 2], *mut [T; 2], i32);
type Dims = (usize, usize, usize); // (minor, major, ld) of a stored matrix
struct Ctx<T> { eps: f64, max: f64, cast: fn(f64) -> T, bi: Bi<T>, ob: Ob<T> }
const SENTINEL: f64 = -7777.25;
static THREADS: Once = Once::new();

/// Tiny LCG (Knuth's MMIX constants), top 53 bits mapped to [-1, 1).
fn unit(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// One case; `wide` = extreme range (entries (MAX/8)^(1/2) * [0.5, 1)), skipping entries where OpenBLAS overflows.
#[allow(clippy::too_many_arguments)]
fn case<T: Copy + Into<f64>>(x: &Ctx<T>, seed: &mut u64, layout: Layout, ta: CTranspose, tb: CTranspose,
                             (m, n, k): Dims, pad: usize, beta: [f64; 2], wide: bool) -> Result<(), String> {
    let rm = layout == Layout::RowMajor;
    let st = |r: usize, c: usize| if rm { (c, r, c + pad) } else { (r, c, r + pad) };
    let (sa, sb, sc) = (if ta == NoTrans { st(m, k) } else { st(k, m) }, if tb == NoTrans { st(k, n) } else { st(n, k) }, st(m, n));
    let logical = |s: Dims, i: usize| i % s.2 < s.0;
    let (scale, shift) = if wide { ((x.max / 8.0).sqrt() / 4.0, 3.0) } else { (1.0, 0.0) };
    let c = x.cast;
    let mut fill = |s: Dims, p: f64| -> Vec<[T; 2]> { (0..s.2 * (s.1 - 1) + s.0).map(|i| if logical(s, i) {
        [c(scale * (shift + unit(seed))), c(scale * (shift + unit(seed)))] } else { [c(p); 2] }).collect() };
    let (a, b, c0) = (fill(sa, f64::NAN), fill(sb, f64::NAN), fill(sc, SENTINEL));
    let zero = beta == [0.0; 2]; // OpenBLAS gets C = 0, bismuth C = NaN: beta == 0 must not read C
    let init = |v: f64| -> Vec<[T; 2]> { c0.iter().enumerate().map(|(i, &e)| if zero && logical(sc, i) { [c(v); 2] } else { e }).collect() };
    let (mut want, mut got) = (init(0.0), init(f64::NAN));
    let (al, be) = ([c(1.25), c(0.5)], [c(beta[0]), c(beta[1])]);
    let code = |t: CTranspose| match t { NoTrans => 111, Trans => 112, ConjTrans => 113 };
    let i = |v: usize| i32::try_from(v).unwrap();
    // SAFETY: `ob` is cblas_[zc]gemm with its exact CBLAS signature (Ob); A, B and C are `fill`ed to the minimal BLAS
    // length for these dimensions and leading dimensions, and alpha / beta outlive the call.
    unsafe { (x.ob)(if rm { 101 } else { 102 }, code(ta), code(tb), i(m), i(n), i(k), &al, a.as_ptr(), i(sa.2), b.as_ptr(),
                    i(sb.2), &be, want.as_mut_ptr(), i(sc.2)) };
    (x.bi)(layout, ta, tb, m, n, k, al, &a, sa.2, &b, sb.2, be, &mut got, sc.2);
    let f = |v: [T; 2]| -> (f64, f64) { (v[0].into(), v[1].into()) };
    let amax = |s: Dims, v: &[[T; 2]]| v.iter().enumerate().filter(|&(i, _)| logical(s, i)).fold(0.0f64, |acc, (_, &e)| acc.max(f(e).0.hypot(f(e).1)));
    let t = 10.0 * x.eps * (k as f64).sqrt(); // eps first, so the extreme case's bound stays finite
    let cn = if zero { 0.0 } else { beta[0].hypot(beta[1]) * amax(sc, &c0) };
    let bound = t * 1.25f64.hypot(0.5) * amax(sa, &a) * amax(sb, &b) * k as f64 + t * cn;
    let (mut err, mut seen) = (0.0f64, 0);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let ((gr, gi), (wr, wi)) = (f(g), f(w));
        if !logical(sc, i) {
            if gr.to_bits() != SENTINEL.to_bits() || gi.to_bits() != SENTINEL.to_bits() { return Err(format!("C padding modified at {i}")); }
            continue;
        }
        if !(wr.is_finite() && wi.is_finite()) { if wide { continue; } return Err(format!("OpenBLAS non-finite at {i}; harness bug")); }
        if !(gr.is_finite() && gi.is_finite()) { return Err(format!("non-finite C at {i}: [{gr}, {gi}] vs OpenBLAS [{wr}, {wi}]")); }
        (err, seen) = (err.max((gr - wr).hypot(gi - wi)), seen + 1);
    }
    if seen > 0 && bound.is_finite() && err <= bound { Ok(()) } else { Err(format!("err {err:e} > bound {bound:e} ({seen} entries)")) }
}

fn run<T: Copy + Into<f64>>(x: Ctx<T>) {
    // SAFETY: set_threads needs no other thread inside OpenBLAS during the call. The harness runs this binary's tests on
    // parallel threads, so the call sits in a Once: it runs once, and every test blocks here before its first OpenBLAS call.
    THREADS.call_once(|| unsafe { Lib::blas().set_threads(1) });
    assert!(Lib::blas().path().contains("libopenblas"), "reference is {}, not OpenBLAS", Lib::blas().path());
    let (mut fails, mut total, mut seed, flags) = (Vec::new(), 0, 0xC0_3A11u64, [NoTrans, Trans, ConjTrans]);
    for layout in [Layout::ColMajor, Layout::RowMajor] { for ta in flags { for tb in flags {
        for shape in [(1, 1, 1), (7, 5, 3), (33, 17, 65), (64, 64, 64), (130, 7, 31)] { for pad in [0, 3] { for beta in [[0.0; 2], [0.5, -0.25]] {
            total += 1;
            if let Err(e) = case(&x, &mut seed, layout, ta, tb, shape, pad, beta, false) {
                fails.push(format!("{layout:?} {ta:?}/{tb:?} {shape:?} pad {pad} beta {beta:?}: {e}"));
            }
        } } }
    } } }
    total += 1;
    if let Err(e) = case(&x, &mut seed, Layout::ColMajor, NoTrans, NoTrans, (7, 5, 4), 0, [0.5, -0.25], true) {
        fails.push(format!("extreme range ColMajor NoTrans/NoTrans (7, 5, 4): {e}"));
    }
    assert!(fails.is_empty(), "{} of {total} cases failed:\n{}", fails.len(), fails[..fails.len().min(10)].join("\n"));
}

#[test]
fn zgemm_vs_openblas() {
    // SAFETY: cblas_zgemm has exactly the Ob<f64> signature (complex arguments are void* to interleaved double pairs).
    let ob = unsafe { Lib::blas().sym::<Ob<f64>>("cblas_zgemm") };
    run(Ctx { eps: f64::EPSILON, max: f64::MAX, cast: |v| v, bi: zgemm, ob });
}

#[test]
fn cgemm_vs_openblas() {
    // SAFETY: cblas_cgemm has exactly the Ob<f32> signature (complex arguments are void* to interleaved float pairs).
    let ob = unsafe { Lib::blas().sym::<Ob<f32>>("cblas_cgemm") };
    run(Ctx { eps: f32::EPSILON as f64, max: f32::MAX as f64, cast: |v| v as f32, bi: cgemm, ob });
}
