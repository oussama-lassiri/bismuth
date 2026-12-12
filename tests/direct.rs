//! Direct-path coverage: column-major NN with m % MR == 0 (MR 8 f64, 16 f32), n % 4 == 0, k <= 128 (n <= 32: k <= 1024
//! in chunks of 64), plus row-major NN shapes lib.rs maps onto it; long_k_tail: k = 1024 and 65 536 (packed) tails that
//! each chunk partial rounds away in C (audit F4). Results only, vs OpenBLAS, with tests/correctness.rs rules and tolerance:
//! no NaN (C all-NaN when beta == 0), err <= tol, C padding bit-identical, A/B padding NaN, minimal BLAS lengths.
//! misaligned_a: A starting o in {0, 1, 2, MR/2, MR-1} elements past a 64-byte boundary (A1 shifted row strips), C padded.
#[path = "../src/ffi_openblas.rs"]
mod ffi_openblas;

use bismuth::{gemm_f32, gemm_f64, Layout, Transpose, Transpose::NoTrans};

type Gemm<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Blas<T> = fn(bool, bool, bool, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Shape = (usize, usize, usize);
const C_SENTINEL: f64 = -7777.25;

/// splitmix64 mapped to [-1, 1), as in tests/correctness.rs.
fn unit(s: &mut u64) -> f64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

// The setter affects the entire OpenBLAS instance. All reference calls
// wait for the same initialization, including tests run on other threads.
fn single_thread_reference() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| ffi_openblas::set_num_threads(1));
}

/// Runs every shape x alpha {1, -1, 2.37} x beta {0, 1, 2.37} x {tight, padded (3, 5, 7)} ld.
fn run<T: Copy + Into<f64>>(eps: f64, cast: fn(f64) -> T, gemm: Gemm<T>, blas: Blas<T>, col: &[Shape], row: &[Shape]) {
    single_thread_reference();
    let (mut fails, mut total, mut seed) = (Vec::new(), 0, 0xD1EC_7000u64);
    let shapes = col.iter().map(|&s| (Layout::ColMajor, s)).chain(row.iter().map(|&s| (Layout::RowMajor, s)));
    for (layout, (m, n, k)) in shapes {
        for (alpha, beta, pad) in [1.0, -1.0, 2.37].into_iter().flat_map(|a| [0.0, 1.0, 2.37].into_iter()
            .flat_map(move |b| [(0, 0, 0), (3, 5, 7)].into_iter().map(move |p| (a, b, p)))) {
            let rm = layout == Layout::RowMajor; // st: (minor, major, ld) of a stored rows x cols matrix.
            let st = |r: usize, c: usize, p: usize| if rm { (c, r, c + p) } else { (r, c, r + p) };
            let (sa, sb, sc) = (st(m, k, pad.0), st(k, n, pad.1), st(m, n, pad.2));
            let logical = |s: (usize, usize, usize), i: usize| i % s.2 < s.0;
            let mut fill = |s: (usize, usize, usize), p: f64| -> Vec<T> {
                (0..s.2 * (s.1 - 1) + s.0).map(|i| cast(if logical(s, i) { unit(&mut seed) } else { p })).collect()
            };
            let (a, b, c0) = (fill(sa, f64::NAN), fill(sb, f64::NAN), fill(sc, C_SENTINEL));
            let amax = |s, v: &[T]| (0..v.len()).filter(|&i| logical(s, i)).fold(0.0f64, |x, i| x.max(v[i].into().abs()));
            let init = |v: f64| -> Vec<T> { (0..c0.len()).map(|i| if logical(sc, i) && beta == 0.0 { cast(v) } else { c0[i] }).collect() };
            let (mut want, mut got) = (init(0.0), init(f64::NAN));
            blas(rm, false, false, m, n, k, cast(alpha), &a, sa.2, &b, sb.2, cast(beta), &mut want, sc.2);
            gemm(layout, NoTrans, NoTrans, m, n, k, cast(alpha), &a, sa.2, &b, sb.2, cast(beta), &mut got, sc.2);
            let c_norm = if beta == 0.0 { 0.0 } else { amax(sc, &c0) };
            let tol = eps * (k as f64).sqrt() * (amax(sa, &a) * amax(sb, &b) * cast(alpha).into().abs() + c_norm * cast(beta).into().abs());
            let mut err: Result<f64, String> = Ok(0.0);
            for (i, (g, w)) in got.iter().map(|&x| x.into()).zip(want.iter().map(|&x| x.into())).enumerate() {
                err = err.and_then(|e: f64| match (logical(sc, i), g, w) {
                    (false, g, _) if g.to_bits() != C_SENTINEL.to_bits() => Err(format!("C padding modified at {i}: {g}")),
                    (false, ..) => Ok(e),
                    (_, _, w) if w.is_nan() => Err(format!("OpenBLAS NaN at {i}; harness bug")),
                    (_, g, _) if g.is_nan() => Err(format!("NaN in C at {i} (beta == 0 must not read C)")),
                    _ => Ok(e.max((g - w).abs())),
                });
            }
            total += 1;
            let why = match err { Ok(e) if e <= tol => continue, Ok(e) => format!("err {e:e} > tol {tol:e}"), Err(w) => w };
            fails.push(format!("{layout:?} {m}x{n}x{k} a={alpha} b={beta} pad={pad:?}: {why}"));
        }
    }
    assert!(fails.is_empty(), "{} of {total} cases failed:\n{}", fails.len(), fails[..fails.len().min(10)].join("\n"));
}

#[test]
fn direct_shapes_f64() {
    let col = [(8, 4, 1), (16, 16, 16), (32, 32, 32), (64, 64, 64), (16, 4096, 64), (4096, 16, 64), (48, 100, 7), (128, 4, 31), (16, 8, 128), (24, 12, 128)];
    run::<f64>(1e-12, |x| x, gemm_f64, ffi_openblas::dgemm, &col, &[(4, 16, 9), (100, 48, 128), (12, 32, 1)]);
    // k > 128 with n <= 32 (k-chunks of 64): n <= m, then n > m; row-major swaps m and n onto the same column-major call.
    let k_big = [(64, 8, 300), (256, 32, 1000), (8, 16, 300), (8, 32, 513)];
    let row: Vec<Shape> = k_big.iter().map(|&(m, n, k)| (n, m, k)).collect();
    run::<f64>(1e-12, |x| x, gemm_f64, ffi_openblas::dgemm, &k_big, &row);
}

#[test]
fn direct_shapes_f32() {
    let col = [(16, 4, 1), (16, 16, 16), (32, 32, 32), (64, 64, 64), (16, 4096, 64), (4096, 16, 64), (32, 100, 7), (128, 4, 31), (16, 8, 128), (32, 12, 128)];
    run::<f32>(1e-4, |x| x as f32, gemm_f32, ffi_openblas::sgemm, &col, &[(4, 32, 9), (100, 64, 128), (12, 32, 1)]);
    let k_big = [(64, 16, 513), (256, 32, 1000), (16, 32, 300)]; // as in direct_shapes_f64
    let row: Vec<Shape> = k_big.iter().map(|&(m, n, k)| (n, m, k)).collect();
    run::<f32>(1e-4, |x| x as f32, gemm_f32, ffi_openblas::sgemm, &k_big, &row);
}

/// Audit F4: tight NN, alpha 1, beta 0 (C NaN), A all ones, each of n = 4 B columns = k/2 ones then k/2 x `tail`.
fn tail_case<T: Copy + Into<f64>>(eps: f64, cast: fn(f64) -> T, gemm: Gemm<T>, blas: Blas<T>, m: usize, k: usize, tail: f64) -> Option<String> {
    let (n, a) = (4, vec![cast(1.0); m * k]);
    let b: Vec<T> = (0..k * n).map(|i| cast(if i % k < k / 2 { 1.0 } else { tail })).collect();
    let (mut want, mut got) = (vec![cast(0.0); m * n], vec![cast(f64::NAN); m * n]);
    blas(false, false, false, m, n, k, cast(1.0), &a, m, &b, k, cast(0.0), &mut want, m);
    gemm(Layout::ColMajor, NoTrans, NoTrans, m, n, k, cast(1.0), &a, m, &b, k, cast(0.0), &mut got, m);
    let tol = eps * (k as f64).sqrt(); // |A|max = |B|max = |alpha| = 1, beta = 0
    let mut err = 0.0f64;
    for (i, (g, w)) in got.iter().map(|&x| x.into()).zip(want.iter().map(|&x| x.into())).enumerate() {
        if w.is_nan() { return Some(format!("OpenBLAS NaN at {i}; harness bug")); }
        if g.is_nan() { return Some(format!("NaN in C at {i} (beta == 0 must not read C)")); }
        err = err.max((g - w).abs());
    }
    (err > tol).then(|| format!("{m}x{n}x{k} tail={tail:e}: err {err:e} > tol {tol:e} (C[0] {}, OpenBLAS {})", got[0].into(), want[0].into()))
}

#[test]
fn long_k_tail() {
    single_thread_reference(); // 64-term partials of the tail: half an ulp of 512 at k = 1024, of 32 768 at 65 536
    let fails: Vec<String> = [
        tail_case::<f32>(1e-4, |x| x as f32, gemm_f32, ffi_openblas::sgemm, 32, 1024, 2f64.powi(-21)),
        // Not k = 65 536, tail 2^-15: OpenBLAS is 0.195 from exact there (7.6x tol), so it cannot be the reference.
        tail_case::<f32>(1e-4, |x| x as f32, gemm_f32, ffi_openblas::sgemm, 32, 8192, 2f64.powi(-18)),
        tail_case::<f64>(1e-12, |x| x, gemm_f64, ffi_openblas::dgemm, 16, 1024, 2f64.powi(-50)),
        tail_case::<f64>(1e-12, |x| x, gemm_f64, ffi_openblas::dgemm, 16, 65_536, 2f64.powi(-44)),
    ].into_iter().flatten().collect();
    assert!(fails.is_empty(), "{} of 4 cases failed:\n{}", fails.len(), fails.join("\n"));
}

/// A1: A starts `o` elements past 64 bytes (NaN around it); lda m, m + MR, once m + 1; alpha 1.25, beta 0 / 0.5; `run`'s rules.
fn misaligned_case<T: Copy + Into<f64>>(eps: f64, cast: fn(f64) -> T, gemm: Gemm<T>, blas: Blas<T>, mr: usize, big: Shape) -> Vec<String> {
    let (mut fails, mut seed) = (Vec::new(), 0xA1_7200u64);
    let lds = [(32 * mr, 8, 70), (32 * mr, 12, 64), big, (64 * mr, 4, 130)].into_iter().flat_map(|s| [(s, 0), (s, mr)]).chain([((32 * mr, 8, 70), 1)]);
    for (((m, n, k), pad), o, beta) in lds.flat_map(|l| [0, 1, 2, mr / 2, mr - 1].into_iter().flat_map(move |o| [0.0, 0.5].map(|b| (l, o, b)))) {
        let (lda, ldc) = (m + pad, m + 7);
        let mut v = vec![cast(f64::NAN); lda * k + 64];
        let a0 = v.as_ptr().align_offset(64) + o;
        let a = &mut v[a0..a0 + lda * (k - 1) + m];
        assert_eq!(a.as_ptr() as usize % 64, o * size_of::<T>(), "A not o elements past a 64-byte boundary");
        a.iter_mut().enumerate().filter(|(i, _)| i % lda < m).for_each(|(_, x)| *x = cast(unit(&mut seed)));
        let b: Vec<T> = (0..k * n).map(|_| cast(unit(&mut seed))).collect();
        let c0: Vec<T> = (0..ldc * n).map(|i| cast(if i % ldc >= m { C_SENTINEL } else { unit(&mut seed) })).collect();
        let init = |v: f64| -> Vec<T> { (0..c0.len()).map(|i| if i % ldc < m && beta == 0.0 { cast(v) } else { c0[i] }).collect() };
        let (mut want, mut got) = (init(0.0), init(f64::NAN));
        blas(false, false, false, m, n, k, cast(1.25), a, lda, &b, k, cast(beta), &mut want, ldc);
        gemm(Layout::ColMajor, NoTrans, NoTrans, m, n, k, cast(1.25), a, lda, &b, k, cast(beta), &mut got, ldc);
        let amax = |v: &[T], ld: usize| v.iter().enumerate().filter(|(i, _)| i % ld < m).fold(0.0f64, |x, (_, &y)| x.max(y.into().abs()));
        let tol = eps * (k as f64).sqrt() * (amax(a, lda) * amax(&b, k) * 1.25 + if beta == 0.0 { 0.0 } else { amax(&c0, ldc) * beta });
        let err = got.iter().zip(&want).enumerate().try_fold(0.0f64, |e, (i, (&g, &w))| match (i % ldc < m, g.into(), w.into()) {
            (false, g, _) if g.to_bits() != C_SENTINEL.to_bits() => Err(format!("C padding modified at {i}: {g}")),
            (false, ..) => Ok(e),
            (_, _, w) if w.is_nan() => Err(format!("OpenBLAS NaN at {i}; harness bug")),
            (_, g, _) if g.is_nan() => Err(format!("NaN in C at {i} (beta == 0 must not read C)")),
            (_, g, w) => Ok(e.max((g - w).abs())),
        });
        let why = match err { Ok(e) if e <= tol => continue, Ok(e) => format!("err {e:e} > tol {tol:e}"), Err(w) => w };
        fails.push(format!("{m}x{n}x{k} lda={lda} o={o} b={beta}: {why}"));
    }
    fails
}

#[test]
fn misaligned_a() {
    single_thread_reference();
    let mut fails = misaligned_case::<f64>(1e-12, |x| x, gemm_f64, ffi_openblas::dgemm, 8, (1024, 32, 500));
    fails.extend(misaligned_case::<f32>(1e-4, |x| x as f32, gemm_f32, ffi_openblas::sgemm, 16, (512, 32, 1000)));
    assert!(fails.is_empty(), "{} of 180 cases failed:\n{}", fails.len(), fails[..fails.len().min(10)].join("\n"));
}

// FMA keeps the second term finite. The final row and K term hit both tails.
#[test]
#[cfg(target_arch = "x86_64")]
fn fused_single_rhs() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") { return; }
    fn check<T: Copy + Into<f64>>(g: Gemm<T>, cast: fn(f64) -> T, huge: f64) {
        let (m,k,ld) = (513,2049,516);
        let mut a = vec![cast(f64::NAN); (k-1)*ld+m];
        for col in a.chunks_mut(ld) { col[..m].fill(cast(0.)); }
        for i in 0..m-1 { a[i] = cast(-huge); a[ld+i] = cast(huge); }
        a[(k-1)*ld+m-1] = cast(7.);
        for (t, inc) in [(NoTrans,1), (Transpose::Trans,3)] {
            let mut b = vec![cast(f64::NAN); (k-1)*inc+1];
            for v in b.iter_mut().step_by(inc) { *v = cast(1.); }
            b[inc] = cast(2.);
            let mut c = vec![cast(f64::NAN); m];
            g(Layout::ColMajor,NoTrans,t,m,1,k,cast(1.),&a,ld,&b,if t==NoTrans {k} else {inc},cast(0.),&mut c,ld);
            assert!(c[..m-1].iter().all(|&x| x.into() == cast(huge).into()));
            assert_eq!(c[m-1].into(), 7.);
        }
    }
    check(gemm_f32, |x| x as f32, 3e38);
    check(gemm_f64, |x| x, 1e308);
}

#[test]
fn direct_b_after_packing_a() {
    // Six-, four- and eight-column endings, the second A block, odd K tails,
    // a narrow matrix past the direct cutoff and row-major normalization.
    let col = [(80,36,129), (192,40,385), (320,44,513), (576,42,257), (128,32,1025), (96,52,257), (144,56,131)];
    let row: Vec<Shape> = col.iter().map(|&(m,n,k)| (n,m,k)).collect();
    run::<f64>(1e-12, |x| x, gemm_f64, ffi_openblas::dgemm, &col, &row);
    run::<f32>(1e-4, |x| x as f32, gemm_f32, ffi_openblas::sgemm, &col, &row);
}

#[test]
#[cfg(target_arch = "x86_64")]
fn packed_epilogue_range() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") { return; }
    // fma(MAX, 1.5, -MAX) must stay finite in the last full six-column tile.
    macro_rules! check { ($t:ty, $gemm:ident) => {{
        let mut a = [0.0; 16 * 129]; a[0] = 1.5;
        let mut b = [0.0; 129 * 44]; b[36 * 129] = 1.0;
        // A 44-column output must fall back, while all 42 columns can use six-wide tiles.
        for (n, beta) in [(44, 1.0), (42, 2.0)] {
            let mut c = [0.0; 16 * 44]; c[36 * 16] = -<$t>::MAX / beta;
            $gemm(Layout::ColMajor, NoTrans, NoTrans, 16, n, 129, <$t>::MAX, &a, 16,
                  &b[..129 * n], 129, beta, &mut c[..16 * n], 16);
            assert_eq!(c[36 * 16], <$t>::MAX / 2.0);
        }
    }} }
    check!(f64, gemm_f64);
    check!(f32, gemm_f32);
}
