//! LU by normwise backward bounds (row-sum inf norm, see `check`) on column-major random, diagonally dominant and
//! near-singular matrices; pivots, finite outputs, singular and empty cases. With `bench`, a small f64 crosscheck against
//! the OpenBLAS LAPACK reference, whose results are never used as bismuth's.
use bismuth::{Layout, Layout::ColMajor, Transpose::{self, NoTrans, Trans}};
type Getrf<T> = fn(usize, usize, &mut [T], usize, &mut [usize]) -> Result<(), usize>;
type Getrs<T> = fn(Transpose, usize, usize, &[T], usize, &[usize], &mut [T], usize);
type Gesv<T> = fn(usize, usize, &mut [T], usize, &mut [usize], &mut [T], usize) -> Result<(), usize>;
type Gemm<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
/// (getrf, getrs, gesv, getri, gemm, cast, eps, tol, scale of the near-singular family's small column)
type Ops<T> = (Getrf<T>, Getrs<T>, Gesv<T>, fn(usize, &mut [T], usize, &[usize]) -> Result<(), usize>, Gemm<T>, fn(f64) -> T, f64, f64, f64);
const O64: Ops<f64> = (bismuth::getrf_f64, bismuth::getrs_f64, bismuth::gesv_f64, bismuth::getri_f64, bismuth::gemm_f64,
    |x| x, f64::EPSILON, 1e-12, 1e-9);
const O32: Ops<f32> = (bismuth::getrf_f32, bismuth::getrs_f32, bismuth::gesv_f32, bismuth::getri_f32, bismuth::gemm_f32,
    |x| x as f32, f32::EPSILON as f64, 1e-4, 1e-3);
/// Right-hand sides per solve. Held for each test's whole run: the LAPACK reference's thread setter mutates unsynchronized globals.
const NRHS: usize = 3; static OPENBLAS: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn unit(s: &mut u64) -> f64 { // splitmix64 mapped to [-1, 1)
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15); let z = (*s ^ (*s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}
/// Row-sum infinity norm of the column-major `r x c` matrix `m` (ld `r`); `t`: of its transpose.
fn norm<T: Copy + Into<f64>>(m: &[T], r: usize, c: usize, t: bool) -> f64 {
    assert!(m.iter().all(|&v| v.into().is_finite()), "non-finite operand or residual");
    let (o, i_) = if t { (c, r) } else { (r, c) };
    (0..o).map(|i| (0..i_).map(|j| m[if t { j + i * r } else { i + j * r }].into().abs()).sum::<f64>()).fold(0.0, f64::max)
}
/// Family `f`: 0 random in [-1, 1), 1 plus n + 1 on the diagonal, 2 random with column n / 2 scaled by `small`. Bounds:
/// getrf ||PA - LU|| / (||A|| n eps) < 50, pivots in i..n, |L| <= 1; getrs NoTrans/Trans and gesv ||op(A)X - B|| /
/// (||op(A)|| ||X|| + ||B||) and getri ||A A^-1 - I|| / (||A|| ||A^-1||) < tol sqrt(n).
fn check<T: Copy + Into<f64>>(o: Ops<T>, n: usize, f: usize, s: &mut u64) {
    let ((getrf, getrs, gesv, getri, gemm, cast, eps, tol, small), ctx) = (o, format!("n={n} family={f} eps={:e}", o.6));
    let (one, zero, m1, fin) = (cast(1.0), cast(0.0), cast(-1.0), |v: &[T]| v.iter().all(|&x| x.into().is_finite()));
    let a: Vec<T> = (0..n * n).map(|k| { let v = unit(s); cast(match f { 1 if k % n == k / n => v + n as f64 + 1.0,
        2 if k / n == n / 2 => v * small, _ => v }) }).collect();
    let b: Vec<T> = (0..n * NRHS).map(|_| cast(unit(s))).collect();
    let (mut lu, mut ipiv, bound) = (a.clone(), vec![usize::MAX; n], tol * (n as f64).sqrt());
    assert_eq!(getrf(n, n, &mut lu, n, &mut ipiv), Ok(()), "{ctx}");
    assert!(fin(&lu) && (0..n).all(|i| (i..n).contains(&ipiv[i])), "{ctx}: non-finite LU or bad pivots {ipiv:?}");
    let (mut l, mut u, mut pa) = (vec![zero; n * n], vec![zero; n * n], a.clone());
    for k in 0..n * n { if k % n > k / n { l[k] = lu[k] } else { u[k] = lu[k] } }
    for i in 0..n { l[i + i * n] = one; for j in 0..n { pa.swap(i + j * n, ipiv[i] + j * n) } }
    assert!(l.iter().all(|&x| x.into().abs() <= 1.0), "{ctx}: |L| > 1, pivoting is not partial");
    gemm(ColMajor, NoTrans, NoTrans, n, n, n, m1, &l, n, &u, n, one, &mut pa, n);
    let r = norm(&pa, n, n, false) / (norm(&a, n, n, false) * n as f64 * eps);
    assert!(r < 50.0, "{ctx}: ||PA - LU|| / (||A|| n eps) = {r}");
    for (k, t) in [NoTrans, Trans, NoTrans].into_iter().enumerate() { // getrs, getrs, gesv
        let (mut x, mut res) = (b.clone(), b.clone());
        if k < 2 { getrs(t, n, NRHS, &lu, n, &ipiv, &mut x, n) } else {
            assert_eq!(gesv(n, NRHS, &mut a.clone(), n, &mut vec![usize::MAX; n], &mut x, n), Ok(()));
        }
        gemm(ColMajor, t, NoTrans, n, NRHS, n, m1, &a, n, &x, n, one, &mut res, n);
        let r = norm(&res, n, NRHS, false) / (norm(&a, n, n, t == Trans) * norm(&x, n, NRHS, false) + norm(&b, n, NRHS, false));
        assert!(fin(&x) && r < bound, "{ctx}: solve {k} ({t:?}) residual ratio {r} >= {bound} or non-finite");
    }
    let (mut inv, mut e) = (lu.clone(), (0..n * n).map(|k| if k % n == k / n { one } else { zero }).collect::<Vec<T>>());
    assert_eq!(getri(n, &mut inv, n, &ipiv), Ok(()), "{ctx}: getri");
    gemm(ColMajor, NoTrans, NoTrans, n, n, n, m1, &a, n, &inv, n, one, &mut e, n);
    let r = norm(&e, n, n, false) / (norm(&a, n, n, false) * norm(&inv, n, n, false));
    assert!(fin(&inv) && r < bound, "{ctx}: ||A A^-1 - I|| ratio {r} >= {bound} or non-finite");
}
/// Exactly zero column 3 of a 7 x 7: getrf, gesv and getri give Err(3); gesv leaves B and getri A unchanged. Empty calls.
fn edges<T: Copy + Into<f64> + PartialEq + std::fmt::Debug>(o: Ops<T>, s: &mut u64) {
    let (getrf, getrs, gesv, getri, _, cast, ..) = o; let a: Vec<T> = (0..49).map(|k| cast(if k / 7 == 3 { 0.0 } else { unit(s) })).collect();
    let (mut lu, mut a2, mut p, mut p2, b) = (a.clone(), a.clone(), vec![0; 7], vec![0; 7], vec![cast(1.0); 7]);
    let (mut x, mut e, mut z) = (b.clone(), Vec::<T>::new(), Vec::<usize>::new());
    assert_eq!((getrf(7, 7, &mut lu, 7, &mut p), gesv(7, 1, &mut a2, 7, &mut p2, &mut x, 7), &x), (Err(3), Err(3), &b));
    let mut inv = lu.clone(); assert_eq!((getri(7, &mut inv, 7, &p), &inv), (Err(3), &lu), "getri on a singular factor");
    getrs(NoTrans, 0, 3, &[], 1, &[], &mut e, 1); getrs(Trans, 7, 0, &lu, 7, &p, &mut e, 7);
    assert_eq!((getrf(0, 0, &mut e, 1, &mut z), gesv(0, 2, &mut [], 1, &mut z, &mut e, 1), getri(0, &mut e, 1, &z)), (Ok(()), Ok(()), Ok(())));
}
#[cfg(feature = "bench")]
fn smoke(s: &mut u64) {
    use core::ffi::{c_char, c_int};
    type I = *const c_int;
    let (lib, n, ni, r, lw) = (bismuth::dl::Lib::lapack(), 9usize, 9 as c_int, NRHS as c_int, 9 * 64 as c_int);
    // SAFETY: exclusive under OPENBLAS; types follow this OpenBLAS 0.3.34 C_LAPACK build (getrf/getrs/gesv return int,
    // getrs has 9 parameters and no hidden length; dgetri returns void).
    let (rf, rs, sv, ri) = unsafe { lib.set_threads(1); (
        lib.sym::<unsafe extern "C" fn(I, I, *mut f64, I, *mut c_int, *mut c_int) -> c_int>("dgetrf_"),
        lib.sym::<unsafe extern "C" fn(*const c_char, I, I, *const f64, I, *const c_int, *mut f64, I, *mut c_int) -> c_int>("dgetrs_"),
        lib.sym::<unsafe extern "C" fn(I, I, *mut f64, I, *mut c_int, *mut f64, I, *mut c_int) -> c_int>("dgesv_"),
        lib.sym::<unsafe extern "C" fn(I, *mut f64, I, *const c_int, *mut f64, I, *mut c_int)>("dgetri_")) };
    let (a, b): (Vec<f64>, Vec<f64>) = ((0..n * n).map(|_| unit(s)).collect(), (0..n * NRHS).map(|_| unit(s)).collect());
    let (mut lu, mut p, mut x, mut y, mut rlu, mut rp, mut rx, mut ra, mut rq, mut ry, mut w, mut info) = (a.clone(), vec![0; n], b.clone(), b.clone(),
        a.clone(), vec![0; n], b.clone(), a.clone(), vec![0; n], b.clone(), vec![0.0; 9 * 64], [0; 4]);
    assert_eq!((bismuth::getrf_f64(n, n, &mut lu, n, &mut p), bismuth::gesv_f64(n, NRHS, &mut a.clone(), n, &mut vec![0; n], &mut x, n)), (Ok(()), Ok(())));
    let mut inv = lu.clone(); bismuth::getrs_f64(Trans, n, NRHS, &lu, n, &p, &mut y, n);
    assert_eq!(bismuth::getri_f64(n, &mut inv, n, &p), Ok(()));
    // SAFETY: every buffer has the n x n / n x NRHS / n / lwork elements the call reads or writes; all pointers outlive it.
    unsafe { rf(&ni, &ni, rlu.as_mut_ptr(), &ni, rp.as_mut_ptr(), &mut info[0]); sv(&ni, &r, ra.as_mut_ptr(), &ni, rq.as_mut_ptr(), rx.as_mut_ptr(), &ni, &mut info[1]);
        assert_eq!(info[0],0);
        assert!(rp.iter().enumerate().all(|(i,&p)| (i as c_int + 1..=ni).contains(&p)));
        rs(&(b'T' as c_char), &ni, &r, rlu.as_ptr(), &ni, rp.as_ptr(), ry.as_mut_ptr(), &ni, &mut info[2]);
        ra.copy_from_slice(&rlu); ri(&ni, ra.as_mut_ptr(), &ni, rp.as_ptr(), w.as_mut_ptr(), &lw, &mut info[3]) };
    assert_eq!((info, p.iter().map(|&i| i as c_int + 1).collect::<Vec<_>>()), ([0; 4], rp), "LAPACK info or pivots differ");
    let diff = |u: &[f64], v: &[f64], c| {
        assert!(u.iter().chain(v).all(|x| x.is_finite()));
        norm(&u.iter().zip(v).map(|(p, q)| p - q).collect::<Vec<_>>(), n, c, false) / norm(v, n, c, false) };
    let d = [("getrf", diff(&lu, &rlu, n)), ("gesv", diff(&x, &rx, NRHS)), ("getrs T", diff(&y, &ry, NRHS)), ("getri", diff(&inv, &ra, n))];
    assert!(d.iter().all(|&(_, d)| d < 1e-10), "relative differences to LAPACK {d:?}");
    // potrs: A = L L^T = U^T U = [4 2 -2; 2 10 5; -2 5 21] from L = [2 0 0; 1 3 0; -1 2 4]; B = A X for a known X.
    // SAFETY: exclusive under OPENBLAS; this C_LAPACK build's dpotrs_ is void(char*, int*, int*, double*, int*, double*, int*, int*).
    let pr = unsafe { lib.sym::<unsafe extern "C" fn(*const c_char, I, I, *const f64, I, *mut f64, I, *mut c_int)>("dpotrs_") };
    let nan = f64::NAN; // the unread triangle: any read of it would surface as a non-finite solution
    let (lo, up) = ([2.0, 1.0, -1.0, nan, 3.0, 2.0, nan, nan, 4.0], [2.0, nan, nan, 1.0, 3.0, nan, -1.0, 2.0, 4.0]);
    let (xk, b3, k, r2) = ([1.0, -2.0, 3.0, 0.5, 1.0, -1.0], [-6.0, -3.0, 51.0, 6.0, 6.0, -17.0], 3 as c_int, 2 as c_int);
    let e = |u: &[f64; 6], v: &[f64; 6]| u.iter().zip(v).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    for (u, c, f) in [(bismuth::Uplo::Lower, b'L', &lo), (bismuth::Uplo::Upper, b'U', &up)] {
        let (mut x, mut rx, mut inf) = (b3, b3, -1 as c_int);
        bismuth::potrs_f64(u, 3, 2, f, 3, &mut x, 3);
        // SAFETY: f is 3 x 3 and rx 3 x 2, both with leading dimension 3 = n, nrhs = 2; all pointers outlive the call.
        unsafe { pr(&(c as c_char), &k, &r2, f.as_ptr(), &k, rx.as_mut_ptr(), &k, &mut inf) };
        assert!(x.iter().chain(&rx).all(|v| v.is_finite()), "potrs {}: non-finite {x:?} {rx:?}", c as char);
        let d = (inf, e(&x, &xk), e(&rx, &xk), e(&x, &rx));
        assert!(d.0 == 0 && d.1 < 1e-13 && d.2 < 1e-13 && d.3 < 1e-13, "potrs {}: (info, |X-Xk|, |Xref-Xk|, |X-Xref|) {d:?}", c as char);
    }
}
#[test] fn lu_reconstruction_solve_and_inverse() {
    let (_g, mut s) = (OPENBLAS.lock().unwrap_or_else(|e| e.into_inner()), 0x1A9A_C0DEu64);
    #[cfg(feature = "bench")] smoke(&mut s);
    for n in [1, 3, 7, 9, 17, 33, 65, 127, 255, 513, 2048] { for f in 0..3 { check(O64, n, f, &mut s); check(O32, n, f, &mut s) } }
    edges(O64, &mut s); edges(O32, &mut s);
}
