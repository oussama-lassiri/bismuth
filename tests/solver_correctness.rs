//! Cholesky potrf/potrs/potri (f64 and f32, both triangles, odd n up to 129 and 257) and the verified mixed-precision
//! refinement, checked by true infinity-norm residuals whose sums use error-free transforms (Dot2: two-sum, FMA).
use bismuth::Uplo::{self, Lower, Upper};
type Fact<T> = fn(Uplo, usize, &mut [T], usize) -> Result<(), usize>;
/// (potrf, potrs, potri, cast, eps, bound on residual / ((n + 1) eps), the classical Cholesky constant)
type Ops<T> = (Fact<T>, fn(Uplo, usize, usize, &[T], usize, &mut [T], usize), Fact<T>, fn(f64) -> T, f64, f64);
const O64: Ops<f64> = (bismuth::potrf_f64, bismuth::potrs_f64, bismuth::potri_f64, |x| x, f64::EPSILON, 1.0);
const O32: Ops<f32> = (bismuth::potrf_f32, bismuth::potrs_f32, bismuth::potri_f32, |x| x as f32, f32::EPSILON as f64, 1.0);
fn unit(s: &mut u64) -> f64 { // splitmix64 mapped to [-1, 1)
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15); let z = (*s ^ (*s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}
fn dot2(p: impl Iterator<Item = (f64, f64)>) -> f64 { // sum of x * y as if in twice the working precision
    let (mut s, mut c) = (0.0, 0.0);
    for (x, y) in p { let (q, t) = (x * y, s + x * y); let z = t - s; c += (s - (t - z)) + (q - z) + x.mul_add(y, -q); s = t }
    s + c
}
fn ninf(m: &[f64], r: usize, c: usize) -> f64 { // dense column-major r x c, ld r; non-finite entries fail
    assert!(m.iter().all(|v| v.is_finite()), "non-finite operand or result");
    (0..r).map(|i| (0..c).map(|j| m[i + j * r].abs()).sum::<f64>()).fold(0.0, f64::max)
}
fn resid(a: &[f64], b: &[f64], c: &[f64], r: usize, k: usize) -> f64 { // ||C - A B||_inf, all dense, ld = rows
    let d: Vec<f64> = (0..c.len()).map(|q| { let (i, j) = (q % r, q / r);
        dot2(std::iter::once((c[q], 1.0)).chain((0..k).map(|l| (a[i + l * r], -b[l + j * k])))) }).collect();
    ninf(&d, r, c.len() / r)
}
fn chol<T: Copy + Into<f64>>((potrf, potrs, potri, cast, eps, tol): Ops<T>, n: usize, uplo: Uplo, s: &mut u64) {
    let (up, lda, ldb, nrhs, ctx) = (uplo == Upper, n + 3, n + 2, 3, format!("n={n} {uplo:?} eps={eps:e}"));
    let mut a = vec![0.0; n * n]; // symmetric, diagonal above n: SPD, already rounded to T
    for j in 0..n { for i in 0..=j { let v = cast(unit(s) + if i == j { n as f64 + 1.0 } else { 0.0 }).into(); a[i + j * n] = v; a[j + i * n] = v } }
    let (len, ins) = (lda * (n - 1) + n, |q: usize| q % lda < n && if up { q % lda <= q / lda } else { q % lda >= q / lda });
    let load = |a: &[f64]| -> Vec<T> { (0..len).map(|q| cast(if ins(q) { a[q % lda + q / lda * n] } else { f64::NAN })).collect() };
    let kept = |f: &[T], w: &str| (0..len).filter(|&q| !ins(q)).for_each(|q| assert!(f[q].into().is_nan(), "{ctx}: {w} wrote {q}"));
    let (mut f, na, ne) = (load(&a), ninf(&a, n, n), (n + 1) as f64 * eps);
    assert_eq!(potrf(uplo, n, &mut f, lda), Ok(()), "{ctx}"); kept(&f, "potrf");
    let l: Vec<f64> = (0..n * n).map(|q| { let (i, j) = (q % n, q / n); if i < j { 0.0 } else { f[if up { j + i * lda } else { i + j * lda }].into() } }).collect();
    let lt: Vec<f64> = (0..n * n).map(|q| l[q / n + q % n * n]).collect();
    let e = resid(&l, &lt, &a, n, n) / (na * ne); assert!(e < tol, "{ctx}: ||A - LL^T|| / (||A|| (n + 1) eps) = {e:e}");
    let b: Vec<T> = (0..ldb * (nrhs - 1) + n).map(|q| cast(if q % ldb < n { unit(s) } else { f64::NAN })).collect();
    let mut x = b.clone(); potrs(uplo, n, nrhs, &f, lda, &mut x, ldb);
    assert!((0..x.len()).all(|q| q % ldb < n || x[q].into().is_nan()), "{ctx}: potrs wrote B padding");
    let dense = |m: &[T]| -> Vec<f64> { (0..n * nrhs).map(|q| m[q % n + q / n * ldb].into()).collect() };
    let (bd, xd) = (dense(&b), dense(&x));
    let e = resid(&a, &xd, &bd, n, n) / ((na * ninf(&xd, n, nrhs) + ninf(&bd, n, nrhs)) * ne);
    assert!(e < tol, "{ctx}: ||B - AX|| / ((||A|| ||X|| + ||B||) (n + 1) eps) = {e:e}");
    assert_eq!(potri(uplo, n, &mut f, lda), Ok(()), "{ctx}"); kept(&f, "potri");
    let inv: Vec<f64> = (0..n * n).map(|q| { let (i, j) = (q % n, q / n); let (i, j) = if (i <= j) == up { (i, j) } else { (j, i) }; f[i + j * lda].into() }).collect();
    let eye: Vec<f64> = (0..n * n).map(|q| (q % n == q / n) as u8 as f64).collect();
    let e = resid(&a, &inv, &eye, n, n) / (na * ninf(&inv, n, n) * ne); assert!(e < tol, "{ctx}: ||A A^-1 - I|| / (||A|| ||A^-1|| (n + 1) eps) = {e:e}");
    for (k, v) in [(n / 2, 0.0), (n - 1, f64::NAN), (0, -1.0)] { // non-SPD at a known diagonal: earlier pivots are untouched
        let mut bad = a.clone(); bad[k + k * n] = v;
        assert_eq!(potrf(uplo, n, &mut load(&bad), lda), Err(k), "{ctx}: A[{k}][{k}] = {v}");
    }
}
#[test]
fn cholesky() {
    let mut s = 0x5EED;
    for n in (1..=129).step_by(2).chain([257]) { for uplo in [Lower, Upper] { chol(O64, n, uplo, &mut s); chol(O32, n, uplo, &mut s) } }
}
/// `H1 diag(sigma) H2` with Householder reflectors and sigma geometric from 1 down to 1 / kappa.
fn conditioned(n: usize, kappa: f64, s: &mut u64) -> Vec<f64> {
    let v: Vec<Vec<f64>> = (0..2).map(|_| (0..n).map(|_| unit(s)).collect()).collect();
    let vv: Vec<_> = v.iter().map(|u| u.iter().map(|x| x*x).sum::<f64>()).collect();
    let sigma: Vec<_> = (0..n).map(|k| kappa.powf(-(k as f64) / (n - 1) as f64)).collect();
    let h = |a: usize, i: usize, j: usize| (i == j) as u8 as f64 - 2.0 * v[a][i] * v[a][j] / vv[a];
    (0..n * n).map(|q| dot2((0..n).map(|k| (h(0, q % n, k) * sigma[k], h(1, k, q / n))))).collect()
}
/// Runs the solve (or, with `b = I`, the inverse) and verifies its claimed and the independently computed residual.
fn ir(n: usize, a: &[f64], b: &[f64], inverse: bool, fallback: bool, ctx: &str) {
    let nrhs = b.len() / n;
    let (x, res, fb) = if inverse { bismuth::invert_f64_ir(n, a) } else { bismuth::solve_f64_ir(n, nrhs, a, b) }.expect(ctx);
    assert_eq!(x.len(), n * nrhs);
    let truth = resid(a, &x, b, n, n) / (ninf(a, n, n) * ninf(&x, n, nrhs) + ninf(b, n, nrhs));
    assert!((0.0..=1e-14).contains(&res) && truth <= 1e-14 && fb == fallback, "{ctx} inverse={inverse}: res {res:e} true {truth:e} fallback {fb}");
}
fn eye(n: usize) -> Vec<f64> { (0..n * n).map(|q| (q % n == q / n) as u8 as f64).collect() }
#[test]
fn verified_refinement() {
    let (mut s, n) = (0xC0DE, 64);
    for (kappa, fallback) in [(1e2, false), (1e10, true)] {
        let (a, b) = (conditioned(n, kappa, &mut s), (0..n * 3).map(|_| unit(&mut s)).collect::<Vec<_>>());
        ir(n, &a, &b, false, fallback, &format!("kappa={kappa:e}")); ir(n, &a, &eye(n), true, fallback, &format!("kappa={kappa:e}"));
    }
    let a = [1.0, 1.0, 1.0, 1.0 + 2f64.powi(-30)]; // A[1][1] rounds to 1 in f32: getrf_f32 fails, the f64 LU does not
    ir(2, &a, &[1.0, 2.0], false, true, "f32-singular"); ir(2, &a, &eye(2), true, true, "f32-singular");
    let mut z: Vec<f64> = (0..9).map(|_| unit(&mut s)).collect(); z[3..6].fill(0.0); // zero column 1
    for (n, a) in [(2, &[1.0, 2.0, 2.0, 4.0][..]), (3, &z[..])] { // exactly singular in f64: U[1][1] == 0
        assert_eq!(bismuth::solve_f64_ir(n, 1, a, &vec![1.0; n]).map(|_| ()), Err(1), "singular n={n}");
        assert_eq!(bismuth::invert_f64_ir(n, a).map(|_| ()), Err(1), "singular inverse n={n}");
    }
    let (mut an, mut bi) = (eye(3), vec![1.0; 3]); an[4] = f64::NAN; bi[2] = f64::INFINITY;
    assert_eq!(bismuth::solve_f64_ir(3, 1, &an, &[1.0; 3]).map(|_| ()), Err(3), "NaN in A");
    assert_eq!(bismuth::solve_f64_ir(3, 1, &eye(3), &bi).map(|_| ()), Err(3), "inf in B");
    an[4] = f64::NEG_INFINITY; assert_eq!(bismuth::invert_f64_ir(3, &an).map(|_| ()), Err(3), "-inf in A, inverse");
}

#[test]
fn pivoted_inverse_refinement() {
    // Above the explicit f32 inverse threshold, permute dominant rows in long
    // cycles so a diagonal-only correction cannot assume trivial pivots.
    let mut seed = 41;
    for n in [129, 257] {
        let mut a: Vec<_> = (0..n*n).map(|_| unit(&mut seed) / n as f64).collect();
        for j in 0..n { a[(2*j + 11) % n + j*n] += 2.; }
        ir(n, &a, &eye(n), true, false, "permuted rows");
    }
    let n = 129;
    for (kappa, fb) in [(1e2, false), (1e10, true)] {
        ir(n, &conditioned(n, kappa, &mut seed), &eye(n), true, fb, "explicit inverse");
    }
    // The final three rows are exactly dependent only in f64. The f32
    // candidate can meet the scaled bound alone, but is not an inverse.
    let mut a = eye(n);
    a[n-1 + (n-3)*n] = 1.;
    a[n-1 + (n-2)*n] = 1.;
    a[n-3 + (n-1)*n] = 16777216.;
    a[n-2 + (n-1)*n] = 1.;
    a[n*n-1] = 16777217.;
    assert_eq!(bismuth::invert_f64_ir(n, &a).unwrap_err(), n-1);
}
