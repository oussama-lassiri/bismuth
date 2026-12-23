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
/// `L S` with a diagonal `S` of signs factors the same matrix as `L`, like the `R` of a QR factorization.
fn signed_factor<T: Copy + Into<f64>>((.., potri, cast, _, _): Ops<T>, n: usize, uplo: Uplo, scale: f64, s: &mut u64) {
    let mut f: Vec<T> = (0..n * n).map(|q| { let (i, j) = (q % n, q / n);
        cast(if i == j { scale * (2.0 + unit(s)) } else if (i < j) == (uplo == Upper) { scale * unit(s) / n as f64 } else { f64::NAN }) }).collect();
    let mut g = f.clone();
    for k in (0..n).filter(|k| k % 3 != 1) { for i in 0..n {
        let q = if uplo == Upper { k + i * n } else { i + k * n }; g[q] = cast(-g[q].into());
    } }
    for m in [&mut f, &mut g] { assert_eq!(potri(uplo, n, m, n), Ok(()), "n={n} {uplo:?} {scale:e}"); }
    for (q, (x, y)) in f.iter().zip(&g).enumerate() {
        let (x, y): (f64, f64) = ((*x).into(), (*y).into());
        assert!(x == y && x.is_finite() || x.is_nan() && y.is_nan(), "n={n} {uplo:?} {scale:e} [{q}]: {x:e} {y:e}");
    }
    g[n * n - 1] = cast(0.0); assert_eq!(potri(uplo, n, &mut g, n), Err(n - 1));
}
#[test]
fn inverse_from_signed_factors() {
    let mut s = 0x51E5;
    for uplo in [Lower, Upper] {
        for n in [1, 2, 7, 33, 65, 130, 257, 600] { signed_factor(O64, n, uplo, 1.0, &mut s); signed_factor(O32, n, uplo, 1.0, &mut s) }
        for n in [2, 7, 40, 70] { for e in [-150.0, 150.0] { signed_factor(O64, n, uplo, 10f64.powf(e), &mut s); signed_factor(O32, n, uplo, 10f64.powf(e / 8.0), &mut s) } }
    }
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

#[test]
fn adaptive_solves() {
    use bismuth::{solve_f64_auto as solve, SolvePath::*};
    for n in [1, 13, 63, 222, 1024, 1025] {
        let mut a = vec![0.;n*n];
        let x: Vec<_> = (0..n).map(|i| ((i*271)%383) as f64/383. - 0.5).collect();
        let mut b = vec![0.;n];
        for i in 0..n {
            let pivot = (17*i+11)%n;
            let scale = 2f64.powi((i%11) as i32-5);
            for j in 0..n {
                let v = scale * if j == pivot { if i%2 == 0 { 1. } else { -1. } }
                    else { (((i+3)*(j+91))%251) as f64/(251.*n as f64*64.) };
                a[i+j*n] = v;
                b[i] += v*x[j];
            }
        }
        let (y, r, path) = solve(n,1,&a,&b).unwrap();
        assert!(matches!(path, Jacobi{steps:1..=12}) && (0.0..=2e-15).contains(&r), "{n}: {path:?} {r}");
        assert_eq!(y.len(),n);
        for i in 0..n {
            let delta = (0..n).fold(b[i],|s,j| (-a[i+j*n]).mul_add(y[j],s));
            assert!(delta.abs() <= 2e-14 * 2f64.powi((i%11) as i32-5));
            assert!((x[i]-y[i]).abs() < 3e-14);
        }
    }
    let (d, t) = (f64::MIN_POSITIVE, f64::from_bits(1));
    let (x,_,_) = solve(2,1,&[d,d/8.,d/8.,d],&[t,t]).unwrap();
    for v in x { assert!((v / f64::EPSILON - 8./9.).abs() < 1e-14); }
    let (x,_,path) = solve(2,1,&[1.,1.,1.,-1.],&[5.,-1.]).unwrap();
    assert_eq!((x,path),(vec![2.,3.],F32Lu));
    let b = [1.,1.];
    for a in [[1.,1.,0.25,-0.25], [1.,0.5,0.5,1.]] { // pivot collision, slow convergence
        let (x,r,path) = solve(2,1,&a,&b).unwrap();
        assert_eq!(path,F32Lu);
        for i in 0..2 { assert!((a[i]*x[0]+a[i+2]*x[1]-1.).abs() < 1e-14); }
        assert!((0.0..=1e-14).contains(&r));
    }
    let a = [1.,1.,1.,1. + 2f64.powi(-30)];
    assert_eq!(solve(2,1,&a,&b).unwrap().2,F64Lu);
    assert_eq!(solve(2,1,&[1.;4],&b), Err(1));
    assert_eq!(solve(1,1,&[f64::NAN],&[0.]), Err(1));
    assert_eq!(solve(1,1,&[1.],&[f64::INFINITY]), Err(1));
    assert_eq!(solve(1,2,&[2.],&[1.,2.]).unwrap().0, [0.5,1.]);
    assert!(solve(0,1,&[],&[]).unwrap().0.is_empty());
}

#[test]
fn rank_and_empty_rhs() {
    // The true columns are dependent. Two independently rounded lower
    // entries leave a false second pivot despite an exact zero residual.
    use bismuth::{solve_f64_auto, solve_f64_ir};
    let q = 1. + 2f64.powi(-24);
    for n in [2, 64, 129, 513] {
        let mut a = eye(n);
        let k = n-2;
        a[k*n+k+1] = 0.75;
        a[k*n+k+n] = q;
        a[k*n+k+n+1] = 0.75*q;
        let mut f: Vec<_> = a.iter().map(|&x| x as f32).collect();
        bismuth::getrf_f32(n,n,&mut f,n,&mut vec![0;n]).unwrap();
        for scale in [0.,1.] {
            let mut b = vec![0.;n];
            b[k..].copy_from_slice(&[scale,0.75*scale]);
            assert_eq!(solve_f64_ir(n,1,&a,&b), Err(k+1));
            assert_eq!(solve_f64_auto(n,1,&a,&b), Err(k+1));
        }
    }
    // A small but genuine pivot. The conservative comparison solve
    // fails here, but a checked right inverse permits f32 refinement.
    let t = 2f64.powi(-20);
    let (x,res,high) = solve_f64_ir(2,1,&[1.,1.,1.,1.+t],&[1.,1.]).unwrap();
    assert_eq!(x,[1.,0.]);
    assert!(!high && res == 0.);
    for z in [f64::NAN,f64::INFINITY,f64::NEG_INFINITY] {
        assert_eq!(solve_f64_ir(1,0,&[z],&[]), Err(1));
        assert_eq!(solve_f64_auto(1,0,&[z],&[]), Err(1));
    }
    assert!(solve_f64_ir(1,0,&[1.],&[]).unwrap().0.is_empty());
}

#[test]
fn checked_f64_inverse() {
    use bismuth::{invert_f64_checked as inverse, Layout::ColMajor, Transpose::NoTrans};
    assert_eq!(inverse(0,&[]), Ok((vec![],0.)));
    let unchecked = |n, a: &[f64]| {
        let (mut x, mut piv, mut r) = (a.to_vec(), vec![0;n], eye(n));
        bismuth::getrf_f64(n,n,&mut x,n,&mut piv).unwrap();
        bismuth::getri_f64(n,&mut x,n,&piv).unwrap();
        bismuth::gemm_f64(ColMajor,NoTrans,NoTrans,n,n,n,-1.,a,n,&x,n,1.,&mut r,n);
        let raw = ninf(&r,n,n);
        (raw/(1.+ninf(a,n,n)*ninf(&x,n,n)),raw)
    };
    let a = [5.,1.,1.,0.19999999999999998];
    let (rel,raw) = unchecked(2,&a);
    assert!(rel < 1e-14 && raw >= 1.);
    assert_eq!(inverse(2,&a),Err(2));
    // Exactly singular, but LU meets no zero pivot and the rounded residual is below one.
    let a = [5.,2.,4.,0.,6.,-18.,-8.,2.,-22.];
    assert!(unchecked(3,&a).1 < 1.);
    assert_eq!(inverse(3,&a),Err(3));
    assert_eq!(bismuth::invert_f64_ir(3,&a).map(|_| ()),Err(3));
    // Far apart scales alone do not make a matrix singular.
    let (x,_) = inverse(3,&[1e200,0.,0.,3e-100,1e-100,0.,0.,7e-250,1e-250]).unwrap();
    assert!([(x[0],1e-200),(x[4],1e100),(x[6],21e-200),(x[8],1e250)].iter().all(|(x,y)| (x/y-1.).abs() < 1e-15));
    let h = 2f64.powi(1023);
    assert_eq!(inverse(2,&[1.,1.,h,-h]), Err(2)); // finite input, LU pivot overflows
    assert_eq!(inverse(2,&[1.,2.,2.,4.]), Err(1));
    for v in [f64::NAN,f64::INFINITY,f64::NEG_INFINITY,f64::from_bits(1)] {
        assert_eq!(inverse(1,&[v]), Err(1));
    }
    // Wilkinson growth takes GETRI over tolerance and forces an f64 correction.
    let n = 12;
    let a: Vec<_> = (0..n*n).map(|p| {
        let (i,j) = (p%n,p/n);
        if i == j || j == n-1 { 1. } else if i > j { -0.99 } else { 0. }
    }).collect();
    assert!(unchecked(n,&a).0 > 1e-14);
    let (x,err) = inverse(n,&a).unwrap();
    let raw = resid(&a,&x,&eye(n),n,n);
    assert!((0.0..1e-15).contains(&err) && raw < 1e-14);
    let mut seed = 8159;
    for (n, kappa, scale) in [(7,1.,-800),(65,1e10,0),(129,1e3,800),(257,1e2,0)] {
        let mut a = conditioned(n,kappa,&mut seed);
        for col in a.chunks_exact_mut(n) { col.rotate_left(1); }
        for v in &mut a { *v *= 2f64.powi(scale); }
        a.push(f64::NAN);
        let (x,err) = inverse(n,&a).unwrap();
        assert_eq!(x.len(),n*n);
        let a = &a[..n*n];
        let raw = resid(a,&x,&eye(n),n,n);
        let rel = raw/(ninf(a,n,n)*ninf(&x,n,n)+1.);
        assert!((0.0..=1e-14).contains(&err) && raw < 1. && rel <= 1e-14,
            "n={n} relative={rel:e} internal={err:e} raw={raw:e}");
    }
}
