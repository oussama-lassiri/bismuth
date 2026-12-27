//! Mixed-precision iterative refinement with a verified residual: LU in f32, residuals `B - A X` in f64 with
//! [`crate::gemm_f64`] on the original `A` and `B`, and an f64 LU fallback whenever the f32 route cannot verify.
use crate::{gemm_f64, getrf_f32, getrf_f64, getrs_f32, getrs_f64, Layout::ColMajor, Transpose::NoTrans};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;
const TARGET: f64 = 1e-14; // refinement stops here; a residual up to 1e-13 sqrt(n) is still accepted as verified
const CORRECTIONS: usize = 5; // after the initial solve

/// Method that produced a verified solution in [`solve_f64_auto`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SolvePath {
    /// Jacobi iteration with distinct pivots and a verified residual.
    Jacobi { steps: usize },
    /// Single-precision LU with double-precision residuals and corrections.
    F32Lu,
    /// Double-precision LU and residuals.
    F64Lu,
}

/// Solve a packed column-major system with the same checks, residual and errors as
/// [`solve_f64_ir`]. For one RHS, allow 12 Jacobi steps if each pivot exceeds
/// the sum of the other entries in its row by a factor of at least 4/3.
/// Above 128 rows, also try up to 32 steps when the positive diagonal entries
/// are the largest magnitudes selected in their respective rows.
/// This second path checks the symmetric part for positive definiteness
/// before accepting. A fresh double-precision residual must always pass
/// the backward-error bound. This does not bound forward error.
/// Unqualified or slow systems and multiple RHS use the usual verified LU path.
pub fn solve_f64_auto(n: usize, nrhs: usize, a: &[f64], b: &[f64]) -> Result<(Vec<f64>, f64, SolvePath), usize> {
    let _timer = crate::monitor::enter("solve_f64_auto");
    if n > 0 && nrhs == 1 {
        let nn = n.checked_mul(n).expect("bismuth::solve_f64_auto: n * n overflows usize");
        if let Some(out) = jacobi(n, &a[..nn], &b[..n]) { return Ok(out) }
    }
    solve_f64_ir(n, nrhs, a, b).map(|(x, r, high)| (x, r, if high { SolvePath::F64Lu } else { SolvePath::F32Lu }))
}

fn jacobi(n: usize, a: &[f64], b: &[f64]) -> Option<(Vec<f64>, f64, SolvePath)> {
    let (mut sums, mut max, mut piv) = (vec![0.;n], vec![0.;n], vec![0;n]);
    let t = if a.len() >= 1 << 20 { crate::pool::threads() } else { 1 };
    let w = n.div_ceil(t).next_multiple_of(32);
    let work = Mutex::new(sums.chunks_mut(w).zip(max.chunks_mut(w)).zip(piv.chunks_mut(w)).enumerate());
    crate::pool::run(t, &|| loop {
        let Some((i, ((sum, mx), p))) = work.lock().unwrap().next() else { break };
        for (j, col) in a.chunks_exact(n).enumerate() {
            let values = &col[i*w..][..sum.len()];
            for k in 0..sum.len() {
                let v = values[k].abs();
                sum[k] += v;
                if v > mx[k] { mx[k] = v; p[k] = j; }
            }
        }
    });
    // With distinct dominant pivots the permuted iteration contracts in infinity norm.
    let mut dominant = true;
    let mut seen = vec![false;n];
    for i in 0..n {
        if !sums[i].is_finite() || !max[i].is_normal() || seen[piv[i]] { return None }
        dominant &= sums[i]/max[i] <= 1.75;
        seen[piv[i]] = true;
    }
    // A positive definite symmetric part guarantees a unique solution.
    // It does not imply convergence. Try cheap steps first and only pay
    // for the certificate after the residual has converged.
    if !dominant && (n <= 128 || (0..n).any(|i| piv[i] != i || a[i*(n+1)] <= 0.)) { return None }
    let (na, nb) = (sums.into_iter().fold(0., f64::max), ninf(b,n,1));
    if !nb.is_finite() || (nb > 0. && nb < n as f64 * f64::MIN_POSITIVE) { return None }
    let (mut x, mut r, mut prev) = (vec![0.;n], b.to_vec(), f64::INFINITY);
    for steps in 1..=if dominant { 12 } else { 32 } {
        for (i,&j) in piv.iter().enumerate() { x[j] += r[i]/a[i+j*n]; }
        r.copy_from_slice(b);
        gemm_f64(ColMajor, NoTrans, NoTrans, n, 1, n, -1., a, n, &x, n, 1., &mut r, n);
        let (num, nx) = (ninf(&r,n,1), ninf(&x,n,1));
        let den = na * nx + nb;
        if !num.is_finite() || !den.is_finite() { return None }
        let rel = if num == 0. { 0. } else { num / den };
        if rel <= 2e-15 && (0..n).all(|i| r[i].abs() <= TARGET * (max[i]*nx + b[i].abs())) {
            if !dominant && !positive_part(n,a) { return None }
            return Some((x, rel, SolvePath::Jacobi { steps }))
        }
        if num >= prev { break }
        prev = num;
    }
    None
}

/// Solves `A X = B` (`A` column-major `n x n`, `B` column-major `n x nrhs`, both packed). Returns `X`, the achieved
/// relative residual `max_j ||b_j - A x_j||_inf / (||A||_inf ||x_j||_inf + ||b_j||_inf)` and whether the f64 fallback
/// was used. Every column must verify on its own, so a large right-hand side cannot hide an error in a small one.
/// `Err(j)`: `A` is singular in f64 (`U[j][j]` exactly zero, 0-based). `Err(n)`: non-finite input, or no answer
/// whose residual verifies. Panics when `a` or `b` is shorter than packed, or the sizes overflow `usize`.
/// A zero-column solve checks finite inputs but performs no factorization.
/// For a nonempty RHS, an inconclusive f32 rank check triggers f64 LU.
pub fn solve_f64_ir(n: usize, nrhs: usize, a: &[f64], b: &[f64]) -> Result<(Vec<f64>, f64, bool), usize> {
    let _timer = crate::monitor::enter("solve_f64_ir");
    solve(n,nrhs,a,b,false)
}

/// A positive definite symmetric part rules out a null vector even for
/// nonsymmetric A. Factor H = (A+Aᵀ)/2 − shift I in f32. Require the shift
/// to cover the estimated rounding error in both formation and Cholesky.
fn shifted_rank(n: usize, a: &[f64], shift: f64) -> bool {
    let ld = n.next_multiple_of(16) + 16;
    let mut l = vec![0f32; ld*n];
    let jobs = Mutex::new(l.chunks_mut(8*ld).enumerate());
    let t = if n >= 512 { crate::pool::threads() } else { 1 };
    crate::pool::run(t, &|| loop {
        let Some((q, y)) = jobs.lock().unwrap().next() else { break };
        let j = 8*q;
        for i in j..n {
            for (p,&x) in a[i*n+j..][..8.min(i+1-j)].iter().enumerate() {
                y[p*ld+i] = (0.5 * (x + a[(j+p)*n+i])) as f32;
            }
        }
        for (p, col) in y.chunks_mut(ld).enumerate() {
            col[j+p] = (a[(j+p)*(n+1)] - shift) as f32;
        }
    });
    if crate::potrf_f32(crate::Uplo::Lower,n,&mut l,ld).is_err() { return false }
    // Compute the row sums of |L| |L|ᵀ with two passes over each column.
    let mut sums = vec![vec![0.; n]; t];
    let jobs = Mutex::new(sums.iter_mut().enumerate());
    crate::pool::run(t, &|| loop {
        let Some((i, r)) = jobs.lock().unwrap().next() else { break };
        for j in (i..n).step_by(t) {
            let x = &l[j*ld+j..j*ld+n];
            let mut norm = [0.;8];
            for v in x.chunks(8) {
                for (s,&y) in norm.iter_mut().zip(v) { *s += y.abs() as f64 }
            }
            let w: f64 = norm.iter().sum();
            for (s,&y) in r[j..].iter_mut().zip(x) { *s += w * y.abs() as f64 }
        }
    });
    let (main, rest) = sums.split_first_mut().unwrap();
    for x in rest { for (v,w) in main.iter_mut().zip(x) { *v += *w } }
    // Each entry sees at most n products, n subtractions or additions, and
    // a division or two rounded square-root factors. Use 8(n+1) unit roundoffs
    // to cover formation, split reductions and the rounded norm estimate.
    let nf = n as f64 + 1.;
    let floor = nf * nf * f32::MIN_POSITIVE as f64;
    main.iter().all(|v| 4. * nf * f32::EPSILON as f64 * v + floor < shift)
}

// Reserve a second factorization for large problems whose cheaper LU
// comparison could not certify rank. Use a dyadic fraction of the smallest
// diagonal as a margin between definiteness and f32 rounding noise.
fn positive_part(n: usize, a: &[f64]) -> bool {
    if n <= 128 { return false }
    let d = a.iter().step_by(n+1).copied().fold(f64::INFINITY, f64::min);
    d > 0. && shifted_rank(n,a,0.3125*d)
}

/// A tiny residual for a consistent RHS does not establish that A is invertible:
/// rounding to f32 can introduce a nonzero pivot. Bound the amplification of
/// factorization errors using comparison solves. Fail closed to f64 LU.
fn rank_clear(n: usize, lu: &[f32], a: &[f64], na: f64, piv: &[usize]) -> bool {
    // Strict row dominance after permutation also suffices. Leave margin for the row sums.
    let mut order: Vec<_> = (0..n).collect();
    for (j, &i) in piv.iter().enumerate() { order.swap(i,j); }
    if order.into_iter().enumerate().all(|(j,i)| a[i+j*n].abs() > 0.51 * na) { return true }
    let n_eps = n as f64 * f32::EPSILON as f64;
    let mut row = vec![n as f64 * f32::MIN_POSITIVE as f64; n];
    // U row sums with an absolute allowance for underflow in each column.
    for (j, col) in lu.chunks_exact(n).enumerate() {
        for (r, &v) in row.iter_mut().zip(&col[..=j]) { *r += v.abs() as f64 }
    }
    // Bound |L^-1| |L| row by propagating both the original and updated sum.
    let mut v = row.clone();
    for (j, col) in lu.chunks_exact(n).enumerate() {
        // The backward pass can only increase this lower bound on growth.
        if !(8. * n_eps * v[j] < col[j].abs() as f64) { return false }
        let w = row[j] + v[j];
        for (r, &x) in v[j+1..].iter_mut().zip(&col[j+1..]) { *r += w * x.abs() as f64 }
    }
    // Bound |U^-1| times that vector. Use a conservative multiple of n eps
    // for the cast, panel updates, substitutions and division.
    for (j, col) in lu.chunks_exact(n).enumerate().rev() {
        let w = v[j] / col[j].abs() as f64;
        if !(8. * n_eps * w < 1.) { return false }
        for (r, &x) in v[..j].iter_mut().zip(col) { *r += w * x.abs() as f64 }
    }
    true
}

/// Comparison solves can overestimate growth even when a small matrix
/// is well conditioned. For those cases verify a right inverse directly.
/// Cap this extra work at 128 rows, below one MiB of temporary storage.
fn small_rank(n: usize, a: &[f64], na: f64, lu: &[f32], piv: &[usize]) -> bool {
    if n > 128 { return false }
    let mut m = lu.to_vec();
    if crate::getri_f32(n, &mut m, n, piv).is_err() { return false }
    let x: Vec<_> = m.into_iter().map(f64::from).collect();
    let mut r = vec![0.;n*n];
    for i in 0..n { r[i*(n+1)] = 1.; }
    gemm_f64(ColMajor,NoTrans,NoTrans,n,n,n,-1.,a,n,&x,n,1.,&mut r,n);
    ninf(&r,n,n) + 8. * n as f64 * f64::EPSILON * na * ninf(&x,n,n) < 1.
}

fn solve(n: usize, nrhs: usize, a: &[f64], b: &[f64], inverse: bool) -> Result<(Vec<f64>, f64, bool), usize> {
    let nn = n.checked_mul(n).expect("bismuth::solve_f64_ir: n * n overflows usize");
    let nb = n.checked_mul(nrhs).expect("bismuth::solve_f64_ir: n * nrhs overflows usize");
    assert!(a.len() >= nn, "bismuth::solve_f64_ir: a has {} elements, needs {nn}", a.len());
    assert!(inverse || b.len() >= nb, "bismuth::solve_f64_ir: b has {} elements, needs {nb}", b.len());
    let (a, b) = (&a[..nn], if inverse { &[][..] } else { &b[..nb] });
    if nb == 0 {
        return if a.iter().all(|v| v.is_finite()) { Ok((Vec::new(), 0.0, false)) } else { Err(n) };
    }
    // For large pooled solves, search for dominant pivots while computing the norm.
    // The full inverse keeps partial pivoting for its initial f32 approximation.
    let spec = !inverse && n >= 1024 && crate::pool::threads() >= 8;
    let (na, cand) = if spec { pick(a, n) } else { (ninf(a, n, n), Vec::new()) };
    if !na.is_finite() || b.iter().any(|v| !v.is_finite()) { return Err(n) }
    let mut x = vec![0.0; nb];
    let mut a32 = vec![0.0f32; nn];
    let mut ipiv = vec![0; n];
    // For an inverse, materialize the f32 inverse of the LU factors once. Each
    // correction then applies them by one GEMM. All residuals use the original A.
    let explicit = inverse && n >= 128;
    let seeded = spec && ordered(n, a, na, &cand, &mut a32, &mut ipiv);
    if (seeded || down(a, 1.0, &mut a32) && getrf_f32(n, n, &mut a32, n, &mut ipiv).is_ok())
        && (inverse || seeded || rank_clear(n, &a32, a, na, &ipiv)
            || small_rank(n, a, na, &a32, &ipiv) || positive_part(n,a))
        && (!explicit || crate::getri_f32(n, &mut a32, n, &ipiv).is_ok()) {
        let mut solve = |r: &mut [f64], it: usize, norm: f64| {
            // With T = R - diag(R), the exact residual after compensation is
            // T² + R(HR + TH), H = diag(R). At 2^-16 the cubic term is bounded
            // by 2*norm³ < TARGET. T² and rounding still need full verification.
            if explicit && it == 1 && norm <= 1. / 65536. {
                return correct(n, r, norm, &mut a32, &ipiv);
            }
            if explicit && it == 0 {
                return strips(r, |i, col| {
                    let mut ok = true;
                    for (x, &v) in col.iter_mut().zip(&a32[i..]) { *x = v as f64; ok &= v.is_finite(); }
                    ok
                });
            } else if !inverse {
                return solve_columns(n, &a32, &ipiv, r);
            } else {
                if it == 0 { set_diagonal(n,r); }
                let s = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let mut r32 = vec![0.0f32; r.len()];
                if !(s > 0.0 && s.is_finite()) || !down(r, 1.0 / s, &mut r32) { return false }
                if explicit {
                    let mut delta = vec![0.0f32; r.len()];
                    crate::gemm_f32(ColMajor, NoTrans, NoTrans, n, n, n, 1., &a32, n, &r32, n, 0., &mut delta, n);
                    r32 = delta;
                } else {
                    getrs_f32(NoTrans, n, nrhs, &a32, n, &ipiv, &mut r32, n);
                }
                r.iter_mut().zip(&r32).for_each(|(r, &d)| *r = d as f64 * s);
            }
            r.iter().all(|v| v.is_finite())
        };
        if let Some(res) = refine(n, nrhs, a, b, na, &mut x, inverse, &mut solve) { return Ok((x, res, false)) }
    }
    drop(a32);
    let mut lu = crate::gather(a.len(), a.iter().copied()); // fallback: f64 LU; its singular pivot is the real one
    getrf_f64(n, n, &mut lu, n, &mut ipiv)?;
    x.fill(0.0);
    let mut solve = |r: &mut [f64], it: usize, _: f64| {
        if inverse && it == 0 { set_diagonal(n,r); }
        getrs_f64(NoTrans, n, nrhs, &lu, n, &ipiv, r, n);
        r.iter().all(|v| v.is_finite())
    };
    refine(n, nrhs, a, b, na, &mut x, inverse, &mut solve).map(|res| (x, res, true)).ok_or(n)
}

/// Applies the f32 LU to every column of `r` in one batched solve. Each column is scaled to about one first, so
/// neither its own size nor that of its neighbours can flush it to zero in f32. False on a non-finite value.
fn solve_columns(n: usize, lu: &[f32], piv: &[usize], r: &mut [f64]) -> bool {
    let nrhs = r.len() / n;
    let mut scales = vec![1.0; nrhs];
    let mut r32 = vec![0.0f32; r.len()];
    for ((col, dst), scale) in r
        .chunks_exact(n)
        .zip(r32.chunks_exact_mut(n))
        .zip(&mut scales)
    {
        let top = ninf(col, n, 1);
        if top != 0.0 {
            // The reciprocal of a subnormal can overflow.
            *scale = (1.0 / top).min(f64::MAX);
        }
        if !down(col, *scale, dst) {
            return false;
        }
    }
    getrs_f32(NoTrans, n, nrhs, lu, n, piv, &mut r32, n);
    for ((col, src), scale) in r.chunks_exact_mut(n).zip(r32.chunks_exact(n)).zip(&scales) {
        for (v, &d) in col.iter_mut().zip(src) {
            *v = d as f64 / scale;
        }
    }
    r.iter().all(|v| v.is_finite())
}

/// M is the f32 inverse. With R=I−AM and H=diag(R), use M Z with
/// Z=R+HR+RH−H². This cancels diagonal terms of R² at quadratic cost.
/// Keep the pivot entries E of M and diag(Z) out of the rounded dense product.
/// Only the next full f64 residual can accept the resulting iterate.
fn correct(n: usize, r: &mut [f64], norm: f64, m: &mut [f32], piv: &[usize]) -> bool {
    let mut q: Vec<_> = (0..n).collect();
    for (i,&j) in piv.iter().enumerate() { q.swap(i,j); }
    let h: Vec<_> = (0..n).map(|i| r[i*(n+1)]).collect();
    let t = if r.len() >= 1 << 18 { crate::pool::threads() } else { 1 };
    // Bound the two temporary f32 planes to 16 MiB each, or one column.
    // Every strip uses the same full K range and the same residual scale.
    let width = n.min(((1<<22)/n).max(1));
    let (mut w, mut y) = (vec![0f32; n*width], vec![0f32; n*width]);
    let e: Vec<_> = (0..n).map(|i| std::mem::take(&mut m[i+q[i]*n])).collect();
    let scale = 1. / norm;
    let ok = AtomicBool::new(true);
    for (p, block) in r.chunks_mut(n*width).enumerate() {
        let start = p*width;
        let work = Mutex::new(block.chunks_mut(n).zip(w.chunks_mut(n)).enumerate());
        crate::pool::run(t, &|| loop {
            let Some((j, (col, dst))) = work.lock().unwrap().next() else { break };
            let j = start+j;
            let mut finite = true;
            for ((z, &v), d) in col.iter_mut().zip(&h).zip(&mut *dst) {
                *z *= 1. + h[j] + v;
                *d = (*z * scale) as f32;
                finite &= d.is_finite();
            }
            col[j] = h[j] * (1. + h[j]);
            dst[j] = 0.;
            if !finite { ok.store(false, Relaxed); }
        });
        if !ok.load(Relaxed) { break }
        crate::gemm_f32(ColMajor, NoTrans, NoTrans, n,block.len()/n,n,1.,m,n,&w,n,0.,&mut y,n);
        // MZ = (M−E) offdiag(Z) + M diag(Z) + E offdiag(Z).
        let work = Mutex::new(block.chunks_mut(n).enumerate());
        crate::pool::run(t, &|| {
            let mut v = vec![0.; n];
            loop {
                let Some((j, col)) = work.lock().unwrap().next() else { break };
                let k = start+j;
                v.copy_from_slice(col);
                let d = std::mem::take(&mut v[k]);
                let mut finite = true;
                for i in 0..n {
                    let x = if q[i] == k { e[i] } else { m[i+k*n] };
                    col[i] = y[i+j*n] as f64 * norm + x as f64 * d + e[i] as f64 * v[q[i]];
                    finite &= col[i].is_finite();
                }
                if !finite { ok.store(false, Relaxed); }
            }
        });
        if !ok.load(Relaxed) { break }
    }
    for i in 0..n { m[i+q[i]*n] = e[i]; }
    ok.into_inner()
}

/// Requires the unscaled infinity norm of the inverse residual to be below one as well.
/// Inverts the packed column-major `n x n` matrix `A`: [`solve_f64_ir`] with `B = I`; same results and errors.
pub fn invert_f64_ir(n: usize, a: &[f64]) -> Result<(Vec<f64>, f64, bool), usize> {
    let _timer = crate::monitor::enter("invert_f64_ir");
    // The identity is generated directly in residual storage.
    solve(n, n, a, &[], true)
}
/// Invert a packed column-major n × n matrix in f64 and check the full residual.
/// Returns (X, ||I−AX||∞ / (||A||∞ ||X||∞ + 1)). As in [`invert_f64_ir`],
/// the computed unscaled norm must be below one and the relative error at most
/// 1e-13 √n. Targets 1e-14, allowing up to five f64 corrections if necessary.
/// Err(j) identifies a zero LU pivot. Err(n) means verification failed.
/// Finite input can still fail if factorization or inversion overflows.
/// Panics if n² overflows or the input is too short.
pub fn invert_f64_checked(n: usize, a: &[f64]) -> Result<(Vec<f64>, f64), usize> {
    let _timer = crate::monitor::enter("invert_f64_checked");
    let nn = n.checked_mul(n).expect("bismuth::invert_f64_checked: size overflow");
    let a = &a[..nn];
    if n == 0 { return Ok((Vec::new(), 0.)) }
    let na = ninf(a,n,n);
    if !na.is_finite() { return Err(n) }
    let (mut x, mut piv, mut fail) = (vec![0.; nn], vec![0; n], n);
    let mut lu = Vec::new();
    let mut solve = |r: &mut [f64], it: usize, _: f64| {
        if it == 0 {
            strips(r, |i, p| { p.copy_from_slice(&a[i..i+p.len()]); true });
            if let Err(k) = getrf_f64(n,n,r,n,&mut piv) { fail = k; return false }
            if !strips(r, |_, p| p.iter().all(|v| v.is_finite())) { return false }
            if let Err(k) = crate::getri_f64(n,r,n,&piv) { fail = k; return false }
            return true // The next norm detects nonfinite entries before any use of X.
        } else {
            // GETRI overwrote the factors. Rebuild them only for a correction.
            if lu.is_empty() {
                lu.extend_from_slice(a);
                if let Err(k) = getrf_f64(n,n,&mut lu,n,&mut piv) { fail = k; return false }
            }
            getrs_f64(NoTrans,n,n,&lu,n,&piv,r,n);
        }
        strips(r, |_, p| p.iter().all(|v| v.is_finite()))
    };
    let res = refine(n,n,a,&[],na,&mut x,true,&mut solve).ok_or(fail)?;
    Ok((x,res))
}
#[test]
fn keep_verified_inverse_on_worse_or_failed_correction() {
    for fail in [false,true] {
        let (mut x, mut steps) = (vec![0.], 0);
        let first = 1. + 256. * f64::EPSILON;
        let err = refine(1,1,&[1.],&[],1.,&mut x,true,&mut |r,it,_| {
            steps += 1;
            r[0] = if it == 0 { first } else { -r[0] };
            !(fail && it == 1)
        });
        assert_eq!((steps, x[0], err), (2, first, Some((first - 1.) / (first + 1.))));
    }
}
#[test]
fn an_unproven_inverse_is_corrected_further() {
    // The first iterate meets the target only because the norm of A is said to be huge.
    let (mut x, mut steps) = (vec![0.], 0);
    let err = refine(1,1,&[1.],&[],1e30,&mut x,true,&mut |r,it,_| { steps += 1; if it == 0 { r[0] = 3.; } true });
    assert_eq!((steps, x[0], err), (2, 1., Some(0.)));
}
/// Transform independent strips, retaining finite checks on every element.
fn strips(x: &mut [f64], f: impl Fn(usize, &mut [f64]) -> bool + Sync) -> bool {
    if x.len() < 1<<18 || crate::pool::threads() == 1 { return f(0,x); }
    let it = Mutex::new(x.chunks_mut(1<<15).enumerate());
    let ok = AtomicBool::new(true);
    crate::pool::run(crate::pool::threads(), &|| loop {
        let Some((i, part)) = it.lock().unwrap().next() else { break };
        if !f(i<<15, part) { ok.store(false, Relaxed); }
    });
    ok.into_inner()
}
// Set the diagonal of an otherwise zero matrix.
fn set_diagonal(n: usize, r: &mut [f64]) {
    for v in r.iter_mut().step_by(n+1) { *v=1.; }
}
/// An initial inverse callback receives zeroed storage. Only GETRS needs to set the
/// diagonal before use. Explicit inverse seeds overwrite the entire matrix.
/// From `x = 0`: one initial solve plus up to [`CORRECTIONS`], each a `solve` of the f64 residual. Keeps the best
/// iterate; stops at [`TARGET`], on a non-finite value, a zero denominator, or stagnation (residual not halved).
/// Returns the verified residual of the `x` it leaves, or `None` when that residual exceeds `1e-13 sqrt(n)`.
#[allow(clippy::too_many_arguments)]
fn refine(n: usize, nrhs: usize, a: &[f64], b: &[f64], na: f64, x: &mut Vec<f64>,
          inverse: bool, solve: &mut dyn FnMut(&mut [f64], usize, f64) -> bool) -> Option<f64> {
    let (mut r, mut best, mut prev) = (vec![0.0; x.len()], None::<(Vec<f64>, f64)>, f64::INFINITY);
    let mut scales = vec![1.0; nrhs];
    for it in 0..=CORRECTIONS + 1 {
        let nx = if it == 0 || !inverse { 0. } else { ninf(x, n, nrhs) };
        if !nx.is_finite() { break }
        if inverse {
            if it != 0 {
                strips(&mut r, |_, part| { part.fill(0.); true });
                set_diagonal(n,&mut r);
            }
        } else { r.copy_from_slice(b); }
        if it > 0 { gemm_f64(ColMajor, NoTrans, NoTrans, n, nrhs, n, -1.0, a, n, x, n, 1.0, &mut r, n); } // x is exactly zero before the first solve.
        let num = if it == 0 || !inverse { 1. } else { ninf(&r, n, nrhs) }; // used only by the inverse
        let res = if inverse {
            backward_error(num, na, nx, 1.)
        } else {
            worst_column(n, a, na, b, x, &mut r, &mut scales)
        };
        if !res.is_finite() { break }
        if (!inverse || num < 1. && proves_inverse(n, a, x, num, na * nx)) && best.as_ref().is_none_or(|(_, b)| res < *b) {
            if res <= TARGET { return Some(res); } // already in x
            if res <= 1e-13 * (n as f64).sqrt() { best = Some((x.clone(), res)) }
        }
        // An inverse can have a small residual next to huge norms and still not be proven: then it is corrected further.
        if it == CORRECTIONS + 1 || res > 0.5 * prev || !solve(&mut r, it, num) { break }
        prev = res;
        if !inverse {
            for ((x, r), s) in x.chunks_exact_mut(n).zip(r.chunks_exact(n)).zip(&scales) {
                x.iter_mut().zip(r).for_each(|(x, d)| *x += d / s);
            }
        } else if it == 0 { std::mem::swap(x, &mut r); } else {
            strips(x, |i, part| {
                part.iter_mut().zip(&r[i..]).for_each(|(x,d)| *x += d);
                true
            });
        }
    }
    let (bx, res) = best?;
    *x = bx;
    Some(res)
}

/// `||I - A X|| < 1` shows that `A` is invertible, but only if it holds for the exact residual. Its rounding error is at
/// most `(n + 2) eps |A| |X|`. The product of the norms bounds that for ordinary matrices without further work.
fn proves_inverse(n: usize, a: &[f64], x: &[f64], num: f64, norms: f64) -> bool {
    let limit = (1. - num) / ((n + 2) as f64 * f64::EPSILON);
    if norms < limit { return true }
    let product = |m: &[f64], v: &[f64]| {
        let mut out = vec![0.; n];
        for (col, v) in m.chunks_exact(n).zip(v) { out.iter_mut().zip(col).for_each(|(o, m)| *o += m.abs() * v) }
        out
    };
    product(a, &product(x, &vec![1.; n])).iter().all(|&row| row < limit)
}

/// `num / (na nx + nb)` without overflow in the denominator. Not finite if any norm is NaN.
fn backward_error(num: f64, na: f64, nx: f64, nb: f64) -> f64 {
    let den = na * nx + nb;
    if num == 0. && den == 0. {
        return 0.;
    }
    if den.is_finite() {
        return num / den;
    }
    let m = na.max(nb);
    (num / m) / ((na / m) * nx + nb / m)
}

/// Largest backward error over the columns of `r = B - A X`; not finite if any column's error is not.
/// A subnormal residual can vanish before convergence, so a tiny column is evaluated again as `s b - A (s x)`.
/// Its `s` goes to `scales` and is undone on the correction. This never amplifies `A` or changes the LU factors.
fn worst_column(
    n: usize,
    a: &[f64],
    na: f64,
    b: &[f64],
    x: &[f64],
    r: &mut [f64],
    scales: &mut [f64],
) -> f64 {
    let parallel = b.len() >= 1 << 18 && b.len() > n;
    let threads = if parallel { crate::pool::threads() } else { 1 };
    let worst = Mutex::new(0.0f64);
    let solution = b.chunks_exact(n).zip(x.chunks_exact(n));
    let work = Mutex::new(solution.zip(r.chunks_exact_mut(n)).zip(scales));
    crate::pool::run(threads, &|| loop {
        let Some((((b, x), r), s)) = work.lock().unwrap().next() else {
            break;
        };
        let (nx, nb) = (ninf(x, n, 1), ninf(b, n, 1));
        *s = 1.;
        // For x = 0, r is already exactly b. Scaling it would add a GEMM and could overflow the substitution.
        if nx > 0. && na * nx + nb < n as f64 * f64::MIN_POSITIVE {
            // Even the smallest subnormal times s exceeds n * MIN_POSITIVE.
            *s = 2f64.powi(96);
            let sx: Vec<_> = x.iter().map(|v| *s * v).collect();
            for (v, b) in r.iter_mut().zip(b) {
                *v = *s * b;
            }
            gemm_f64(
                ColMajor, NoTrans, NoTrans, n, 1, n, -1., a, n, &sx, n, 1., r, n,
            );
        }
        let error = backward_error(ninf(r, n, 1), na, *s * nx, *s * nb);
        let mut worst = worst.lock().unwrap();
        if error > *worst || error.is_nan() {
            *worst = error;
        }
    });
    worst.into_inner().unwrap()
}

/// Infinity norm (max row sum of |m|) of the packed column-major `rows x cols` matrix; NaN if any entry is not finite.
fn ninf(m: &[f64], rows: usize, cols: usize) -> f64 {
    if cols == 1 {
        return m[..rows].iter().fold(0., |mx, x| if !x.is_finite() { f64::NAN } else if x.abs() > mx { x.abs() } else { mx })
    }
    let mut s = vec![0.0f64; rows];
    // Each strip sums its own set of rows in the original column order.
    let sum = |i: usize, part: &mut [f64]| for c in m.chunks_exact(rows).take(cols) {
        for (x, v) in part.iter_mut().zip(&c[i..]) { *x += v.abs(); }
    };
    let t = if m.len() >= 1 << 20 && rows >= 512 { crate::pool::threads() } else { 1 };
    if t == 1 { sum(0, &mut s) } else {
        let w = rows.div_ceil(t).next_multiple_of(32);
        let work = Mutex::new(s.chunks_mut(w).enumerate());
        crate::pool::run(t, &|| loop {
            let Some((i, part)) = work.lock().unwrap().next() else { break };
            sum(i*w, part);
        });
    }
    s.into_iter().fold(0., |m, v| if !v.is_finite() { f64::NAN } else if v > m { v } else { m })
}
/// [`ninf`] of the square `a` with the same row strips and summation order. Each row also records the last
/// column whose magnitude exceeds the sum before it. An entry above 0.51 times the row sum is always that column.
fn pick(a: &[f64], n: usize) -> (f64, Vec<usize>) {
    let (mut s, mut c) = (vec![0.0f64; n], vec![0usize; n]);
    let t = crate::pool::threads();
    let w = n.div_ceil(t).next_multiple_of(32);
    let work = Mutex::new(s.chunks_mut(w).zip(c.chunks_mut(w)).enumerate());
    crate::pool::run(t, &|| loop {
        let Some((i, (sum, cand))) = work.lock().unwrap().next() else { break };
        for (j, col) in a.chunks_exact(n).enumerate() {
            for ((x, p), v) in sum.iter_mut().zip(cand.iter_mut()).zip(&col[i*w..]) {
                let v = v.abs();
                *p = if v > *x { j } else { *p };
                *x += v;
            }
        }
    });
    (s.into_iter().fold(0., |m, v| if !v.is_finite() { f64::NAN } else if v > m { v } else { m }), c)
}
/// f32 LU of `P A` without pivots across tiles, where row `q[j]` of `A` holds a certified dominant entry in
/// column `j`. False sends the caller to the ordinary cast and LU; `a32` and `ipiv` are then rewritten.
fn ordered(n: usize, a: &[f64], na: f64, cand: &[usize], a32: &mut [f32], ipiv: &mut [usize]) -> bool {
    use crate::{Diag::{NonUnit, Unit}, Side::{Left, Right}, Uplo::{Lower, Upper}};
    if !(4. * f32::MIN_POSITIVE as f64 <= na && na <= f32::MAX as f64 / 4.) { return false }
    let mut q = vec![usize::MAX; n];
    for (i, &j) in cand.iter().enumerate() {
        if !(a[i+j*n].abs() > 0.51 * na) || q[j] != usize::MAX { return false }
        q[j] = i;
    }
    // The finite row norm bounds every entry by MAX_f32/4. The distinct
    // dominant columns already prove the same rank criterion as rank_clear.
    let work = Mutex::new(a32.chunks_mut(16*n).zip(a.chunks(16*n)));
    crate::pool::run(crate::pool::threads(), &|| loop {
        let Some((d, s)) = work.lock().unwrap().next() else { break };
        for (d, s) in d.chunks_exact_mut(n).zip(s.chunks_exact(n)) {
            for (d, &r) in d.iter_mut().zip(&q) { *d = s[r] as f32; }
        }
    });
    // LAPACK swaps that bring row q[j] to position j.
    let (mut at, mut pos): (Vec<usize>, Vec<usize>) = ((0..n).collect(), (0..n).collect());
    for j in 0..n {
        let p = pos[q[j]];
        ipiv[j] = p;
        at.swap(j, p);
        (pos[at[j]], pos[at[p]]) = (j, p);
    }
    let (mut d, mut u, mut lp) = (vec![0f32; 256*256], Vec::new(), [0usize; 256]);
    for k in (0..n).step_by(256) {
        let b = 256.min(n-k);
        let m = n-k-b;
        let tile = &mut d[..b*b];
        for (t, c) in tile.chunks_exact_mut(b).zip(a32[k*n..].chunks(n)) { t.copy_from_slice(&c[k..k+b]) }
        if getrf_f32(b, b, tile, b, &mut lp[..b]).is_err()
            || (0..b).any(|i| lp[i] != i || !tile[i*(b+1)].is_finite() || tile[i*(b+1)] == 0.) { return false }
        for (t, c) in tile.chunks_exact(b).zip(a32[k*n..].chunks_mut(n)) { c[k..k+b].copy_from_slice(t) }
        if m == 0 { break }
        let (l, r) = a32.split_at_mut((k+b)*n);
        crate::trsm_f32(ColMajor, Right, Upper, NoTrans, NonUnit, m, b, 1., tile, b, &mut l[k*n+k+b..], n);
        crate::trsm_f32(ColMajor, Left, Lower, NoTrans, Unit, b, m, 1., tile, b, &mut r[k..], n);
        u.resize(b*m, 0.);
        for (x, c) in u.chunks_exact_mut(b).zip(r.chunks(n)) { x.copy_from_slice(&c[k..k+b]) }
        crate::gemm_f32(ColMajor, NoTrans, NoTrans, m, m, b, -1., &l[k*n+k+b..], n, &u, b, 1., &mut r[k+b..], n);
    }
    true
}
/// `dst = (src * k) as f32`, on the pool for large inputs; false if any converted value is not finite.
fn down(src: &[f64], k: f64, dst: &mut [f32]) -> bool {
    let ok = AtomicBool::new(true);
    let f = |s: &[f64], d: &mut [f32]| {
        let mut finite = true;
        for (d, &v) in d.iter_mut().zip(s) { *d = (v * k) as f32; finite &= d.is_finite(); }
        if !finite { ok.store(false, Relaxed) }
    };
    if src.len() < 1 << 18 { f(src, dst) } else {
        let it = Mutex::new(src.chunks(1 << 15).zip(dst.chunks_mut(1 << 15)));
        crate::pool::run(crate::pool::threads(), &|| loop { let Some((s, d)) = it.lock().unwrap().next() else { break }; f(s, d) });
    }
    ok.into_inner()
}

#[test]
fn scaled_residual_guards() {
    assert!(invert_f64_ir(3, &[1.,0.,1.,0.,1.,1.,16777216.,1.,16777217.]).is_err());
    let (x,err,_) = solve_f64_ir(1,1,&[1e308],&[1e308]).unwrap();
    assert_eq!(x,[1.]); assert_eq!(err,0.);
}

/// Solves `A X = B` for columns `sizes[j] * (A unit)` and checks every entry against `sizes[j] * unit`.
#[cfg(test)]
fn check_columns(a: &[f64], rhs: &[f64], unit: &[f64], sizes: &[f64], fallback: bool) {
    let n = unit.len();
    let b: Vec<_> = sizes
        .iter()
        .flat_map(|s| rhs.iter().map(move |v| s * v))
        .collect();
    let (x, res, high) = solve_f64_ir(n, sizes.len(), a, &b).unwrap();
    assert_eq!(high, fallback);
    assert!(res <= TARGET, "residual {res:e}");
    for (i, v) in x.iter().enumerate() {
        let want = sizes[i / n] * unit[i % n];
        assert!(
            (v - want).abs() <= 1e-14 * want,
            "x[{i}] = {v:e}, expected {want:e}"
        );
    }
}

#[test]
fn every_column_verifies() {
    let sizes = [1., 1e-50, 0., 1e200, 1e-310];
    check_columns(&[1.], &[1.], &[1.], &[1., 1e-50, 0.], false);
    check_columns(&[2., -1., -1., 2.], &[1., 1.], &[1., 1.], &sizes, false);
    check_columns(
        &[2., -1., -1., 2.],
        &[1., 1.],
        &[1., 1.],
        &[1e-310, 1e-310],
        false,
    );
    let near_singular = [1., 1., 1., 1. + 2f64.powi(-30)]; // the f32 LU fails
    check_columns(&near_singular, &[1., 1.], &[1., 0.], &sizes, true);
    // Enough columns to verify them on the pool. Every row of A sums to one.
    let n = 64;
    let mut a = vec![0.; n * n];
    for i in 0..n {
        a[i * (n + 1)] = 2.;
        a[i + (i + 1) % n * n] = -1.;
    }
    let ones = vec![1.; n];
    let many: Vec<_> = sizes.iter().copied().cycle().take(4097).collect();
    check_columns(&a, &ones, &ones, &many, false);
}

#[test]
fn worst_column_sets_the_error() {
    let mut scales = [1.; 2];
    let mut error =
        |x: &[f64], r: &mut [f64]| worst_column(1, &[1.], 1., &[1., 1e-50], x, r, &mut scales);
    assert_eq!(error(&[1., 1e-50], &mut [0., 0.]), 0.);
    assert_eq!(error(&[1., 0.], &mut [0., 1e-50]), 1.);
    assert!(!error(&[f64::NAN, 1e-50], &mut [f64::NAN, 0.]).is_finite());
}

#[test]
fn pivoted_correction() {
    // The swaps map rows to columns [2,0,1]. Folding these large entries into
    // the f32 product would lose the smaller addends at the same output.
    let a = 33554432f32;
    let mut m = [1.,a,1.,1.,1.,a,a,1.,1.];
    let (orig, h) = (m, 2f64.powi(-23));
    let mut r = std::array::from_fn::<_,9,_>(|i| if i%4 == 0 { 2.*h } else { h });
    assert!(correct(3, &mut r, 4.*h, &mut m, &[2,2,2]));
    assert_eq!(m, orig);
    let z = |k,j| if k == j { 2.*h*(1.+2.*h) } else { h*(1.+4.*h) };
    for j in 0..3 { for i in 0..3 { assert_eq!(r[i+3*j], (0..3).map(|k| orig[i+3*k] as f64 * z(k,j)).sum::<f64>()); } }
}

#[test]
fn tiny_rhs() {
    let (d, t) = (f64::MIN_POSITIVE, f64::from_bits(1));
    let (x,r,_) = solve_f64_ir(2,1,&[d,d/8.,d/8.,d],&[t,t]).unwrap();
    assert!((0.0..=1e-14).contains(&r));
    for v in x { assert!((v / f64::EPSILON - 8./9.).abs() < 1e-14); }
    // A scaled Wilkinson block grows by eight during LU. The last column
    // agrees with column 3 up to the final, subnormal pivot.
    let mut a = [0.;25];
    let h = 2f64.powi(925);
    for j in 0..5 { for i in 0..4 {
        a[i+5*j] = if j >= 3 || i == j { h } else if i > j { -h } else { 0. };
    }}
    a[24] = t;
    let (x,r,_) = solve_f64_ir(5,1,&a,&[0.,0.,0.,0.,t]).unwrap();
    assert_eq!(x,[0.,0.,0.,-1.,1.]);
    assert_eq!(r,0.);
    for i in 0..5 {
        let v = (0..5).map(|j| x[j]*a[i+5*j]).sum::<f64>();
        assert_eq!(v, if i == 4 { t } else { 0. });
    }
}

#[test]
fn shifted_symmetric_part() {
    // A positive symmetric part plus dense skew. No row dominates and the
    // triangular comparison bound is too pessimistic, but H has eigenvalues in [0.75,1.25].
    for n in [129usize, 513] {
        let mut a = vec![0.;n*n];
        for i in 0..n {
            a[i*(n+1)] = 1.;
            for j in 0..i {
                let v = if (i*j + i + 3*j) % 7 < 3 { 0.125 } else { -0.125 };
                a[i+j*n] = v;
                a[j+i*n] = -v;
            }
        }
        a[7+8*n] += 0.25;
        a[8+7*n] += 0.25;
        assert!(shifted_rank(n,&a,0.3125));
        crate::pool::run(1, &|| assert!(shifted_rank(n,&a,0.3125)));
        // A tiny shift leaves a positive factor but cannot cover roundoff.
        assert!(!shifted_rank(n,&a,f32::EPSILON as f64));
        let mv = |a: &[f64], x: &[f64]| -> Vec<f64> {
            (0..n).map(|i| (0..n).map(|j| a[i+j*n] * x[j]).sum()).collect()
        };
        let b = mv(&a, &(0..n).map(|i| (i%3) as f64 - 1.).collect::<Vec<_>>());
        let (x,res,high) = solve_f64_ir(n,1,&a,&b).unwrap();
        assert!(!high && (0.0..=1e-14).contains(&res));
        assert!(mv(&a,&x).iter().zip(b).all(|(ax,b)| (ax-b).abs() <= 1e-11));

        // Modify only the cross-strip pair to make H indefinite.
        a[7+8*n] += 1.;
        a[8+7*n] += 1.;
        assert!(!shifted_rank(n,&a,0.3125));
        a[7+8*n] -= 1.;
        a[8+7*n] -= 1.;
        // A consistent RHS conceals a zero f64 pivot in the final block.
        let k = n-2;
        for i in 0..k { for j in k..n { a[i+j*n] = 0.; a[j+i*n] = 0.; } }
        let q = 1. + 2f64.powi(-24);
        a[k*n+k+1] = 0.75;
        a[k*n+k+n] = q;
        a[k*n+k+n+1] = 0.75*q;
        assert!(!shifted_rank(n,&a,0.2));
        let mut b = vec![0.;n];
        b[k] = 1.; b[k+1] = 0.75;
        assert_eq!(solve_f64_ir(n,1,&a,&b),Err(n-1));
    }
}

#[test]
fn positive_jacobi_and_fallback() {
    // A = I + S, where the skew blocks of S are scaled Hadamard matrices.
    // S² = -I/32. The iteration converges despite a row sum of 3.
    let n = 256usize;
    let mut a = vec![0.;n*n];
    for i in 0..n { a[i*(n+1)] = 1.; }
    for i in 0usize..128 {
        for j in 0..128 {
            let v = if (i & j).count_ones() % 2 == 0 { 1./64. } else { -1./64. };
            a[i+(128+j)*n] = v;
            a[128+j+i*n] = -v;
        }
    }
    let want: Vec<_> = (0..n).map(|i| (i%3) as f64 - 1.).collect();
    let b: Vec<_> = (0..n).map(|i| (0..n).map(|j| a[i+j*n]*want[j]).sum()).collect();
    let (x,err,path) = solve_f64_auto(n,1,&a,&b).unwrap();
    assert!(matches!(path,SolvePath::Jacobi { steps: 13..=32 }));
    assert!((0.0..=2e-15).contains(&err));
    assert!(x.iter().zip(want).all(|(v,w)| (*v-w).abs() <= 1e-13));

    // The final four rows have distinct maximum entries. A consistent
    // RHS solves exactly on step one, but the last LU pivot is zero.
    a.fill(0.);
    for i in 0..n { a[i*(n+1)] = 1.; }
    let mut b = vec![0.;n];
    b[n-4] = 1.; b[n-3] = -1.;
    for i in n-4..n-2 { for j in n-2..n { a[i+j*n] = -0.5; a[j+i*n] = -0.5; } }
    assert_eq!(solve_f64_auto(n,1,&a,&b),Err(n-1));
    // With spectral radius 7/8 this RHS still needs work at step 32.
    for i in n-4..n-2 { for j in n-2..n { a[i+j*n] = -0.4375; a[j+i*n] = -0.4375; } }
    b[n-4..].fill(1.);
    let (x,err,path) = solve_f64_auto(n,1,&a,&b).unwrap();
    assert!(matches!(path,SolvePath::F32Lu | SolvePath::F64Lu));
    assert!(x[n-4..].iter().all(|v| (*v-8.).abs() <= 1e-12));
    assert!((0.0..=1e-14).contains(&err));
}

#[test]
fn correction_crosses_plane_boundary() {
    // At 2049 the second block has only two columns. M = I + 2P, where
    // the three-cycle P sends the first row to the final column.
    let n = 2049;
    let mut piv: Vec<_> = (0..n).collect();
    piv[..2].fill(n-1);
    let col = |i| if i == 0 { n-1 } else if i == 1 { 0 } else if i == n-1 { 1 } else { i };
    let mut m = vec![0f32;n*n];
    let mut r = vec![0f64;n*n];
    let h = 2f64.powi(-20);
    for j in 0..n {
        m[j+j*n] = 1.;
        m[j+col(j)*n] += 2.;
        r[(j+1)%n+j*n] = h;
    }
    r[n*n-1] = h;
    assert!(correct(n, &mut r, 2.*h, &mut m, &piv));
    for j in 0..n {
        assert_eq!(m[j+col(j)*n], if col(j)==j { 3. } else { 2. });
        let src = (j+1)%n;
        // The last diagonal scales both nonzero off-diagonals that touch
        // it, and adds a second nonzero to the last column of Z.
        let z = |i| if i != src && !(i==j && j==n-1) { 0. }
                    else if j==n-1 || src==n-1 { h*(1.+h) } else { h };
        for i in 0..n {
            assert_eq!(r[i+j*n], z(i)+2.*z(col(i)), "row {i}, column {j}");
        }
    }
}

#[test]
fn ordered_seed_across_tile_boundaries() {
    // PA=LU with a three-cycle. Both Schur updates change the next diagonal.
    let n=513;
    let mut a=vec![0.;n*n];
    let row = |i| match i { 0=>512, 256=>0, 512=>256, _=>i };
    for j in 0..n { a[row(j)+n*j]=2. }
    for (i,j,x) in [(0,256,0.25), (256,0,0.25), (256,256,2.+1./32.),
                    (256,512,0.25), (512,256,-0.25), (512,512,2.-1./32.)] {
        a[row(i)+n*j]=x;
    }
    let (na,c)=pick(&a,n);
    assert_eq!(na,ninf(&a,n,n));
    let (mut lu,mut p)=(vec![f32::NAN;n*n],vec![usize::MAX;n]);
    assert!(ordered(n,&a,na,&c,&mut lu,&mut p));
    let mut orig:Vec<_>=(0..n).collect();
    for (j,&i) in p.iter().enumerate() {
        assert!((j..n).contains(&i));
        orig.swap(i,j);
        assert_eq!(orig[j],row(j));
        for (i,&v) in lu[j*n..][..n].iter().enumerate() {
            let want=match (i,j) {
                (256,0)=>0.125, (512,256)=>-0.125, (0,256)|(256,512)=>0.25,
                _ if i==j=>2., _=>0.,
            };
            assert_eq!(v,want,"factor ({i},{j})");
        }
    }
    // A duplicated row cannot certify the rank.
    for j in 0..n { a[row(256)+n*j]=a[row(0)+n*j] }
    let (na,c)=pick(&a,n);
    assert!(!ordered(n,&a,na,&c,&mut lu,&mut p));
}

#[test]
fn compensate_disjoint_upper_entries() {
    // The f32 cast drops both perturbations. A plain f32 correction would
    // round their ratio 1/3 and leave the smaller inverse entry two ulps off.
    let n = 128;
    let mut a = vec![0.; n*n];
    for i in 0..n { a[i*(n+1)] = 1.; }
    let h = 2f64.powi(-18);
    a[n] = 256. + 3.*h;
    a[2+3*n] = 256. + h;
    let (x, err, fallback) = invert_f64_ir(n, &a).unwrap();
    assert!(!fallback);
    a[n] = -a[n];
    a[2+3*n] = -a[2+3*n];
    assert_eq!(x, a);
    assert_eq!(err, 0.);
}
