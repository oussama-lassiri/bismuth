//! Dense SVD using one-sided Jacobi rotations on a tall matrix or its adjoint.
//! No normal equations are formed or diagonalized.

mod jacobi;
mod vectors;

type Z = [f64; 2];
const ZERO: Z = [0.0, 0.0];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SvdVectors { None, Thin, Full }

/// Singular values in descending order and column-major vector matrices.
/// U has m rows; Vᴴ has n columns. An unrequested matrix is empty.
pub struct Svd<T, R> {
    pub values: Vec<R>,
    pub u: Vec<T>,
    pub vh: Vec<T>,
}

fn conj([re, im]: Z) -> Z { [re, -im] }
fn mul([a, b]: Z, [c, d]: Z) -> Z { [a * c - b * d, a * d + b * c] }

pub(crate) fn norm(x: &[Z]) -> f64 {
    let peak = x.iter().flatten().map(|q| q.abs()).fold(0.0, f64::max);
    if peak == 0.0 { return 0.0 }
    peak * x.iter().flatten().map(|q| (q / peak).powi(2)).sum::<f64>().sqrt()
}

fn count(job: SvdVectors, full: usize, k: usize) -> usize {
    match job { SvdVectors::None => 0, SvdVectors::Thin => k, SvdVectors::Full => full }
}

fn identity(m: usize, n: usize) -> Vec<Z> {
    let mut q = vec![ZERO; m.checked_mul(n).expect("bismuth::svd: output extent overflow")];
    for j in 0..n { q[j * m + j][0] = 1.0; }
    q
}

fn adjoint(a: &[Z], m: usize, n: usize) -> Vec<Z> {
    let mut out = vec![ZERO; a.len()];
    for j in 0..n { for i in 0..m { out[i * n + j] = conj(a[j * m + i]); } }
    out
}

fn solve<T: Copy, R>(m: usize, n: usize, a: &[T], lda: usize, u: SvdVectors, vh: SvdVectors,
                     get: fn(T) -> Z, put: fn(Z) -> T, real: fn(f64) -> R) -> Result<Svd<T, R>, usize> {
    assert!(lda >= m.max(1));
    let (d, k) = (m.max(n), m.min(n));
    let (n_u, n_v) = (count(u, m, k), count(vh, n, k));
    if k == 0 {
        return Ok(Svd { values: Vec::new(), u: identity(m, n_u).into_iter().map(put).collect(),
                        vh: identity(n, n_v).into_iter().map(put).collect() });
    }
    assert!(lda.checked_mul(n - 1).and_then(|v| v.checked_add(m)).is_some_and(|v| v <= a.len()));
    let wide = m < n;
    let (large, small) = if wide { (n_v, n_u) } else { (n_u, n_v) };
    let mut b = vec![ZERO; d * k];
    for j in 0..k { for i in 0..d {
        b[i + j * d] = if wide { conj(get(a[j + i * lda])) } else { get(a[i + j * lda]) };
    }}
    let mut peak: f64 = 0.0;
    for &v in b.iter().flatten() {
        if !v.is_finite() { return Err(1) }
        peak = peak.max(v.abs());
    }
    // Avoid shrinking useful low-magnitude columns unless a norm could overflow.
    let bound = 2.0 * (b.len() as f64).sqrt();
    let scale = if peak != 0.0 && peak < f64::MIN_POSITIVE.sqrt() { peak }
                else if peak > f64::MAX / bound { bound }
                else { 1.0 };
    if scale != 1.0 { for v in b.iter_mut().flatten() { *v /= scale; } }
    let mut right = identity(k, small);
    jacobi::sweep(d, k, &mut b, &mut right)?;
    let lengths: Vec<_> = b.chunks_exact(d).map(norm).collect();
    let mut order: Vec<_> = (0..k).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));
    let values = order.iter().map(|&j| real(lengths[j] * scale)).collect();
    let left = vectors::left(d, large, &b, &lengths, &order);
    let vr = if small == 0 { Vec::new() } else { crate::gather(k * k, order.iter().flat_map(|&j| &right[j * k..][..k]).copied()) };
    let (uc, vc) = if wide { (vr, adjoint(&left, d, large)) } else { (left, adjoint(&vr, k, small)) };
    Ok(Svd { values, u: uc.into_iter().map(put).collect(), vh: vc.into_iter().map(put).collect() })
}

macro_rules! define_svd {
    ($name:ident, $t:ty, $r:ty, $get:expr, $put:expr, $real:expr) => {
        /// Returns a singular value decomposition. On nonconvergence, returns
        /// a positive status without exposing unconverged vectors.
        pub fn $name(m: usize, n: usize, a: &[$t], lda: usize, u: SvdVectors,
                     vh: SvdVectors) -> Result<Svd<$t, $r>, usize> {
            solve(m, n, a, lda, u, vh, $get, $put, $real)
        }
    };
}

define_svd!(sgesvd, f32, f32, |x| [x as f64, 0.0], |x| x[0] as f32, |x| x as f32);
define_svd!(dgesvd, f64, f64, |x| [x, 0.0], |x| x[0], |x| x);
define_svd!(cgesvd, [f32; 2], f32, |x| x.map(f64::from), |x| x.map(|q| q as f32), |x| x as f32);
define_svd!(zgesvd, Z, f64, |x| x, |x| x, |x| x);

#[test]
fn dependent_and_subnormal_columns() {
    let check = |m: usize, n: usize, a: &[f64], rank: usize| {
        let k = m.min(n);
        let s = dgesvd(m, n, a, m, SvdVectors::Thin, SvdVectors::Thin).unwrap_or_else(|_| panic!("{m} x {n}: no convergence"));
        let top = s.values[0];
        assert!(s.values.windows(2).all(|w| w[0] >= w[1]) && s.values[rank - 1] > 1e-6 * top);
        assert!(s.values[rank..].iter().all(|&v| v <= 1e-14 * top), "{:?}", s.values);
        let near = |x: f64, y: f64| assert!((x - y).abs() < 1e-12, "{m} x {n}: {x:e} {y:e}");
        for i in 0..k { for j in 0..k {
            let one = f64::from(u8::from(i == j));
            near((0..m).map(|q| s.u[q + i * m] * s.u[q + j * m]).sum(), one);
            near((0..n).map(|q| s.vh[i + q * k] * s.vh[j + q * k]).sum(), one);
        } }
        for i in 0..m { for j in 0..n {
            near((0..k).map(|q| s.u[i + q * m] * (s.values[q] / top) * s.vh[q + j * k]).sum(), a[i + j * m] / top);
        } }
    };
    let small = [-6., 3., -9., -9., 4., -2., 6., 6., 4., -2., 6., 6., 6., -3., 9., 9.];
    for scale in [1., 1e-150, 1e150, 1e300] { check(4, 4, &small.map(|v| v * scale), 1); }
    let mut seed = 7u64;
    let mut draw = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 11) as f64 / 2f64.powi(52) - 1. };
    for (m, n, own) in [(30, 40, 20), (40, 30, 15), (24, 24, 12), (9, 5, 2)] {
        for scale in [1., 1e300] {
            let mut a: Vec<f64> = (0..m * own).map(|_| draw() * scale).collect();
            for i in m * own..m * n { a.push(a[i % (m * own)]) }
            check(m, n, &a, own);
        }
    }
    for p in [1e-99, 1e-150, 1e-200, 1e-280, 1e-290, 1e-300, 1e-307] { // an exact small value, not a dependent column
        let s = dgesvd(2, 2, &[1., 0., 1., p], 2, SvdVectors::Thin, SvdVectors::Thin).unwrap_or_else(|_| panic!("{p:e}"));
        assert!((s.values[1] / p - 0.5f64.sqrt()).abs() < 1e-15, "{p:e}: {:?}", s.values);
    }
    let s = dgesvd(2, 2, &[1e300, 0., 1e100, 1e-250], 2, SvdVectors::Thin, SvdVectors::Thin).unwrap();
    assert!((s.values[0] / 1e300 - 1.).abs() < 1e-15 && (s.values[1] / 1e-250 - 1.).abs() < 1e-15, "{:?}", s.values);
    // The first two rows are proportional, so the third holds all of the small value.
    let large = 2f64.powi(600);
    let s = dgesvd(3, 2, &[large, 52. * large, 0., 1., 52., 1e-100], 3, SvdVectors::Thin, SvdVectors::Thin).unwrap();
    assert!((s.values[1] / 1e-100 - 1.).abs() < 1e-14, "{:?}", s.values);
    for tiny in [1e-300, 1e-310, 1e-318, 1e-322] {
        let a: Vec<f64> = (0..12 * 9).map(|q| draw() * if q < 12 * 5 { 1. } else { tiny }).collect();
        check(12, 9, &a, 5);
    }
}
