//! Dense SVD using one-sided Jacobi rotations on a tall matrix or its adjoint.
//! No normal equations are formed or diagonalized. A tall matrix is first replaced by the triangle of its QR factorization.

mod jacobi;
mod vectors;

use crate::number::{norm, Number, Z};
use crate::orthogonal::Qr;
use crate::{Diag, Uplo};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SvdVectors { None, Thin, Full }

/// Singular values in descending order and column-major vector matrices.
/// U has m rows; Vᴴ has n columns. An unrequested matrix is empty.
pub struct Svd<T, R> {
    pub values: Vec<R>,
    pub u: Vec<T>,
    pub vh: Vec<T>,
}

fn count(job: SvdVectors, full: usize, k: usize) -> usize {
    match job { SvdVectors::None => 0, SvdVectors::Thin => k, SvdVectors::Full => full }
}

fn identity<W: Number>(m: usize, n: usize) -> Vec<W> {
    let mut q = vec![W::default(); m.checked_mul(n).expect("bismuth::svd: output extent overflow")];
    for j in 0..n { q[j * m + j] = W::ONE }
    q
}

fn adjoint<W: Number>(a: &[W], m: usize, n: usize) -> Vec<W> {
    let mut out = vec![W::default(); a.len()];
    for j in 0..n { for i in 0..m { out[i * n + j] = a[j * m + i].conj(); } }
    out
}

/// Replaces the d x k matrix B = Q R by R and returns Q, unless rotations of B itself could give more correct digits.
/// Both ways make an error in every column that is small next to the length of this column. With all lengths scaled to one, it
/// changes the singular values by a relative error of at most its own size times the norm of R⁻¹, however long the columns were.
/// Rotations also make a small error in every row next to that row, which Q R does not. So R⁻¹ may only be large if
/// the rows are of similar size (then the errors are, too) and no entry is zero or tiny in its column. Of dependent columns R would
/// leave rounding errors, but rotations of B often nothing at all, which keeps the smallest columns next to them correct.
fn reduce<W: Number>(d: usize, k: usize, b: &mut Vec<W>) -> Option<(Qr<W>, Vec<W>)> {
    let lengths: Vec<_> = b.chunks_exact(d).map(norm).collect();
    if lengths.contains(&0.0) { return None }
    let mut qr = Qr { rows: d, cols: k, data: b.clone() };
    for (col, length) in qr.data.chunks_exact_mut(d).zip(&lengths) { for v in col { *v = v.map(|v| v / length) } }
    let tau = qr.factor();
    let mut r = vec![W::default(); k * k];
    for j in 0..k { r[j * k..][..=j].copy_from_slice(&qr.data[j * d..][..=j]) }
    let mut inverse = identity(k, k);
    W::solve(Uplo::Upper, false, Diag::NonUnit, k, &r, k, &mut inverse, k, k);
    let squares: f64 = inverse.iter().map(|v| { let [a, b] = v.pair(); a * a + b * b }).sum();
    if squares.is_nan() || squares > 1e20 { return None }
    if squares > 100.0 * k as f64 {
        let (mut rows, mut least, usual) = (vec![0.0f64; d], 1.0f64, 1.0 / (d as f64).sqrt());
        for (col, length) in b.chunks_exact(d).zip(&lengths) { for (row, v) in rows.iter_mut().zip(col) {
            let size = v.map(|v| v / length).size();
            *row = row.max(size);
            least = least.min(size);
        }}
        if least < 1e-8 * usual || rows.iter().any(|&v| v < 0.1 * usual) { return None }
    }
    for (col, length) in r.chunks_exact_mut(k).zip(&lengths) { for v in col { *v = v.map(|v| v * length) } }
    *b = r;
    Some((qr, tau))
}

/// Q times the columns of `top`, which only have the first k rows, and then `more` of the columns of Q after the first k.
fn expand<W: Number>(q: &Qr<W>, tau: &[W], top: &[W], more: usize) -> Vec<W> {
    let (d, k) = (q.rows, q.cols);
    let own = top.len() / k;
    let count = d.checked_mul(own + more).expect("bismuth::svd: output extent overflow");
    if count == 0 { return Vec::new() }
    let mut out = crate::gather(count, None);
    out.resize(count, W::default());
    // Without entries near the end of the number range, which do not matter next to the others here, Q is applied in blocks.
    for (out, top) in out.chunks_exact_mut(d).zip(top.chunks_exact(k)) {
        for (out, v) in out.iter_mut().zip(top) { *out = v.map(|v| if v.abs() < 1e-290 { 0.0 } else { v }) }
    }
    for j in 0..more { out[(own + j) * d + k + j] = W::ONE }
    q.apply_q(false, false, tau, &mut out, d, own + more);
    out
}

fn solve<T: Copy, W: Number, R>(m: usize, n: usize, a: &[T], lda: usize, u: SvdVectors, vh: SvdVectors,
                     get: fn(T) -> W, put: fn(W) -> T, real: fn(f64) -> R) -> Result<Svd<T, R>, usize> {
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
    let mut b = vec![W::default(); d * k];
    for j in 0..k { for i in 0..d {
        b[i + j * d] = if wide { get(a[j + i * lda]).conj() } else { get(a[i + j * lda]) };
    }}
    let mut peak: f64 = 0.0;
    for v in b.iter().flat_map(|v| v.pair()) {
        if !v.is_finite() { return Err(1) }
        peak = peak.max(v.abs());
    }
    // Avoid shrinking useful low-magnitude columns unless a norm could overflow.
    let bound = 2.0 * (b.len() as f64).sqrt();
    let scale = if peak != 0.0 && peak < f64::MIN_POSITIVE.sqrt() { peak }
                else if peak > f64::MAX / bound { bound }
                else { 1.0 };
    if scale != 1.0 { for v in &mut b { *v = v.map(|v| v / scale) } }
    let mut right = identity(k, small);
    // For small or nearly square matrices the factorization costs as much as it saves.
    let tall = k >= 4 && d >= 64 && 2 * d >= 3 * k;
    let factored = if tall { reduce(d, k, &mut b) } else { None };
    let rows = b.len() / k;
    jacobi::sweep(rows, k, &mut b, &mut right)?;
    let lengths: Vec<_> = b.chunks_exact(rows).map(norm).collect();
    let mut order: Vec<_> = (0..k).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));
    let values = order.iter().map(|&j| real(lengths[j] * scale)).collect();
    let more = if factored.is_some() || d >= 32.max(2 * k) { large.saturating_sub(k) } else { 0 };
    let mut left = vectors::left(rows, large - more, &b, &lengths, &order);
    if let Some((q, tau)) = factored {
        left = expand(&q, &tau, &left, more);
    } else if more != 0 {
        // The reflectors that turn the k vectors into unit vectors turn the other unit vectors into the rest of the basis.
        let mut q = Qr { rows: d, cols: k, data: left.clone() };
        let tau = q.factor();
        left.extend(expand(&q, &tau, &[], more));
    }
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

define_svd!(sgesvd, f32, f32, f64::from, |x| x as f32, |x| x as f32);
define_svd!(dgesvd, f64, f64, |x| x, |x| x, |x| x);
define_svd!(cgesvd, [f32; 2], f32, |x| x.map(f64::from), |x: Z| x.map(|q| q as f32), |x| x as f32);
define_svd!(zgesvd, Z, f64, |x| x, |x: Z| x, |x| x);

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

#[test]
fn full_bases_of_tall_and_wide_matrices() {
    use crate::loops::Scalar;
    let mut seed = 5u64;
    let mut draw = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 11) as f64 / 2f64.powi(52) - 1. };
    for (m, n, kind) in [(300, 40, 0), (40, 300, 0), (90, 60, 0), (100, 7, 1), (7, 100, 1), (150, 70, 2), (100, 9, 3), (64, 4, 4), (40, 1, 0), (1, 40, 4)] {
        let k = m.min(n);
        let mut a: Vec<Z> = (0..m * n).map(|_| [draw(), draw()]).collect();
        for j in 0..n { for i in 0..m {
            let (long, short) = if m > n { (i, j) } else { (j, i) };
            let factor = match kind {
                1 => 10f64.powi(-3 * long as i32),
                2 if short % 3 == 1 => 1e-300,
                3 if short % 4 == 2 => 0.,
                4 => 0.,
                _ => 1.,
            };
            a[i + j * m] = a[i + j * m].map(|v| v * factor);
        } }
        let s = zgesvd(m, n, &a, m, SvdVectors::Full, SvdVectors::Full).unwrap_or_else(|_| panic!("{m} x {n}: no convergence"));
        let near = |x: Z, y: Z| assert!((x[0] - y[0]).hypot(x[1] - y[1]) < 1e-12, "{m} x {n}, {kind}: {x:?} {y:?}");
        let v = adjoint(&s.vh, n, n);
        for (q, d) in [(&s.u, m), (&v, n)] { for (i, x) in q.chunks_exact(d).enumerate() { for (j, y) in q.chunks_exact(d).enumerate() {
            near(crate::number::dot([0.; 2], x, y), [f64::from(u8::from(i == j)), 0.]);
        } } }
        for i in 0..m { for j in 0..n {
            near((0..k).fold([0.; 2], |t, q| t.add(s.u[i + q * m].map(|x| x * s.values[q]).mul(s.vh[q + j * n]))), a[i + j * m]);
        } }
    }
}

#[test]
fn small_values_of_tall_matrices() {
    // Columns of very different length: orthogonal ones, each added to all that follow it.
    let (d, k) = (64, 7);
    let sign = |i: usize, j: usize| if (i & j).count_ones() % 2 == 0 { 1. } else { -1. };
    let a: Vec<f64> = (0..d * k).map(|q| (0..=q / d).map(|j| sign(q % d, j)).sum::<f64>() * 10f64.powi(-40 * (q / d) as i32)).collect();
    let s = dgesvd(d, k, &a, d, SvdVectors::Thin, SvdVectors::Thin).unwrap_or_else(|_| panic!("no convergence"));
    for (j, v) in s.values.iter().enumerate() { assert!((v / (8. * 10f64.powi(-40 * j as i32)) - 1.).abs() < 1e-14, "{:?}", s.values) }
    // Rows of very different length: the first two are proportional, so the third holds all of the smallest value.
    for (large, small) in [(1e20, 1e-20), (1e3, 1e-7), (2f64.powi(600), 1e-100)] {
        let mut a = vec![0.; 80 * 4];
        // The product of the two values is the determinant, and the other one is the length of both columns together.
        let least = small / (1f64 + 1. / large / large).sqrt();
        a[0] = large; a[1] = 52. * large; a[80] = 1.; a[81] = 52.; a[82] = small; a[2 * 80 + 5] = 1.; a[3 * 80 + 70] = 1.;
        for wide in [false, true] {
            let (m, n) = if wide { (4, 80) } else { (80, 4) };
            let s = dgesvd(m, n, &if wide { adjoint(&a, 80, 4) } else { a.clone() }, m, SvdVectors::None, SvdVectors::None).unwrap_or_else(|_| panic!("no convergence"));
            assert!((s.values[3] / least - 1.).abs() < 1e-14, "{large:e} {small:e}: {:?}", s.values);
        }
    }
}
