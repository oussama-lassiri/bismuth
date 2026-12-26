//! Dense SVD using one-sided Jacobi rotations on a tall matrix or its adjoint.
//! No normal equations are formed or diagonalized. A tall matrix is first replaced by the triangle of its QR factorization.

mod jacobi;
mod vectors;

use crate::number::{axpy, dot, norm, Number, Z};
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

/// The values in descending order, `large` left vectors with a length of `d`, and the k right vectors, if `small` is not zero.
type Parts<W> = (Vec<f64>, Vec<W>, Vec<W>);

/// Rotations of the columns of B itself, which has `d` rows.
fn rotated<W: Number>(d: usize, k: usize, mut b: Vec<W>, large: usize, small: usize) -> Result<Parts<W>, usize> {
    let mut right = identity(k, small);
    jacobi::sweep(d, k, &mut b, &mut right)?;
    let lengths: Vec<_> = b.chunks_exact(d).map(norm).collect();
    let mut order: Vec<_> = (0..k).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));
    let left = vectors::left(d, large, &b, &lengths, &order);
    let vr = if small == 0 { Vec::new() } else { crate::gather(k * k, order.iter().flat_map(|&j| &right[j * k..][..k]).copied()) };
    Ok((order.iter().map(|&j| lengths[j]).collect(), left, vr))
}

/// The same from B = Q R and rotations of R, which is faster, or nothing where it could cost digits or does not pass its checks.
/// Both ways make an error in every column that is small next to the length of this column. With all lengths scaled to one, it
/// changes the singular values by a relative error of at most its own size times the norm of R⁻¹, however long the columns were.
/// So this way is only taken for a small norm. With a larger one both are less exact, but not in the same values.
fn factored<W: Number>(d: usize, k: usize, b: &[W], large: usize, small: usize) -> Option<Parts<W>> {
    let lengths: Vec<_> = b.chunks_exact(d).map(norm).collect();
    if lengths.contains(&0.0) { return None }
    let mut qr = Qr { rows: d, cols: k, data: b.to_vec(), t: Vec::new() };
    for (col, length) in qr.data.chunks_exact_mut(d).zip(&lengths) { for v in col { *v = v.map(|v| v / length) } }
    let x = direction(k);
    let before = norm(&times(d, &qr.data, &x));
    let tau = qr.factor();
    let mut r = vec![W::default(); k * k];
    for j in 0..k { r[j * k..][..=j].copy_from_slice(&qr.data[j * d..][..=j]) }
    let mut inverse = identity(k, k);
    W::solve(Uplo::Upper, false, Diag::NonUnit, k, &r, k, &mut inverse, k, k);
    let squares: f64 = inverse.iter().map(|v| { let [a, b] = v.pair(); a * a + b * b }).sum();
    // Written so that infinities and NaN, from a zero on the diagonal, do not pass either.
    if !(squares <= 100.0 * k.max(100) as f64 && (norm(&times(k, &r, &x)) - before).abs() <= slack(d)) { return None }
    let volume: f64 = r.iter().step_by(k + 1).zip(&lengths).map(|(v, length)| v.size().ln() + length.ln()).sum();
    for (col, length) in r.chunks_exact_mut(k).zip(&lengths) { for v in col { *v = v.map(|v| v * length) } }
    let (values, top, right) = rotated(k, k, r, large.min(k), small).ok()?;
    let left = expand(&qr, &tau, &top, large.saturating_sub(k));
    let same_volume = (values.iter().map(|v| v.ln()).sum::<f64>() - volume).abs() <= slack(d);
    if same_volume && agrees(d, b, norm(&lengths), &values, &left, &right) { Some((values, left, right)) } else { None }
}

/// What rounding may change in the checks of results that are of size one: much less than a fault, much more than usual.
fn slack(d: usize) -> f64 { 1e-13 * (d + 100) as f64 }

/// A vector of length one with entries that no matrix is made for.
fn direction<W: Number>(n: usize) -> Vec<W> {
    let mut seed = 1u64;
    let mut draw = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 11) as f64 / 2f64.powi(52) - 1.0 };
    let mut x: Vec<_> = (0..n).map(|_| W::new([draw(), draw()])).collect();
    let length = norm(&x);
    for v in &mut x { *v = v.map(|v| v / length) }
    x
}

/// A x, where A has `d` rows.
fn times<W: Number>(d: usize, a: &[W], x: &[W]) -> Vec<W> {
    let mut y = vec![W::default(); d];
    for (col, &x) in a.chunks_exact(d).zip(x) { axpy(x, col, &mut y) }
    y
}

/// Whether the columns of Q, if there are any, keep the length of a vector, as orthonormal ones do.
fn keeps_length<W: Number>(d: usize, q: &[W]) -> bool {
    q.is_empty() || (norm(&times(d, q, &direction(q.len() / d))) - 1.0).abs() <= slack(d)
}

/// Checks the parts of B in one direction, so that a fault costs time and not a wrong answer. `total` is the length of all of B.
fn agrees<W: Number>(d: usize, b: &[W], total: f64, values: &[f64], left: &[W], right: &[W]) -> bool {
    let (k, near) = (values.len(), |a: f64, b: f64| (a / total - b / total).abs() <= slack(d));
    let stretched = |x: &[W]| -> Vec<W> { x.iter().zip(values).map(|(x, s)| x.map(|x| x * s)).collect() };
    if !near(norm(values), total) || !keeps_length(k, right) { return false }
    if left.is_empty() {
        let x = direction(k);
        return right.is_empty() || near(norm(&times(d, b, &times(k, right, &x))), norm(&stretched(&x)));
    }
    // Bᴴ U x = V S x, or only the lengths of both sides without V.
    let x = direction(left.len() / d);
    let y = times(d, left, &x);
    let (mut z, x) = (b.chunks_exact(d).map(|col| dot(W::default(), col, &y)).collect::<Vec<_>>(), stretched(&x));
    let same = if right.is_empty() { near(norm(&z), norm(&x)) } else {
        for (z, t) in z.iter_mut().zip(times(k, right, &x)) { *z = z.add(t.neg()) }
        near(norm(&z), 0.0)
    };
    same && (norm(&y) - 1.0).abs() <= slack(d)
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
    // For small or nearly square matrices the factorization costs as much as it saves.
    let tall = k >= 4 && d >= 64 && 2 * d >= 3 * k;
    let (values, left, vr) = match if tall { factored(d, k, &b, large, small) } else { None } {
        Some(parts) => parts,
        None => {
            let more = if d >= 32.max(2 * k) { large.saturating_sub(k) } else { 0 };
            let (values, mut left, vr) = rotated(d, k, b, large - more, small)?;
            if more != 0 {
                // The reflectors that turn the k vectors into unit vectors turn the other unit vectors into the rest of the basis.
                let mut q = Qr { rows: d, cols: k, data: left.clone(), t: Vec::new() };
                let tau = q.factor();
                left.extend(expand(&q, &tau, &[], more));
                if !keeps_length(d, &left) { left = vectors::left(d, large, &left[..d * k], &vec![1.0; k], &(0..k).collect::<Vec<_>>()) }
            }
            (values, left, vr)
        }
    };
    let values = values.iter().map(|v| real(v * scale)).collect();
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

/// Tall matrices with nearly dependent columns: some are the one before with a little noise. Then also with columns of very
/// different length (1) and with rows of different length (2).
#[cfg(test)]
fn nearly_dependent(kind: i32, d: usize, k: usize, seed: &mut u64) -> Vec<f64> {
    let mut draw = || { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*seed >> 11) as f64 / 2f64.powi(53) };
    let mut a: Vec<f64> = (0..d * k).map(|_| draw() - draw()).collect();
    for j in 1..k { if draw() < 0.5 {
        let noise = 10f64.powf(-3. * draw());
        for i in 0..d { a[i + j * d] = a[i + (j - 1) * d] + noise * a[i + j * d] }
    } }
    let cols: Vec<_> = (0..k).map(|_| if kind == 1 { 10f64.powf(-40. * draw()) } else { 1. }).collect();
    let rows: Vec<_> = (0..d).map(|_| if kind == 2 { 10f64.powf(-3. * draw()) } else { 1. }).collect();
    for j in 0..k { for i in 0..d { a[i + j * d] *= cols[j] * rows[i] } }
    a
}

#[test]
fn nearly_dependent_columns_keep_their_small_values() {
    let (mut seed, mut fast) = (11, 0);
    for round in 0..600 {
        let (kind, d, k) = (round % 3, 64 + round as usize % 70, 4 + round as usize % 9);
        let b = nearly_dependent(kind, d, k, &mut seed);
        let old = rotated(d, k, b.clone(), 0, 0).unwrap().0;
        if let Some((new, _, _)) = factored(d, k, &b, 0, 0) {
            fast += 1;
            for (x, y) in new.iter().zip(&old) { assert!((x / y - 1.).abs() < 5e-14, "{kind}, {d} x {k}: {new:?} {old:?}") }
        }
    }
    assert!(fast > 60 && fast < 540, "{fast}");
}

#[test]
fn a_fault_after_the_factorization_is_found() {
    let (d, k, mut seed) = (90, 6, 3);
    let b: Vec<Z> = nearly_dependent(0, 2 * d, k, &mut seed).chunks_exact(2).enumerate().map(|(q, v)| [v[0] + f64::from(u8::from(q % (d + 1) == 0)), v[1]]).collect();
    let total = norm(&b);
    let (values, left, right) = rotated(d, k, b.clone(), d, k).unwrap();
    assert!(agrees(d, &b, total, &values, &left, &right) && agrees(d, &b, total, &values, &[], &[]));
    assert!(agrees(d, &b, total, &values, &left[..d * k], &[]) && agrees(d, &b, total, &values, &[], &right));
    // Vectors in the wrong order are still orthonormal, and a missing one at the end of the basis has nothing to do with B.
    let (mut swapped, mut missing) = (left.clone(), left.clone());
    for i in 0..d { swapped.swap(i, d + i) }
    missing[d * (d - 1)..].fill([0.; 2]);
    for wrong in [swapped, missing] { assert!(!agrees(d, &b, total, &values, &wrong, &right) && !agrees(d, &b, total, &values, &wrong, &[])) }
    for wrong in [1e-6, f64::NAN] {
        for q in [0, k - 1] {
            let mut values = values.clone();
            values[q] += wrong * total;
            assert!(!agrees(d, &b, total, &values, &left, &right) && !agrees(d, &b, total, &values, &left, &[]) && !agrees(d, &b, total, &values, &[], &right));
        }
        for q in [0, d * k - 1, d * d - 1] {
            let mut left = left.clone();
            left[q][1] += wrong;
            assert!(!agrees(d, &b, total, &values, &left, &right) && !agrees(d, &b, total, &values, &left, &[]));
        }
        let mut right = right.clone();
        right[1][0] += wrong;
        assert!(!agrees(d, &b, total, &values, &left, &right) && !agrees(d, &b, total, &values, &[], &right));
    }
}
