use super::{Z, ZERO};
use crate::svd::norm;

/// Moves eigenvalues that can be read off to the ends: rows without other entries last, such columns first.
/// Returns the original position of each row and the range that is left.
pub(super) fn isolate(n: usize, h: &mut [Z]) -> (Vec<usize>, std::ops::Range<usize>) {
    let (mut order, mut lo, mut hi) = ((0..n).collect::<Vec<_>>(), 0, n);
    loop {
        let alone = |i: usize, row: bool| (lo..hi).all(|k| k == i || h[if row { i + k * n } else { k + i * n }] == ZERO);
        let (from, to) = if let Some(i) = (lo..hi).rev().find(|&i| alone(i, true)) { hi -= 1; (i, hi) }
            else if let Some(i) = (lo..hi).find(|&i| alone(i, false)) { lo += 1; (i, lo - 1) }
            else { return (order, lo..hi) };
        order.swap(from, to);
        for k in 0..n { h.swap(from + k * n, to + k * n); }
        for k in 0..n { h.swap(k + from * n, k + to * n); }
    }
}

/// Replaces `H` by `D^-1 H D` with powers of two in `D`, so that each row and its column have similar lengths, and
/// returns `D`. Otherwise the rounding errors of the large entries bury the small eigenvalues (LAPACK's GEBAL).
pub(super) fn balance(n: usize, h: &mut [Z], part: std::ops::Range<usize>) -> Vec<f64> {
    let mut d = vec![1.0; n];
    loop {
        let mut done = true;
        for i in part.clone() {
            let others = part.clone().filter(|&k| k != i);
            let mut c = norm(&others.clone().map(|k| h[k + i * n]).collect::<Vec<_>>());
            let mut r = norm(&others.map(|k| h[i + k * n]).collect::<Vec<_>>());
            if c == 0.0 || r == 0.0 { continue }
            let (mut f, before) = (1.0, c + r);
            while c < 0.5 * r { (c, r, f) = (2.0 * c, 0.5 * r, 2.0 * f); }
            while r < 0.5 * c { (c, r, f) = (0.5 * c, 2.0 * r, 0.5 * f); }
            if c + r >= 0.95 * before || !(1e-290..=1e290).contains(&(d[i] * f)) { continue }
            done = false;
            d[i] *= f;
            for k in (0..n).filter(|&k| k != i) {
                h[k + i * n] = h[k + i * n].map(|v| v * f);
                h[i + k * n] = h[i + k * n].map(|v| v / f);
            }
        }
        if done { return d }
    }
}

#[test]
fn unknowns_in_different_units() {
    // D M D^-1 has the eigenvalues of M: 3 - sqrt(3), 3 and 3 + sqrt(3).
    let (m, d) = ([2., 1., 0., 1., 3., 1., 0., 1., 4.], [1., 1e8, 1e16]);
    let a: Vec<f64> = (0..9).map(|q| m[q] * d[q % 3] / d[q / 3]).collect();
    let e = super::dgeev(3, &a, 3, false, true).unwrap();
    for (v, w) in e.right.chunks_exact(3).zip(&e.wr) {
        assert!([0., 3f64.sqrt(), -3f64.sqrt()].iter().any(|x| (w - 3. - x).abs() < 1e-14), "{w}");
        for i in 0..3 { // small in every row, also in those of the small unknowns
            let terms = [0, 1, 2].map(|k| a[i + 3 * k] * v[k]);
            assert!((terms.iter().sum::<f64>() - w * v[i]).abs() < 1e-13 * terms.iter().map(|t| t.abs()).sum::<f64>());
        }
    }
}

#[test]
fn entries_far_apart() {
    for (p, q) in [(1e160, 1e-160), (1e200, 1e-200), (1e300, 1e-100), (1e-160, 1e160), (1e-300, 1e-8)] {
        let e = super::dgeev(2, &[0., q, p, 0.], 2, false, false).unwrap();
        let want = f64::sqrt(p) * f64::sqrt(q);
        assert!(e.wr.iter().all(|v| (v.abs() / want - 1.).abs() < 1e-14) && e.wr[0] * e.wr[1] < 0., "{p:e} {q:e}: {:?}", e.wr);
    }
}

#[test]
fn isolated_values_are_exact() {
    // A triangular matrix with huge couplings, its rows and columns in another order.
    let (n, order) = (6, [3, 0, 5, 1, 4, 2]);
    let t = |i: usize, j: usize| if i == j { i as f64 + 1. } else if i < j { 10f64.powi((7 * i + 5 * j) as i32 % 30) } else { 0. };
    let a: Vec<f64> = (0..n * n).map(|q| t(order[q % n], order[q / n])).collect();
    let mut values = super::dgeev(n, &a, n, true, true).unwrap().wr;
    values.sort_by(f64::total_cmp);
    assert_eq!(values, [1., 2., 3., 4., 5., 6.]);
}
