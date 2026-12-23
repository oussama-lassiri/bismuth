use super::{Z, ZERO};
use crate::number::norm;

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
            // The whole row and column change, not only the part that is balanced, and must stay in range.
            let peak = |row: bool| (0..n).filter(|&k| k != i).map(|k| h[if row { i + k * n } else { k + i * n }]).map(super::abs).fold(0.0, f64::max);
            let (column, row) = (peak(false), peak(true));
            let up = |f: f64| column * f <= 1e290 && row / f >= 1e-290 && d[i] * f <= 1e290;
            let down = |f: f64| column * f >= 1e-290 && row / f <= 1e290 && d[i] * f >= 1e-290;
            let (mut f, before) = (1.0, c + r);
            while c < 0.5 * r && up(2.0 * f) { (c, r, f) = (2.0 * c, 0.5 * r, 2.0 * f); }
            while r < 0.5 * c && down(0.5 * f) { (c, r, f) = (0.5 * c, 2.0 * r, 0.5 * f); }
            if c + r >= 0.95 * before { continue }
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
    let mut values = e.wr.clone();
    values.sort_by(f64::total_cmp);
    assert!(e.wi == [0.; 3] && (0..3).all(|i| (values[i] - 3. - (i as f64 - 1.) * 3f64.sqrt()).abs() < 1e-14), "{values:?}");
    for (v, w) in e.right.chunks_exact(3).zip(&e.wr) {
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
fn small_values_next_to_huge_ones() {
    let e = super::dgeev(3, &[1e250, 0., 0., 1e200, 1e-195, 0., 3., 0., -1e-300], 3, true, true).unwrap();
    assert!(e.wr == [1e250, 1e-195, -1e-300] && e.wi == [0.; 3], "{:?}", e.wr);
}

#[test]
fn huge_couplings() {
    // Values and residuals of small matrices whose balancing or solution can leave the range of f64.
    let (p, q) = (1e180, 1e-180);
    for (n, a, want) in [(2, vec![2., q, p, 2.], [[1., 0.], [3., 0.], [0.; 2]]), (2, vec![0., -q, p, 0.], [[0., -1.], [0., 1.], [0.; 2]]),
                         (3, vec![2., 0., 0., 1e120, 1., 1e-280, 0., 1e120, 3.], [[1., 0.], [2., 0.], [3., 0.]])] {
        let e = super::dgeev(n, &a, n, true, true).unwrap();
        let mut got: Vec<_> = e.wr.iter().zip(&e.wi).map(|(&re, &im)| [re, im]).collect();
        got.sort_by(|x, y| x[0].total_cmp(&y[0]).then(x[1].total_cmp(&y[1])));
        assert!(got.iter().flatten().zip(want.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-14), "{got:?}");
        for v in e.left.chunks_exact(n).chain(e.right.chunks_exact(n)) { assert!(v.iter().all(|x| x.is_finite()), "{v:?}"); }
        for (j, v) in e.right.chunks_exact(n).enumerate().filter(|_| e.wi[0] == 0.) {
            for i in 0..n {
                let terms: Vec<_> = (0..n).map(|k| a[i + k * n] * v[k]).collect();
                let size = terms.iter().fold((e.wr[j] * v[i]).abs(), |m, t| m.max(t.abs()));
                assert!((terms.iter().sum::<f64>() - e.wr[j] * v[i]).abs() <= 1e-13 * size.max(1e-200), "{j}: {v:?}");
            }
        }
    }
}

#[test]
fn small_blocks_and_far_entries() {
    // An isolated 1 beside s D^-1 M D with the M of the first test, for tiny s, and [2, p; q, 2] with p q = 1.
    let m = [2., 1., 0., 1., 3., 1., 0., 1., 4.];
    for (s, d) in [(1e-150, 1e60), (1e-210, 1e60), (1e-210, 1e-60), (1e-240, 1e30), (1e200, 1e40)] {
        let mut a = vec![0.; 16];
        a[0] = 1.;
        for q in 0..9 { a[5 + q % 3 + q / 3 * 4] = m[q] * s * f64::powi(d, q as i32 / 3 - q as i32 % 3); }
        let e = super::dgeev(4, &a, 4, true, true).unwrap();
        let mut values: Vec<_> = e.wr.iter().filter(|&&v| v != 1.).map(|v| v / s).collect();
        values.sort_by(f64::total_cmp);
        assert!(e.wi == [0.; 4] && (0..3).all(|i| (values[i] - 3. - (i as f64 - 1.) * 3f64.sqrt()).abs() < 1e-13), "{s:e} {d:e}: {values:?}");
    }
    for p in [1e180, 1e220, 1e225, 1e250, 1e300, 1e307] {
        let mut values = super::dgeev(2, &[2., 1. / p, p, 2.], 2, true, true).unwrap().wr;
        values.sort_by(f64::total_cmp);
        assert!((values[0] - 1.).abs().max((values[1] - 3.).abs()) < 1e-8 * f64::max(1e-6, p / 1e307), "{p:e}: {values:?}");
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
