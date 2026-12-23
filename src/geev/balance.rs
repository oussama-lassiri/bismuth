use super::Z;
use crate::svd::norm;

/// Replaces `H` by `D^-1 H D` with powers of two in `D`, so that each row and its column have similar lengths, and
/// returns `D`. Otherwise the rounding errors of the large entries bury the small eigenvalues (LAPACK's GEBAL).
pub(super) fn balance(n: usize, h: &mut [Z]) -> Vec<f64> {
    let mut d = vec![1.0; n];
    loop {
        let mut done = true;
        for i in 0..n {
            let others = (0..n).filter(|&k| k != i);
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
