use super::{abs, add, conj, mul, sub, Schur, Z, ZERO};

impl Schur {
    pub(super) fn vectors(&self, left: bool) -> Vec<Z> {
        let n = self.n;
        let mut out = vec![ZERO; n * n];
        let mut x = vec![ZERO; n];
        // No entry of x becomes larger, so that no product with an entry of H can overflow.
        let peak = self.h.iter().flatten().fold(0.0, |m: f64, v| m.max(v.abs()));
        let high = f64::min(1e120, 1e300 / peak);
        for k in 0..n {
            x.fill(ZERO);
            x[k] = [high.min(1.0), 0.0];
            let lambda = self.at(k, k);
            let tiny = (abs(lambda) * f64::EPSILON).max(f64::MIN_POSITIVE);
            let steps = if left { n - k - 1 } else { k };
            for step in 0..steps {
                let i = if left { k + 1 + step } else { k - 1 - step };
                let range = if left { k..i } else { i + 1..k + 1 };
                let mut sum = ZERO;
                for j in range {
                    let a = if left { conj(self.at(j, i)) } else { self.at(i, j) };
                    sum = sub(sum, mul(a, x[j]));
                }
                let mut denominator = sub(self.at(i, i), lambda);
                if left { denominator = conj(denominator); }
                if abs(denominator) < tiny { denominator = [tiny, 0.0]; }
                let (top, size) = (abs(sum), abs(denominator));
                x[i] = if top > size * high {
                    // The quotient would be too large: it becomes `high`, and the others shrink with it, if need be to 0.
                    let scale = size * high / top;
                    for v in x.iter_mut().flatten() { *v *= scale; }
                    crate::zlu::div(sum.map(|v| v / top), denominator.map(|v| v / size)).map(|v| v * high)
                } else { crate::zlu::div(sum, denominator) };
            }
            let col = &mut out[k * n..][..n];
            let used = if left { k..n } else { 0..k + 1 }; // the other entries of x are zero
            for (j, &v) in used.clone().zip(&x[used]) {
                for (i, dst) in col.iter_mut().enumerate() {
                    *dst = add(*dst, mul(self.q[i + j * n], v));
                }
            }
            // Undo the balancing. The first division keeps the largest scales from overflowing.
            let peak = col.iter().map(|&v| abs(v)).fold(0.0, f64::max);
            for ((&v, &d), &row) in col.iter().zip(&self.d).zip(&self.order) {
                x[row] = v.map(|v| if left { v / peak / d } else { v / peak * d });
            }
            col.copy_from_slice(&x);
            let pivot = (0..n).max_by(|&i, &j| abs(col[i]).total_cmp(&abs(col[j]))).unwrap();
            let peak = abs(col[pivot]);
            for v in col.iter_mut().flatten() { *v /= peak; }
            let norm = col.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
            let phase = conj(col[pivot]).map(|v| v / norm);
            for v in col.iter_mut() { *v = mul(*v, phase); }
            col[pivot][1] = 0.0;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::geev::{dgeev, sgeev, zgeev, RealEigen};

    /// Every vector has length 1 and a residual of a few units in the last place of its largest term, row by row.
    fn check(name: &str, n: usize, a: &[f64], e: &RealEigen<f64>) {
        for (v, left) in [(&e.right, false), (&e.left, true)] {
            for j in 0..n {
                let pair = if e.wi[j] == 0. { None } else { Some(if e.wi[j] > 0. { (j, j + 1, 1.) } else { (j - 1, j, -1.) }) };
                let x: Vec<[f64; 2]> = (0..n).map(|i| match pair { None => [v[i + j * n], 0.], Some((p, q, s)) => [v[i + p * n], s * v[i + q * n]] }).collect();
                let size = x.iter().flatten().map(|v| v * v).sum::<f64>();
                assert!((size - 1.).abs() < 1e-13, "{name}, left {left}, value {j}: {x:?}");
                let im = if left { -e.wi[j] } else { e.wi[j] };
                for i in 0..n {
                    let own = [e.wr[j] * x[i][0] - im * x[i][1], e.wr[j] * x[i][1] + im * x[i][0]];
                    for part in 0..2 {
                        let terms = (0..n).map(|k| if left { a[k + i * n] } else { a[i + k * n] } * x[k][part]);
                        let (sum, most) = terms.fold((-own[part], (e.wr[j] * x[i][0]).abs().max((im * x[i][1]).abs())), |(s, m), t| (s + t, m.max(t.abs())));
                        // Where nothing but tiny products meet, the whole matrix sets the scale.
                        let most = most.max(a.iter().enumerate().filter(|(q, _)| if left { q / n == i } else { q % n == i }).fold(0.0, |m: f64, (_, v)| m.max(v.abs())) * 1e-3);
                        // Entries behind the first have the error of the largest of them, and below the smallest number they are
                        // 0. A huge value makes both visible.
                        let behind = x.iter().skip(1).flatten().fold(0.0, |m: f64, v| m.max(v.abs()));
                        let lost = e.wr[j].hypot(im) * (1e-14 * behind).max(f64::from_bits(1));
                        assert!(sum.abs() <= 1e-12 * most + lost, "{name}, left {left}, value {j}, row {i}: {sum:e} of {most:e}, {x:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn chains_with_huge_couplings_have_vectors() {
        // Columns one after the other; the last ones are the transposes.
        let up = |d: [f64; 3], c: f64| vec![d[0], 0., 0., c, d[1], 0., 0., c, d[2]];
        let down = |d: [f64; 3], c: f64| vec![d[0], c, 0., 0., d[1], c, 0., 0., d[2]];
        for (d, c) in [([0.; 3], 1e17), ([0., 1e-300, 2e-300], 1e25), ([0.; 3], 1e200), ([0.; 3], 1e305), ([1., 1., 1.], 1e300), ([0.; 3], f64::MAX)] {
            for a in [up(d, c), down(d, c)] {
                let e = dgeev(3, &a, 3, true, true).unwrap();
                check(&format!("{d:?} {c:e}"), 3, &a, &e);
                let z = zgeev(3, &a.iter().map(|&v| [0., v]).collect::<Vec<_>>(), 3, true, true).unwrap();
                assert!(z.left.iter().chain(&z.right).flatten().all(|v| v.is_finite()));
            }
        }
        let e = sgeev(3, &up([0.; 3], 1e17).iter().map(|&v| v as f32).collect::<Vec<_>>(), 3, true, true).unwrap();
        assert!(e.right.chunks(3).all(|v| v == [1., 0., 0.]) && e.left.chunks(3).all(|v| v == [0., 0., 1.]), "{:?} {:?}", e.right, e.left);
    }

    #[test]
    fn small_blocks_next_to_huge_values_keep_values_and_vectors() {
        // Columns of the small block, its values, and the entries that couple it to the huge value.
        let s = 1e-200;
        for (block, want) in [([s, s, s, s], [[0., 0.], [2. * s, 0.]]), ([0., -s, s, 0.], [[0., -s], [0., s]]), ([s, 0., s, 2. * s], [[s, 0.], [2. * s, 0.]]), ([1., 1., 1., 3.], [[2. - 2f64.sqrt(), 0.], [2. + 2f64.sqrt(), 0.]])] {
            for huge in [1e250, 1e305, 1e308] { for (above, beside) in [(0., 0.), (1e200, 0.), (0., 1e200), (1e-190, 0.)] {
                let a = [huge, beside, 0., above, block[0], block[1], 0., block[2], block[3]];
                let e = dgeev(3, &a, 3, true, true).unwrap();
                let mut got: Vec<[f64; 2]> = e.wr.iter().zip(&e.wi).map(|(&re, &im)| [re, im]).filter(|v| v[0] != huge).collect();
                got.sort_by(|x, y| x[0].total_cmp(&y[0]).then(x[1].total_cmp(&y[1])));
                let size = want.iter().flatten().fold(0.0, |m: f64, v| m.max(v.abs()));
                assert!(got.len() == 2 && got.iter().flatten().zip(want.iter().flatten()).all(|(x, y)| (x - y).abs() <= 1e-13 * size), "{huge:e} {above:e} {beside:e}: {got:?}");
                check(&format!("{block:?} {huge:e} {above:e} {beside:e}"), 3, &a, &e);
            } }
        }
    }
}
