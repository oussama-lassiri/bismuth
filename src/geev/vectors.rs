use super::{abs, add, conj, mul, sub, Schur, Z, ONE, ZERO};

impl Schur {
    pub(super) fn vectors(&self, left: bool) -> Vec<Z> {
        let n = self.n;
        let mut out = vec![ZERO; n * n];
        let mut x = vec![ZERO; n];
        for k in 0..n {
            x.fill(ZERO);
            x[k] = ONE;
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
                // Scale the whole vector before a dangerously large division.
                let cap = abs(denominator) * 1e120;
                let top = abs(sum);
                if top > cap {
                    let scale = cap / top;
                    for v in x.iter_mut().flatten() { *v *= scale; }
                    sum = sum.map(|v| v * scale);
                }
                x[i] = crate::zlu::div(sum, denominator);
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
