//! Short-memory GCR on eight independent coarse systems. Only these
//! approximate corrections use the relaxed tolerance, never the outer test.
use super::*;

fn products(a: &[Batch], b: &[Batch]) -> (Coeff, [f64; 8]) {
    let total = Mutex::new(([[0.; 8]; 2], [0.; 8]));
    parallel(a.chunks(512).zip(b.chunks(512)), |(a, b)| {
        let mut sum = [[0.; 8]; 2];
        let mut norm = [0.; 8];
        for (u, v) in a.iter().zip(b) {
            for l in 0..8 {
                let (x, y) = (u[0][l] as f64, u[1][l] as f64);
                let (r, s) = (v[0][l] as f64, v[1][l] as f64);
                sum[0][l] += x * r + y * s;
                sum[1][l] += x * s - y * r;
                norm[l] += x * x + y * y;
            }
        }
        let mut g = total.lock().unwrap();
        for l in 0..8 {
            g.0[0][l] += sum[0][l];
            g.0[1][l] += sum[1][l];
            g.1[l] += norm[l];
        }
    });
    total.into_inner().unwrap()
}

fn update(y: &mut [Batch], x: &[Batch], coeff: Coeff, sign: f32) {
    let u = coeff[0].map(|a| sign * a as f32);
    let v = coeff[1].map(|a| sign * a as f32);
    parallel(y.chunks_mut(512).zip(x.chunks(512)), |(dst, src)| {
        for (a, b) in dst.iter_mut().zip(src) {
            for l in 0..8 {
                a[0][l] += u[l] * b[0][l] - v[l] * b[1][l];
                a[1][l] += v[l] * b[0][l] + u[l] * b[1][l];
            }
        }
    });
}

impl Grid {
    pub(super) fn solve(&self, mut r: Vec<Batch>) -> (Vec<Batch>, usize) {
        let mut x = vec![EMPTY; r.len()];
        let mut d = x.clone();
        let mut y = x.clone();
        let mut old_d = x.clone();
        let mut old_y = x.clone();
        let mut prev = [0.; 8];
        let mut left = products(&r, &r).1;
        let goal = left.map(|a| a * 0.02_f64.powi(2));
        let mut steps = 0;
        while steps < 16 && (0..8).any(|l| left[l] > goal[l]) {
            d.copy_from_slice(&r);
            self.apply(&d, &mut y);
            if steps != 0 {
                let mut h = products(&old_y, &y).0;
                for row in &mut h {
                    for l in 0..8 {
                        row[l] = if prev[l] > 1e-40 && left[l] > goal[l] {
                            row[l] / prev[l]
                        } else {
                            0.
                        };
                    }
                }
                update(&mut d, &old_d, h, -1.);
                update(&mut y, &old_y, h, -1.);
            }
            let (mut h, den) = products(&y, &r);
            for l in 0..8 {
                if left[l] > goal[l] && den[l] > 1e-40 {
                    // Estimated remaining squared norm is only a work budget.
                    left[l] -= (h[0][l] * h[0][l] + h[1][l] * h[1][l]) / den[l];
                    h[0][l] /= den[l];
                    h[1][l] /= den[l];
                } else {
                    left[l] = 0.;
                    h[0][l] = 0.;
                    h[1][l] = 0.;
                }
            }
            update(&mut x, &d, h, 1.);
            update(&mut r, &y, h, -1.);
            std::mem::swap(&mut d, &mut old_d);
            std::mem::swap(&mut y, &mut old_y);
            prev = den;
            steps += 1;
        }
        (x, steps)
    }
}
