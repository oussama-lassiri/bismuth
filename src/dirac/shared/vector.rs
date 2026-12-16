use super::{parallel, Coeff, Site, ZERO};
use std::sync::Mutex;

pub(super) fn dot(a: &[Site], b: &[Site]) -> Coeff {
    let mut res = [[0.; 8]; 2];
    for (x, y) in a.iter().zip(b) {
        for c in (0..24).step_by(2) {
            for l in 0..8 {
                let (ar, ai) = (x[c][l] as f64, x[c + 1][l] as f64);
                let (br, bi) = (y[c][l] as f64, y[c + 1][l] as f64);
                res[0][l] += ar * br + ai * bi;
                res[1][l] += ar * bi - ai * br;
            }
        }
    }
    res
}
pub(super) fn add(y: &mut [Site], x: &[Site], a: Coeff, sign: f32) {
    let u = a[0].map(|v| sign * v as f32);
    let v = a[1].map(|v| sign * v as f32);
    for (dst, src) in y.iter_mut().zip(x) {
        for c in (0..24).step_by(2) {
            for l in 0..8 {
                dst[c][l] += u[l] * src[c][l] - v[l] * src[c + 1][l];
                dst[c + 1][l] += v[l] * src[c][l] + u[l] * src[c + 1][l];
            }
        }
    }
}
pub(super) fn sub(x: &Site, y: &Site) -> Site {
    let mut z = ZERO;
    for c in 0..24 {
        for l in 0..8 {
            z[c][l] = x[c][l] - y[c][l];
        }
    }
    z
}
pub(super) fn norm(x: &[Site]) -> [f64; 8] {
    gram(x, x, false).diag()[0].map(f64::sqrt)
}
use crate::dirac::{cadd, cconj, cmul, csub, C64};
#[derive(Clone, Copy)]
pub(super) struct Mat([[C64; 8]; 8]);
impl Mat {
    pub(super) fn zero() -> Self {
        Self([[[0.; 2]; 8]; 8])
    }
    // T whitens A* A on the resolved subspace. Apply T T* to the
    // small right-hand side instead of transforming whole lattice fields.
    pub(super) fn least_squares(&self, rhs: &Mat) -> Mat {
        let mut tmp = Mat::zero();
        let mut out = Mat::zero();
        for j in 0..8 {
            let group = j / 4 * 4..j / 4 * 4 + 4;
            for k in group.clone() {
                for i in group.clone() {
                    let u = cmul(cconj(self.0[i][k]), rhs.0[i][j]);
                    tmp.0[k][j] = cadd(tmp.0[k][j], u);
                }
            }
            for i in group.clone() {
                for k in group.clone() {
                    let v = cmul(self.0[i][k], tmp.0[k][j]);
                    out.0[i][j] = cadd(out.0[i][j], v);
                }
            }
        }
        out
    }

    pub(super) fn useful(&self, rhs: &Mat) -> bool {
        // Inputs to the history projection have unit norm or are zero.
        // Predicted squared error reduction is Re((A*r)* coeff).
        (0..8).any(|j| {
            let gain: f64 = (0..8)
                .map(|i| cmul(cconj(rhs.0[i][j]), self.0[i][j])[0])
                .sum();
            gain.is_finite() && gain >= 0.01
        })
    }

    fn diag(&self) -> Coeff {
        std::array::from_fn(|c| std::array::from_fn(|l| self.0[l][l][c]))
    }
    // Pivoted Gram-Schmidt on each 4x4 complex Gram matrix. Reject directions
    // whose squared length is tiny compared with the largest original pivot.
    pub(super) fn whitening(self, shared: bool) -> (Self, usize) {
        let size = if shared { 4 } else { 1 };
        let mut t = Mat::zero();
        let mut rank = 0;
        for start in (0..8).step_by(size) {
            let span = start..start + size;
            let peak = span.clone().map(|j| self.0[j][j][0]).fold(0., f64::max);
            let mut candidates = Mat::zero();
            for j in span.clone() {
                candidates.0[j][j][0] = 1.;
            }
            let product = |a: &Self, i: usize, b: &Self, j: usize| {
                let mut s = [0.; 2];
                for u in span.clone() {
                    for v in span.clone() {
                        let vj = cmul(self.0[u][v], b.0[v][j]);
                        s = cadd(s, cmul(cconj(a.0[u][i]), vj));
                    }
                }
                s
            };
            for k in span.clone() {
                let mut best = 0.;
                let mut pivot = k;
                for j in span.clone() {
                    let q = product(&candidates, j, &candidates, j)[0];
                    if q > best {
                        best = q;
                        pivot = j;
                    }
                }
                if !best.is_finite() || best <= (1e-10 * peak).max(1e-60) {
                    break;
                }
                rank += 1;
                for i in span.clone() {
                    t.0[i][k] = candidates.0[i][pivot].map(|v| v / best.sqrt());
                    candidates.0[i][pivot] = [0.; 2];
                }
                for j in span.clone() {
                    let a = product(&t, k, &candidates, j);
                    for i in span.clone() {
                        candidates.0[i][j] = csub(candidates.0[i][j], cmul(t.0[i][k], a));
                    }
                }
            }
        }
        (t, rank)
    }
}
pub(super) fn gram(a: &[Site], b: &[Site], shared: bool) -> Mat {
    let result = Mutex::new(Mat::zero());
    parallel(a.chunks(256).zip(b.chunks(256)), |(a, b)| {
        let mut m = Mat::zero();
        if shared {
            for (x, y) in a.iter().zip(b) {
                for k in (0..24).step_by(2) {
                    for i in 0..8 {
                        let start = i / 4 * 4;
                        let xr = x[k][i] as f64;
                        let xi = x[k + 1][i] as f64;
                        for j in start..start + 4 {
                            let yr = y[k][j] as f64;
                            let yi = y[k + 1][j] as f64;
                            m.0[i][j][0] += xr * yr + xi * yi;
                            m.0[i][j][1] += xr * yi - xi * yr;
                        }
                    }
                }
            }
        } else {
            let d = dot(a, b);
            for j in 0..8 {
                m.0[j][j] = [d[0][j], d[1][j]];
            }
        }
        let mut total = result.lock().unwrap();
        for i in 0..8 {
            for j in 0..8 {
                total.0[i][j] = cadd(total.0[i][j], m.0[i][j]);
            }
        }
    });
    result.into_inner().unwrap()
}

fn mix(y: &mut [Site], x: &[Site], a: &Mat, sign: f32) {
    for (dst, src) in y.iter_mut().zip(x) {
        for c in (0..24).step_by(2) {
            for i in 0..8 {
                let (xr, xi) = (sign * src[c][i], sign * src[c + 1][i]);
                let start = i / 4 * 4;
                for j in start..start + 4 {
                    let [u, v] = a.0[i][j].map(|v| v as f32);
                    dst[c][j] += u * xr - v * xi;
                    dst[c + 1][j] += v * xr + u * xi;
                }
            }
        }
    }
}
pub(super) fn axpy(dst: &mut [Site], src: &[Site], a: Mat, sign: f32, shared: bool) {
    let diag = a.diag();
    parallel(dst.chunks_mut(256).zip(src.chunks(256)), |(y, x)| {
        if shared {
            mix(y, x, &a, sign);
        } else {
            add(y, x, diag, sign);
        }
    })
}
