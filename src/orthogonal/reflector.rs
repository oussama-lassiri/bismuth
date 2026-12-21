use super::{conj, Qr, Z, ZERO};

fn mul([a, b]: Z, [c, d]: Z) -> Z { [a * c - b * d, a * d + b * c] }

/// H = I - tau v vᴴ, with v[0] implied to be one. Hᴴ x = beta e₁.
fn reflector(x: &mut [Z]) -> Z {
    let alpha = x[0];
    if alpha[1] == 0.0 && x[1..].iter().all(|&z| z == ZERO) { return ZERO }
    // Normalize before taking a norm or forming alpha - beta. The stored
    // tail and tau are scale-invariant, even when beta is subnormal.
    let scale = x.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    let a = alpha.map(|v| v / scale);
    let norm = x.iter().flatten().map(|v| (v / scale).powi(2)).sum::<f64>().sqrt();
    let beta = -norm.copysign(a[0]);
    let denom = [a[0] - beta, a[1]];
    for v in &mut x[1..] {
        *v = crate::zlu::div(v.map(|q| q / scale), denom);
    }
    x[0] = [beta * scale, 0.0];
    [1.0 - a[0] / beta, -a[1] / beta]
}

/// Applies a reflector to one column, with a split tail to avoid aliasing its head.
fn apply(tail: &[Z], tau: Z, col: &mut [Z]) {
    if tau == ZERO { return }
    let peak = col.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    if peak.is_finite() && (peak > f64::MAX / 8.0 / col.len() as f64 || peak.is_subnormal()) {
        for x in col.iter_mut().flatten() { *x /= peak; }
        apply_unscaled(tail, tau, col);
        for x in col.iter_mut().flatten() { *x *= peak; }
    } else {
        apply_unscaled(tail, tau, col);
    }
}

fn apply_unscaled(tail: &[Z], tau: Z, col: &mut [Z]) {
    let (head, dst) = col.split_first_mut().unwrap();
    let mut dot = *head;
    for (&v, &x) in tail.iter().zip(dst.iter()) {
        let y = mul(conj(v), x);
        dot[0] += y[0];
        dot[1] += y[1];
    }
    let w = mul(tau, dot);
    head[0] -= w[0];
    head[1] -= w[1];
    for (&v, x) in tail.iter().zip(dst) {
        let y = mul(v, w);
        x[0] -= y[0];
        x[1] -= y[1];
    }
}

impl Qr {
    pub(super) fn factor(&mut self) -> Vec<Z> {
        let mut tau = Vec::with_capacity(self.rows.min(self.cols));
        for j in 0..self.rows.min(self.cols) {
            let (left, right) = self.data.split_at_mut((j + 1) * self.rows);
            let col = &mut left[j * self.rows + j..];
            let t = reflector(col);
            tau.push(t);
            for dst in right.chunks_mut(self.rows) { apply(&col[1..], conj(t), &mut dst[j..]); }
        }
        tau
    }

    pub(super) fn apply_q(&self, adjoint: bool, tau: &[Z], b: &mut [Z], ldb: usize, nrhs: usize) {
        for step in 0..tau.len() {
            let j = if adjoint { step } else { tau.len() - 1 - step };
            let t = if adjoint { conj(tau[j]) } else { tau[j] };
            let tail = &self.data[j * self.rows + j + 1..(j + 1) * self.rows];
            for rhs in 0..nrhs { apply(tail, t, &mut b[rhs * ldb + j..rhs * ldb + self.rows]); }
        }
    }
}
