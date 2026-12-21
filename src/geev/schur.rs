use super::{abs, add, conj, mul, sub, Schur, Z, ONE, ZERO};

fn givens(x: Z, y: Z) -> (f64, Z) {
    if y == ZERO { return (1.0, ZERO) }
    let scale = x[0].abs().max(x[1].abs()).max(y[0].abs()).max(y[1].abs());
    let x = x.map(|v| v / scale);
    let y = y.map(|v| v / scale);
    let (a, b) = (abs(x), abs(y));
    let phase = if a == 0.0 { ONE } else { x.map(|v| v / a) };
    let norm = a.hypot(b);
    (a / norm, mul(phase, conj(y.map(|v| v / norm))))
}

fn rotate_columns(a: &mut [Z], n: usize, i: usize, c: f64, s: Z) {
    let (lo, hi) = a.split_at_mut((i + 1) * n);
    for (x, y) in lo[i * n..].iter_mut().zip(&mut hi[..n]) {
        let t = add(x.map(|v| c * v), mul(conj(s), *y));
        *y = sub(y.map(|v| c * v), mul(s, *x));
        *x = t;
    }
}

fn sqrt(z: Z) -> Z {
    if z == ZERO { return ZERO }
    let re = ((abs(z) + z[0].abs()) * 0.5).sqrt();
    if z[0] >= 0.0 { [re, z[1] / (2.0 * re)] } else { [z[1].abs() / (2.0 * re), re.copysign(z[1])] }
}

impl Schur {
    fn rotate(&mut self, i: usize, start: usize, (c, s): (f64, Z)) {
        for j in start..self.n {
            let at = i + j * self.n;
            let (x, y) = (self.h[at], self.h[at + 1]);
            self.h[at] = add(x.map(|v| c * v), mul(s, y));
            self.h[at + 1] = sub(y.map(|v| c * v), mul(conj(s), x));
        }
        rotate_columns(&mut self.h, self.n, i, c, s);
        if !self.q.is_empty() { rotate_columns(&mut self.q, self.n, i, c, s); }
    }

    fn deflatable(&self, i: usize) -> bool {
        let subdiag = abs(self.at(i, i - 1));
        if subdiag == 0.0 { return true }
        let (a, d) = (self.at(i - 1, i - 1), self.at(i, i));
        if subdiag > f64::EPSILON * (abs(a) + abs(d)) { return false }
        // Ahues–Tisseur safeguard: a tiny subdiagonal is significant when a
        // large superdiagonal couples nearly identical eigenvalues.
        let superdiag = abs(self.at(i - 1, i));
        let diff = abs(sub(a, d));
        let (ab, ba) = (superdiag.max(subdiag), superdiag.min(subdiag));
        let (aa, bb) = (abs(d).max(diff), abs(d).min(diff));
        let sum = ab + aa;
        ba * (ab / sum) <= (f64::EPSILON * (bb * (aa / sum))).max(f64::from_bits(1))
    }

    fn shift(&self, hi: usize, iteration: usize) -> Z {
        let d = self.at(hi - 1, hi - 1);
        let b = self.at(hi - 2, hi - 1);
        let c = self.at(hi - 1, hi - 2);
        if iteration.is_multiple_of(24) {
            let angle = if iteration.is_multiple_of(48) { [0.0, -0.75] } else { [0.75, 0.4] };
            return add(d, angle.map(|v| v * abs(c)));
        }
        let delta = sub(self.at(hi - 2, hi - 2), d).map(|v| 0.5 * v);
        let scale = abs(delta).max(abs(b)).max(abs(c));
        if scale == 0.0 { return d }
        let delta = delta.map(|v| v / scale);
        let bc = mul(b.map(|v| v / scale), c.map(|v| v / scale));
        let r = sqrt(add(mul(delta, delta), bc));
        let (plus, minus) = (add(delta, r), sub(delta, r));
        let denom = if abs(plus) >= abs(minus) { plus } else { minus };
        if denom == ZERO { d } else { sub(d, crate::zlu::div(bc, denom).map(|v| v * scale)) }
    }

    pub(super) fn reduce(&mut self) -> usize {
        for j in 0..self.n.saturating_sub(2) {
            for i in (j + 1..self.n - 1).rev() {
                let y = self.at(i + 1, j);
                if y == ZERO { continue }
                self.rotate(i, j, givens(self.at(i, j), y));
                self.h[i + 1 + j * self.n] = ZERO;
            }
        }
        let mut hi = self.n;
        let mut iteration = 0;
        while hi > 1 {
            let lo = (1..hi).rev().find(|&i| self.deflatable(i)).unwrap_or(0);
            if lo != 0 { self.h[lo + (lo - 1) * self.n] = ZERO; }
            if lo == hi - 1 {
                hi -= 1;
                iteration = 0;
                continue;
            }
            iteration += 1;
            if iteration > 120usize.saturating_mul(hi - lo) { return hi }
            let shift = self.shift(hi, iteration);
            for i in lo..hi - 1 {
                let from = if i == lo { lo } else { i - 1 };
                let x = if i == lo { sub(self.at(i, i), shift) } else { self.at(i, from) };
                let y = self.at(i + 1, from);
                self.rotate(i, from, givens(x, y));
                if i != lo { self.h[i + 1 + from * self.n] = ZERO; }
            }
        }
        0
    }
}
