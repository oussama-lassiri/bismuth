use super::{abs, add, conj, mul, sub, Schur, Z, ONE, ZERO};
use std::ops::Range;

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

fn rotate_columns(a: &mut [Z], n: usize, i: usize, rows: Range<usize>, c: f64, s: Z) {
    let (lo, hi) = a.split_at_mut((i + 1) * n);
    let (lo, hi) = (&mut lo[i * n..][rows.clone()], &mut hi[rows]);
    if s[1] == 0.0 { // half the work for the rotations of real matrices
        for (x, y) in lo.iter_mut().flatten().zip(hi.iter_mut().flatten()) {
            (*x, *y) = (c * *x + s[0] * *y, c * *y - s[0] * *x);
        }
        return;
    }
    for (x, y) in lo.iter_mut().zip(hi) {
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
    /// Rotates rows `i`, `i + 1` of H in `cols`, then its columns `i`, `i + 1` in `rows`, and all of those of Q.
    fn rotate(&mut self, i: usize, cols: Range<usize>, rows: Range<usize>, (c, s): (f64, Z)) {
        for j in cols {
            let at = i + j * self.n;
            let (x, y) = (self.h[at], self.h[at + 1]);
            self.h[at] = add(x.map(|v| c * v), mul(s, y));
            self.h[at + 1] = sub(y.map(|v| c * v), mul(conj(s), x));
        }
        rotate_columns(&mut self.h, self.n, i, rows, c, s);
        if !self.q.is_empty() { rotate_columns(&mut self.q, self.n, i, 0..self.n, c, s); }
    }

    /// The rows and columns of H that a step on the block `lo..hi` updates: without vectors nothing outside the
    /// block is read again.
    fn window(&self, lo: usize, hi: usize) -> Range<usize> {
        if self.q.is_empty() { lo..hi } else { 0..self.n }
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

    /// `λ - h[i+1, i+1]` for an eigenvalue `λ` of the real 2 x 2 block at `i`: the upper one of a conjugate pair, or
    /// of two real ones that with the larger difference, which has no cancellation.
    fn offset(&self, i: usize) -> Z {
        let [a, b, c, d] = [(i, i), (i, i + 1), (i + 1, i), (i + 1, i + 1)].map(|(r, k)| self.at(r, k)[0]);
        let p = 0.5 * a - 0.5 * d;
        let scale = p.abs().max(b.abs()).max(c.abs());
        if scale == 0.0 { return ZERO }
        let square = (p / scale) * (p / scale) + (b / scale) * (c / scale);
        let root = scale * square.abs().sqrt();
        if square < 0.0 { [p, root] } else { [p + root.copysign(p), 0.0] }
    }

    /// Makes the real 2 x 2 block at `i` upper triangular. The values of a conjugate pair stay exact conjugates.
    fn split(&mut self, i: usize) {
        let (z, d, below) = (self.offset(i), self.at(i + 1, i + 1)[0], i + 1 + i * self.n);
        let window = self.window(i, i + 2);
        self.rotate(i, i..window.end, window.start..i + 2, givens(z, self.h[below]));
        self.h[below] = ZERO;
        if z[1] != 0.0 {
            self.h[i + i * self.n] = [d + z[0], z[1]];
            self.h[below + self.n] = [d + z[0], -z[1]];
        }
    }

    /// Francis sweep: two shifts at once, equal and real or a conjugate pair, keep a real block real.
    fn double_sweep(&mut self, lo: usize, hi: usize, iteration: usize) {
        let h = |i, j| self.at(i, j)[0];
        let (corner, z) = (h(hi - 1, hi - 1), self.offset(hi - 2));
        let (re, im) = if iteration.is_multiple_of(10) {
            let size = h(hi - 1, hi - 2).abs() + h(hi - 2, hi - 3).abs();
            (corner + if iteration.is_multiple_of(20) { -0.75 } else { 0.75 } * size, 0.66 * size)
        } else if z[1] != 0.0 || z[0] == 0.0 { (corner + z[0], z[1]) }
        else { (corner - h(hi - 1, hi - 2) / z[0] * h(hi - 2, hi - 1), 0.0) };
        let (x, y, below) = (h(lo, lo) - re, h(lo + 1, lo + 1) - re, h(lo + 1, lo));
        let size = x.abs() + im.abs() + below.abs();
        let first = [x * (x / size) + im * (im / size) + h(lo, lo + 1) * (below / size),
                     below / size * (x + y), below / size * h(lo + 2, lo + 1)].map(|v| [v, 0.0]);
        let window = self.window(lo, hi);
        for i in lo..hi - 1 {
            let from = if i == lo { lo } else { i - 1 };
            let rows = window.start..hi.min(i + 4); // below, the columns that are rotated here are zero
            let [x, mut y, z] = if i == lo { first } else {
                [self.at(i, from), self.at(i + 1, from), if i + 2 < hi { self.at(i + 2, from) } else { ZERO }]
            };
            if z != ZERO {
                let (c, s) = givens(y, z);
                self.rotate(i + 1, from..window.end, rows.clone(), (c, s));
                y = add(y.map(|v| c * v), mul(s, z));
            }
            self.rotate(i, from..window.end, rows, givens(x, y));
            if i != lo { for below in i + 1..hi.min(i + 3) { self.h[below + from * self.n] = ZERO; } }
        }
    }

    pub(super) fn reduce(&mut self, real: bool) -> usize {
        for j in 0..self.n.saturating_sub(2) {
            for i in (j + 1..self.n - 1).rev() {
                let y = self.at(i + 1, j);
                if y == ZERO { continue }
                self.rotate(i, j..self.n, 0..self.n, givens(self.at(i, j), y));
                self.h[i + 1 + j * self.n] = ZERO;
            }
        }
        // A complex sweep may leave out the zeros below its bulge only if they are all +0: rotating a -0 can change
        // its sign, and with it the order of the eigenvalues.
        let short = real || self.h.chunks_exact(self.n).enumerate()
            .all(|(j, col)| col.iter().skip(j + 2).flatten().all(|v| v.to_bits() == 0));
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
            if real && lo + 2 == hi {
                self.split(lo);
                hi = lo;
                iteration = 0;
                continue;
            }
            iteration += 1;
            if iteration > 120usize.saturating_mul(hi - lo) { return hi }
            if real {
                self.double_sweep(lo, hi, iteration);
                continue;
            }
            let shift = self.shift(hi, iteration);
            let window = self.window(lo, hi);
            for i in lo..hi - 1 {
                let from = if i == lo { lo } else { i - 1 };
                let x = if i == lo { sub(self.at(i, i), shift) } else { self.at(i, from) };
                let y = self.at(i + 1, from);
                let bottom = if short { hi.min(i + 3) } else { self.n };
                self.rotate(i, from..window.end, window.start..bottom, givens(x, y));
                if i != lo { self.h[i + 1 + from * self.n] = ZERO; }
            }
        }
        0
    }
}
