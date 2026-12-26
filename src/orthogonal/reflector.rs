use super::Qr;
use crate::loops::sum;
use crate::number::{axpy, dot, largest, Number};

/// The columns that one matrix product applies at a time.
const BLOCK: usize = 32;

/// H = I - tau v vᴴ, with v[0] implied to be one. Hᴴ x = beta e₁.
fn reflector<W: Number>(x: &mut [W]) -> W {
    let (zero, alpha) = (W::default(), x[0].pair());
    if alpha[1] == 0.0 && x[1..].iter().all(|&z| z == zero) { return zero }
    // Normalize before taking a norm or forming alpha - beta. The stored
    // tail and tau are scale-invariant, even when beta is subnormal.
    let scale = largest(x);
    let a = [alpha[0] / scale, alpha[1] / scale];
    // SAFETY: both pointers are to the elements of x.
    let squares = unsafe { sum(0.0, x.len(), (x.as_ptr(), 1), (x.as_ptr(), 1), |v, _| { let [a, b] = v.map(|v| v / scale).pair(); a * a + b * b }) };
    let beta = -squares.sqrt().copysign(a[0]);
    let denom = W::new([a[0] - beta, a[1]]);
    for v in &mut x[1..] { *v = v.map(|q| q / scale).div(denom) }
    x[0] = W::new([beta * scale, 0.0]);
    W::new([1.0 - a[0] / beta, -a[1] / beta])
}

/// Whether blocks of reflectors, which do not scale, can work on `x`: no entry is near the limits of the number range.
/// Then what cancels to less leaves a rounding error that is larger than the smallest normal number.
fn calm<W: Number>(x: &[W]) -> bool {
    x.iter().fold(true, |calm, x| {
        let [a, b] = x.pair().map(f64::abs);
        calm & ((a == 0.0) | ((a >= 1e-290) & (a <= 1e290))) & ((b == 0.0) | ((b >= 1e-290) & (b <= 1e290)))
    })
}

/// Applies a reflector to one column.
fn apply<W: Number>(tail: &[W], tau: W, col: &mut [W]) {
    let Some((head, rest)) = col.split_first_mut().filter(|_| tau != W::default()) else { return };
    let f = tau.mul(dot(*head, tail, rest)).neg();
    *head = head.add(f);
    axpy(f, tail, rest);
}

/// The same for a column near the limits of the number range. It is scaled no further than needed, for its small entries.
fn apply_scaled<W: Number>(tail: &[W], tau: W, col: &mut [W]) {
    let (peak, room) = (largest(col), 8.0 * col.len().next_power_of_two() as f64);
    let by = if peak > f64::MAX / room { 1.0 / room } else if peak.is_subnormal() { 2f64.powi(100) } else { return apply(tail, tau, col) };
    if tau == W::default() { return }
    for x in &mut *col { *x = x.map(|v| v * by) }
    apply(tail, tau, col);
    for x in col { *x = x.map(|v| v / by) }
}

/// The upper triangular T with H₁ H₂ ... = I - V T Vᴴ, for the reflectors in the columns of `v`.
fn triangle<W: Number>(rows: usize, v: &[W], tau: &[W]) -> Vec<W> {
    let (k, zero) = (tau.len(), W::default());
    let (mut gram, mut t) = (vec![zero; k * k], vec![zero; k * k]);
    W::product(true, k, k, rows, 1.0, v, rows, v, rows, 0.0, &mut gram, k);
    for j in 0..k {
        for i in 0..j {
            let total = (i..j).fold(zero, |s, l| s.add(t[i + l * k].mul(gram[l + j * k])));
            t[i + j * k] = total.mul(tau[j]).neg();
        }
        t[j + j * k] = tau[j];
    }
    t
}

/// Multiplies `b` by Q = H₁ H₂ ... = I - V T Vᴴ, or by its adjoint. The reflectors start on the diagonal of `v`.
/// Their T is `known` or else is computed here and returned.
#[allow(clippy::too_many_arguments)]
fn apply_block<W: Number>(rows: usize, v: &[W], ldv: usize, tau: &[W], known: Option<&[W]>, adjoint: bool, b: &mut [W], ldb: usize, columns: usize) -> Vec<W> {
    let (k, zero) = (tau.len(), W::default());
    if columns == 0 { return Vec::new() }
    let mut full = vec![zero; rows * k];
    for (j, col) in full.chunks_exact_mut(rows).enumerate() {
        col[j] = W::ONE;
        col[j + 1..].copy_from_slice(&v[j * ldv + j + 1..j * ldv + rows]);
    }
    let own = if known.is_none() { triangle(rows, &full, tau) } else { Vec::new() };
    let t = known.unwrap_or(&own);
    let (mut w, mut tw) = (vec![zero; k * columns], vec![zero; k * columns]);
    W::product(true, k, columns, rows, 1.0, &full, rows, b, ldb, 0.0, &mut w, k);
    W::product(adjoint, k, columns, k, 1.0, t, k, &w, k, 0.0, &mut tw, k);
    W::product(false, rows, columns, k, -1.0, &full, rows, &tw, k, 1.0, b, ldb);
    own
}

impl<W: Number> Qr<W> {
    pub(crate) fn factor(&mut self) -> Vec<W> {
        let (rows, cols, k) = (self.rows, self.cols, self.rows.min(self.cols));
        let calm = self.data.chunks(rows).all(calm);
        let block = if calm && k > 2 * BLOCK { BLOCK } else { k };
        let mut tau = Vec::with_capacity(k);
        for start in (0..k).step_by(block) {
            let end = if block == k { cols } else { k.min(start + block) };
            let (panel, right) = self.data.split_at_mut(end * rows);
            for j in start..end.min(k) {
                let (left, rest) = panel.split_at_mut((j + 1) * rows);
                let col = &mut left[j * rows + j..];
                let t = reflector(col);
                tau.push(t);
                for dst in rest.chunks_mut(rows) { (if calm { apply } else { apply_scaled })(&col[1..], t.conj(), &mut dst[j..]) }
            }
            // Later panels change only columns to the right, so this T also serves `apply_q`.
            if end < cols { self.t.push(apply_block(rows - start, &panel[start * rows + start..], rows, &tau[start..], None, true, &mut right[start..], rows, cols - end)) }
        }
        tau
    }

    /// Multiplies `columns` columns by Q or its adjoint. With `unit`, they are those of the identity, and Q is applied.
    pub(crate) fn apply_q(&self, adjoint: bool, unit: bool, tau: &[W], b: &mut [W], ldb: usize, columns: usize) {
        if !unit && !b.chunks(ldb).take(columns).all(|col| calm(&col[..self.rows])) {
            for step in 0..tau.len() {
                let j = if adjoint { step } else { tau.len() - 1 - step };
                let (tail, tau) = (&self.data[j * self.rows + j + 1..(j + 1) * self.rows], if adjoint { tau[j].conj() } else { tau[j] });
                for col in b.chunks_mut(ldb).take(columns) { apply_scaled(tail, tau, &mut col[j..self.rows]) }
            }
            return
        }
        let blocks = tau.len().div_ceil(BLOCK);
        for step in 0..blocks {
            let start = BLOCK * if adjoint { step } else { blocks - 1 - step };
            let tau = &tau[start..tau.len().min(start + BLOCK)];
            // This block and those before it in the product leave the first unit vectors alone.
            let first = if unit { start } else { 0 };
            let known = self.t.get(start / BLOCK).map(Vec::as_slice);
            apply_block(self.rows - start, &self.data[start * self.rows + start..], self.rows, tau, known, adjoint, &mut b[first * ldb + start..], ldb, columns - first);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{orthogonal::dgels, CTranspose::{NoTrans, Trans}};

    /// Enough columns for several blocks, of which the last has no T from the factorization.
    #[test]
    fn blocked_least_squares() {
        let (m, n) = (150, 140);
        let a: Vec<f64> = (0..m * n).map(|i| (i as f64 * i as f64).sin()).collect();
        for trans in [NoTrans, Trans] {
            // Tall systems leave a residual orthogonal to the columns; wide ones are solved exactly.
            let (mut factors, given): (_, Vec<f64>) = (a.clone(), (0..m).map(|i| (i as f64).cos()).collect());
            let mut x = given.clone();
            dgels(trans, m, n, 1, &mut factors, m, &mut x, m).unwrap();
            let dot = |x: &mut dyn Iterator<Item = (f64, f64)>| x.map(|(a, b)| a * b).sum::<f64>();
            let gap: Vec<f64> = if trans == NoTrans {
                let r: Vec<_> = (0..m).map(|i| given[i] - dot(&mut (0..n).map(|j| (a[i + j * m], x[j])))).collect();
                (0..n).map(|j| dot(&mut (0..m).map(|i| (a[i + j * m], r[i])))).collect()
            } else {
                (0..n).map(|j| given[j] - dot(&mut (0..m).map(|i| (a[i + j * m], x[i])))).collect()
            };
            assert!(gap.iter().all(|g| g.abs() < 1e-9), "{gap:?}");
        }
    }
}
