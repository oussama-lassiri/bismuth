use super::Qr;
use crate::loops::{add_scaled, sum};
use crate::number::Number;

/// The columns that one matrix product applies at a time.
const BLOCK: usize = 32;

pub(super) fn largest<W: Number>(x: &[W]) -> f64 {
    x.iter().fold(0.0, |m: f64, v| { let [a, b] = v.pair(); m.max(a.abs()).max(b.abs()) })
}

/// H = I - tau v vᴴ, with v[0] implied to be one. Hᴴ x = beta e₁.
fn reflector<W: Number>(x: &mut [W]) -> W {
    let (zero, alpha) = (W::default(), x[0].pair());
    if alpha[1] == 0.0 && x[1..].iter().all(|&z| z == zero) { return zero }
    // Normalize before taking a norm or forming alpha - beta. The stored
    // tail and tau are scale-invariant, even when beta is subnormal.
    let scale = largest(x);
    let a = [alpha[0] / scale, alpha[1] / scale];
    // SAFETY: both pointers are to the elements of x.
    let squares = unsafe { sum(x.len(), (x.as_ptr(), 1), (x.as_ptr(), 1), |v, _| { let [a, b] = v.map(|v| v / scale).pair(); a * a + b * b }) };
    let beta = -squares.sqrt().copysign(a[0]);
    let denom = W::new([a[0] - beta, a[1]]);
    for v in &mut x[1..] { *v = v.map(|q| q / scale).div(denom) }
    x[0] = W::new([beta * scale, 0.0]);
    W::new([1.0 - a[0] / beta, -a[1] / beta])
}

/// Applies a reflector to one column.
fn apply<W: Number>(tail: &[W], tau: W, col: &mut [W]) {
    let Some((head, rest)) = col.split_first_mut().filter(|_| tau != W::default()) else { return };
    assert!(tail.len() == rest.len());
    // SAFETY: both slices have this length.
    unsafe {
        let dot = sum(rest.len(), (tail.as_ptr(), 1), (rest.as_ptr(), 1), |v, x| v.conj().mul(x)).add(*head);
        let f = tau.mul(dot).neg();
        *head = head.add(f);
        add_scaled(rest.len(), f, false, (tail.as_ptr(), 1), (rest.as_mut_ptr(), 1));
    }
}

/// The same for a column near the limits of the number range.
fn apply_scaled<W: Number>(tail: &[W], tau: W, col: &mut [W]) {
    let peak = largest(col);
    let extreme = peak.is_finite() && (peak > f64::MAX / 8.0 / col.len() as f64 || peak.is_subnormal());
    if extreme { for x in &mut *col { *x = x.map(|v| v / peak) } }
    apply(tail, tau, col);
    if extreme { for x in col { *x = x.map(|v| v * peak) } }
}

/// Multiplies `b` by Q = H₁ H₂ ... = I - V T Vᴴ, or by its adjoint. The reflectors start on the diagonal of `v`.
#[allow(clippy::too_many_arguments)]
fn apply_block<W: Number>(rows: usize, v: &[W], ldv: usize, tau: &[W], adjoint: bool, b: &mut [W], ldb: usize, columns: usize) {
    let (k, zero) = (tau.len(), W::default());
    if columns == 0 { return }
    let (mut full, mut gram, mut t) = (vec![zero; rows * k], vec![zero; k * k], vec![zero; k * k]);
    for (j, col) in full.chunks_exact_mut(rows).enumerate() {
        col[j] = W::ONE;
        col[j + 1..].copy_from_slice(&v[j * ldv + j + 1..j * ldv + rows]);
    }
    W::product(true, k, k, rows, 1.0, &full, rows, &full, rows, 0.0, &mut gram, k);
    for j in 0..k {
        for i in 0..j {
            let total = (i..j).fold(zero, |s, l| s.add(t[i + l * k].mul(gram[l + j * k])));
            t[i + j * k] = total.mul(tau[j]).neg();
        }
        t[j + j * k] = tau[j];
    }
    let (mut w, mut tw) = (vec![zero; k * columns], vec![zero; k * columns]);
    W::product(true, k, columns, rows, 1.0, &full, rows, b, ldb, 0.0, &mut w, k);
    W::product(adjoint, k, columns, k, 1.0, &t, k, &w, k, 0.0, &mut tw, k);
    W::product(false, rows, columns, k, -1.0, &full, rows, &tw, k, 1.0, b, ldb);
}

impl<W: Number> Qr<W> {
    pub(super) fn factor(&mut self) -> Vec<W> {
        let (rows, cols, k) = (self.rows, self.cols, self.rows.min(self.cols));
        // Reflectors keep the norm of a column, so nothing overflows or gets lost if this holds for the matrix.
        let calm = self.data.chunks(rows).all(|c| { let peak = largest(c); peak == 0.0 || (1e-150..=1e150).contains(&peak) });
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
            if end < cols { apply_block(rows - start, &panel[start * rows + start..], rows, &tau[start..], true, &mut right[start..], rows, cols - end) }
        }
        tau
    }

    /// Multiplies `columns` columns by Q or its adjoint. With `unit`, they are those of the identity, and Q is applied.
    pub(super) fn apply_q(&self, adjoint: bool, unit: bool, tau: &[W], b: &mut [W], ldb: usize, columns: usize) {
        let blocks = tau.len().div_ceil(BLOCK);
        for step in 0..blocks {
            let start = BLOCK * if adjoint { step } else { blocks - 1 - step };
            let tau = &tau[start..tau.len().min(start + BLOCK)];
            // This block and those before it in the product leave the first unit vectors alone.
            let first = if unit { start } else { 0 };
            apply_block(self.rows - start, &self.data[start * self.rows + start..], self.rows, tau, adjoint, &mut b[first * ldb + start..], ldb, columns - first);
        }
    }
}
