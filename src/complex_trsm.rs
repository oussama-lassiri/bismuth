//! Complex triangular solves with CBLAS semantics (`ctrsm`, `ztrsm`) on interleaved `[re, im]` storage. Every layout,
//! side and transpose reduces to one column-major left solve `op(T) Y = C` by [`crate::zlu::trs`] on a compact `f64`
//! copy of `alpha * B`; single precision also promotes the referenced triangle, so it solves in `f64` and rounds once.
#![allow(clippy::too_many_arguments)]
use crate::{CTranspose::{self, ConjTrans, NoTrans, Trans}, Diag, Layout, Side, Uplo};
type C = [f64; 2];
fn mul(a: C, b: C) -> C { [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] }

/// Double-complex TRSM, drop-in for `cblas_ztrsm`. `B` is `m x n`; it becomes `alpha * op(A)^-1 * B` (`Side::Left`,
/// `A` is `m x m`) or `alpha * B * op(A)^-1` (`Side::Right`, `A` is `n x n`). Only the `uplo` triangle of `A` is
/// read, and with `Diag::Unit` not its diagonal either. `alpha == 0` sets `B` to zero without reading `A` or `B`.
///
/// # Panics
/// On a leading dimension smaller than the stored row (or column) length; for non-empty `B`, on a slice shorter than
/// the minimal BLAS length, even when `alpha == 0`.
pub fn ztrsm(layout: Layout, side: Side, uplo: Uplo, trans: CTranspose, diag: Diag, m: usize, n: usize, alpha: [f64; 2],
             a: &[[f64; 2]], lda: usize, b: &mut [[f64; 2]], ldb: usize) {
    if prepare("ztrsm", layout, side, m, n, alpha, a.len(), lda, b, ldb).is_some() {
        solve(layout, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb, |x| x)
    }
}

/// Single-complex TRSM, drop-in for `cblas_ctrsm`. Same contract as [`ztrsm`]; the referenced triangle and
/// `alpha * B` are promoted to `f64`, solved there, and each entry of `B` is rounded once.
pub fn ctrsm(layout: Layout, side: Side, uplo: Uplo, trans: CTranspose, diag: Diag, m: usize, n: usize, alpha: [f32; 2],
             a: &[[f32; 2]], lda: usize, b: &mut [[f32; 2]], ldb: usize) {
    let Some(d) = prepare("ctrsm", layout, side, m, n, alpha, a.len(), lda, b, ldb) else { return };
    // Compact d x d copy of the stored triangle only; the other triangle (and a unit diagonal) is never read.
    let (lower, unit) = ((uplo == Uplo::Lower) != (layout == Layout::RowMajor), diag == Diag::Unit);
    let mut t = vec![[0.0; 2]; d * d];
    for j in 0..d {
        let rows = if lower { j + unit as usize..d } else { 0..j + !unit as usize };
        for i in rows { t[i + j * d] = a[i + j * lda].map(f64::from) }
    }
    solve(layout, side, uplo, trans, diag, m, n, alpha, &t, d, b, ldb, |x| x as f32)
}

/// Checks the arguments, handles empty and `alpha == 0` problems; `Some(d)`, the order of `A`, if a solve remains.
fn prepare<F: Copy + Default + PartialEq>(f: &str, layout: Layout, side: Side, m: usize, n: usize, alpha: [F; 2],
                                          alen: usize, lda: usize, b: &mut [[F; 2]], ldb: usize) -> Option<usize> {
    let d = if side == Side::Left { m } else { n };
    // B as stored: `cols` runs of `rows` elements, `ldb` apart.
    let (rows, cols) = if layout == Layout::RowMajor { (n, m) } else { (m, n) };
    for (x, ld, minor) in [("a", lda, d), ("b", ldb, rows)] {
        assert!(ld >= minor.max(1), "bismuth::{f}: ld{x}={ld} < {}", minor.max(1));
    }
    if m == 0 || n == 0 { return None }
    for (x, len, ld, minor, major) in [("a", alen, lda, d, d), ("b", b.len(), ldb, rows, cols)] {
        let need = ld.checked_mul(major - 1).and_then(|v| v.checked_add(minor));
        let need = need.unwrap_or_else(|| panic!("bismuth::{f}: ld{x}={ld} * {} + {minor} overflows usize", major - 1));
        assert!(len >= need, "bismuth::{}: {} has {} elements, needs {}", f, x, len, need);
    }
    if alpha != [F::default(); 2] { return Some(d) }
    for j in 0..cols { b[j * ldb..][..rows].fill([F::default(); 2]) }
    None
}

/// Solves after `prepare`: `a` is the stored triangle of `A` (column-major view, `lda`), `back` rounds to `F`.
fn solve<F: Copy + Into<f64>>(layout: Layout, side: Side, uplo: Uplo, trans: CTranspose, diag: Diag, m: usize, n: usize,
                              alpha: [F; 2], a: &[C], lda: usize, b: &mut [[F; 2]], ldb: usize, back: fn(f64) -> F) {
    let (row, right) = (layout == Layout::RowMajor, side == Side::Right);
    // The column-major view M of A's storage is A^T when row-major, which swaps the triangle. op(A) = conj^c(M^t), and
    // a right solve X op(A) = B is the left solve op(A)^T X^T = B^T, which flips t once more.
    let (t, c) = match trans { NoTrans => (row, false), Trans => (!row, false), ConjTrans => (!row, true) };
    // conj(M) Y = R is M conj(Y) = conj(R): conjugate the copy in and the solution out. conj(M^T) is M^H.
    let (op, cc) = match (t != right, c) {
        (false, c) => (NoTrans, c),
        (true, false) => (Trans, false),
        (true, true) => (ConjTrans, false),
    };
    let (d, o) = if right { (n, m) } else { (m, n) };
    // Y(i, j) holds B(i, j) for a left solve and B(j, i) for a right one; B(r, s) is stored at r * rs + s * cs.
    let (rs, cs) = if row { (ldb, 1) } else { (1, ldb) };
    let (is, js) = if right { (cs, rs) } else { (rs, cs) };
    let alpha = alpha.map(Into::into);
    // alpha == 1 skips the product, which would turn an infinite entry's 0 * inf into NaN.
    let scale = |z: C| if alpha == [1.0, 0.0] { z } else { mul(alpha, z) };
    let flip = |z: C| if cc { [z[0], -z[1]] } else { z };
    let mut y = vec![[0.0; 2]; d * o];
    for j in 0..o {
        for i in 0..d { y[i + j * d] = flip(scale(b[i * is + j * js].map(Into::into))) }
    }
    let lower = (uplo == Uplo::Lower) != row;
    crate::zlu::trs(&mut Vec::new(), lower, diag == Diag::Unit, op, d, o, a, lda, &mut y, d);
    for j in 0..o {
        for i in 0..d { b[i * is + j * js] = flip(y[i + j * d]).map(back) }
    }
}
