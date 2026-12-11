//! Double-complex LU with partial pivoting (`zgetrf`) and solves (`zgetrs`) on interleaved `[re, im]` column-major
//! storage. The factorization halves columns recursively (Toledo, Gustavson): almost all flops go to [`zgemm`]; only
//! panels with at most 8 pivots are eliminated by scalar code. Triangular solves bisect the triangle and update with [`zgemm`]
//! for wide right-hand sides, and use scalar substitution for narrow ones or small blocks. No `unsafe`.
#![allow(clippy::too_many_arguments)]
use crate::{zgemm, CTranspose::{self, ConjTrans, NoTrans, Trans}, Layout::ColMajor};
type C = [f64; 2];
const ZERO: C = [0.0, 0.0]; const ONE: C = [1.0, 0.0]; const NEG: C = [-1.0, 0.0];
fn mul(a: C, b: C) -> C { [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] }
fn sub(a: C, b: C) -> C { [a[0] - b[0], a[1] - b[1]] }
fn cabs1(a: C) -> f64 { a[0].abs() + a[1].abs() }
/// Smith division with a shared power-of-two scale to keep the two-term sums in range.
fn div(a: C, b: C) -> C {
    let mag = |z: C| z[0].abs().max(z[1].abs());
    let peak = mag(a).max(mag(b));
    let scale = if peak > f64::MAX / 2. && mag(b) >= f64::MIN_POSITIVE { 0.5 }
        else if peak < f64::MIN_POSITIVE { 2f64.powi(54) } else { 1. };
    let (a,b) = (a.map(|x| x*scale),b.map(|x| x*scale));
    if b[1].abs() <= b[0].abs() { let (r, d) = (b[1] / b[0], b[0] + b[1] * (b[1] / b[0])); [(a[0] + a[1] * r) / d, (a[1] - a[0] * r) / d] }
    else { let (r, d) = (b[0] / b[1], b[0] * (b[0] / b[1]) + b[1]); [(a[0] * r + a[1]) / d, (a[1] * r - a[0]) / d] }
}
/// Panics unless `ld >= max(1, rows)` and `len` covers the minimal LAPACK length of a `rows x cols` operand.
fn chk(f: &str, x: &str, len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::{f}: ld{x}={ld} < {}", rows.max(1));
    let need = if rows == 0 || cols == 0 { Some(0) } else { ld.checked_mul(cols - 1).and_then(|v| v.checked_add(rows)) }
        .unwrap_or_else(|| panic!("bismuth::{f}: ld{x}={ld} * {} + {rows} overflows usize", cols - 1));
    assert!(len >= need, "bismuth::{f}: {x} has {len} elements, needs {need}");
}
/// Swaps row `k0 + i` with row `piv[i]` in the first `cols` columns, `i` ascending (`rev`: descending).
fn laswp(a: &mut [C], lda: usize, cols: usize, piv: &[usize], k0: usize, rev: bool) {
    let order = |k: usize| if rev { piv.len() - 1 - k } else { k };
    for c in 0..cols { for i in (0..piv.len()).map(order) { a.swap(c * lda + k0 + i, c * lda + piv[i]) } }
}
/// Solves `op(T) X = B` in place, `T` the `n x n` lower (`lower`) or upper triangle of `a`, unit diagonal if `unit`.
fn trs(lower: bool, unit: bool, t: CTranspose, n: usize, nrhs: usize, a: &[C], lda: usize, b: &mut [C], ldb: usize) {
    let (nt, fwd) = (t == NoTrans, lower == (t == NoTrans)); // fwd: op(T) is lower triangular, substitute forward
    if n <= 16 || nrhs < 4 {
        let get = |i: usize, j: usize| match t { NoTrans => a[i + j * lda], Trans => a[j + i * lda],
                                                 ConjTrans => [a[j + i * lda][0], -a[j + i * lda][1]] };
        for c in 0..nrhs { let x = &mut b[c * ldb..][..n];
            for s in 0..n {
                let (i, mut v) = if fwd { (s, x[s]) } else { (n - 1 - s, x[n - 1 - s]) };
                for j in if fwd { 0..i } else { i + 1..n } { v = sub(v, mul(get(i, j), x[j])) }
                x[i] = if unit { v } else { div(v, get(i, i)) };
            } } return;
    }
    let n1 = n / 2; // solve block `src` (size `cols`), subtract its product from block `dst` (size `rows`), solve `dst`
    let (src, dst, cols, rows) = if fwd { (0, n1, n1, n - n1) } else { (n1, 0, n - n1, n1) };
    trs(lower, unit, t, cols, nrhs, &a[src * (lda + 1)..], lda, &mut b[src..], ldb);
    let mut s = Vec::with_capacity(cols * nrhs); // X_src copied out: shares columns with B_dst
    for c in 0..nrhs { s.extend_from_slice(&b[c * ldb + src..][..cols]) }
    let off = if nt { dst + src * lda } else { src + dst * lda }; // stored block holding op(T)[dst, src]
    zgemm(ColMajor, t, NoTrans, rows, nrhs, cols, NEG, &a[off..], lda, &s, cols, ONE, &mut b[dst..], ldb);
    trs(lower, unit, t, rows, nrhs, &a[dst * (lda + 1)..], lda, &mut b[dst..], ldb);
}
/// Double-complex LU with partial pivoting of the column-major `m x n` matrix `A`: `A = P L U` in place (`L` unit
/// lower, diagonal not stored; `U` upper). Step `i < min(m, n)` swapped row `i` with row `ipiv[i] >= i` (0-based), the
/// first row of largest `|re| + |im|`. `Err(j)`: `U[j][j]` is exactly zero (the first such `j`); the factorization
/// still completes. Panics on `lda < max(1, m)`, `ipiv.len() < min(m, n)`, or `a` shorter than the minimal length.
pub fn zgetrf(m: usize, n: usize, a: &mut [[f64; 2]], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    chk("zgetrf", "a", a.len(), lda, m, n);
    assert!(ipiv.len() >= m.min(n), "bismuth::zgetrf: ipiv has {} elements, needs {}", ipiv.len(), m.min(n));
    if m == 0 || n == 0 { Ok(()) } else { rec(m, n, a, lda, &mut ipiv[..m.min(n)]) }
}
fn rec(m: usize, n: usize, a: &mut [C], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    let k = m.min(n);
    if k <= 8 { // unblocked: pivot, swap the panel's rows, scale below the pivot, rank-1 update the panel's rest
        let mut info = Ok(());
        for j in 0..k {
            let p = (j..m).fold(j, |p, i| {
                let (x,y) = (a[i+j*lda], a[p+j*lda]);
                let bigger = if cabs1(x).is_infinite() && cabs1(y).is_infinite() {
                    cabs1(x.map(|v| v*0.5)) > cabs1(y.map(|v| v*0.5))
                } else { cabs1(x) > cabs1(y) };
                if bigger { i } else { p }
            });
            ipiv[j] = p;
            if p != j { for c in 0..n { a.swap(j + c * lda, p + c * lda) } }
            let d = a[j + j * lda];
            if d == ZERO { info = info.and(Err(j)) } else { for i in j + 1..m { a[i + j * lda] = div(a[i + j * lda], d) } }
            for c in j + 1..n { let f = a[j + c * lda]; for i in j + 1..m { a[i + c * lda] = sub(a[i + c * lda], mul(a[i + j * lda], f)) } }
        }
        return info;
    }
    let (n1, s) = ((k / 2 / 8 * 8).max(8), &mut Vec::new()); // split on min(m, n), so n1 < m and n1 < n
    let n2 = n - n1; // A = [A11 A12; A21 A22] with A11 n1 x n1
    let (l, r) = a.split_at_mut(n1 * lda);
    let e1 = rec(m, n1, l, lda, &mut ipiv[..n1]);
    laswp(r, lda, n2, &ipiv[..n1], 0, false);
    trs(true, true, NoTrans, n1, n2, l, lda, r, lda);
    for j in 0..n2 { s.extend_from_slice(&r[j * lda..][..n1]) } // A12 copied out: shares columns with A22
    zgemm(ColMajor, NoTrans, NoTrans, m - n1, n2, n1, NEG, &l[n1..], lda, s, n1, ONE, &mut r[n1..], lda);
    let e2 = rec(m - n1, n2, &mut r[n1..], lda, &mut ipiv[n1..]).map_err(|j| j + n1);
    for p in &mut ipiv[n1..] { *p += n1 }
    laswp(l, lda, n1, &ipiv[n1..], n1, false);
    e1.and(e2)
}
/// Solves `op(A) X = B` (`op` = as stored, transposed or conjugate-transposed) with the `n x n` factorization from
/// [`zgetrf`]; `B` is `n x nrhs`, `X` overwrites it. Checks both leading dimensions, then returns on empty solves
/// (`n == 0` or `nrhs == 0`). Otherwise panics unless `a`, `ipiv` (`>= n`) and `b` cover their minimal lengths.
pub fn zgetrs(trans: crate::CTranspose, n: usize, nrhs: usize, a: &[[f64; 2]], lda: usize, ipiv: &[usize], b: &mut [[f64; 2]], ldb: usize) {
    chk("zgetrs", "a", a.len(), lda, n, if nrhs == 0 { 0 } else { n });
    chk("zgetrs", "b", b.len(), ldb, n, nrhs);
    if n == 0 || nrhs == 0 { return }
    assert!(ipiv.len() >= n, "bismuth::zgetrs: ipiv has {} elements, needs {n}", ipiv.len());
    assert!(ipiv[..n].iter().enumerate().all(|(i,&p)| (i..n).contains(&p)), "invalid zgetrs pivot");
    let nt = trans == NoTrans; // NoTrans: P^T B, L, U; otherwise op(U), op(L), then P
    if nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, false) }
    for d in if nt { [true, false] } else { [false, true] } { trs(d, d, trans, n, nrhs, a, lda, b, ldb) } // (lower, unit)
    if !nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, true) }
}
