//! LAPACK-style LU with partial pivoting by recursive column halving (Toledo, Gustavson): almost all flops in TRSM/GEMM.
#![allow(clippy::too_many_arguments)]
use crate::{Diag, Layout::ColMajor, Side::Left, Transpose::{self, NoTrans}, Uplo};
use std::{cell::RefCell, ops::{Div, Mul, Sub}, thread::LocalKey};
type Gemm<T> = fn(crate::Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Trsm<T> = fn(crate::Layout, crate::Side, Uplo, Transpose, Diag, usize, usize, T, &[T], usize, &mut [T], usize);
type Ops<T> = (Gemm<T>, Trsm<T>, fn(T) -> T, T, &'static LocalKey<RefCell<Vec<T>>>); // gemm, trsm, abs, one, scratch
static O64: Ops<f64> = (crate::gemm_f64, crate::trsm_f64, f64::abs, 1.0, &S64);
static O32: Ops<f32> = (crate::gemm_f32, crate::trsm_f32, f32::abs, 1.0, &S32);
thread_local! { static S64: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) }; }
thread_local! { static S32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) }; }
/// Double-precision LU with partial pivoting of the column-major `m x n` matrix `A`: `A = P L U` in place (`L` unit
/// lower, diagonal not stored; `U` upper). Step `i < min(m, n)` swapped row `i` with row `ipiv[i] >= i` (0-based).
/// `Err(j)`: `U[j][j]` is exactly zero (the first such `j`); the factorization still completes.
/// Panics on `lda < max(1, m)`, `ipiv.len() < min(m, n)`, or `a` shorter than the minimal LAPACK length.
pub fn getrf_f64(m: usize, n: usize, a: &mut [f64], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    getrf(O64, m, n, a, lda, ipiv)
}
pub fn getrf_f32(m: usize, n: usize, a: &mut [f32], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    getrf(O32, m, n, a, lda, ipiv)
}
/// Solves `op(A) X = B` with the `n x n` factorization from [`getrf_f64`]; `B` is `n x nrhs`, `X` overwrites it.
/// Checks both leading dimensions, then returns on empty solves. Otherwise requires full factors, pivots and RHS.
pub fn getrs_f64(trans: Transpose, n: usize, nrhs: usize, a: &[f64], lda: usize, ipiv: &[usize], b: &mut [f64], ldb: usize) {
    getrs(O64, trans, n, nrhs, a, lda, ipiv, b, ldb)
}
pub fn getrs_f32(trans: Transpose, n: usize, nrhs: usize, a: &[f32], lda: usize, ipiv: &[usize], b: &mut [f32], ldb: usize) {
    getrs(O32, trans, n, nrhs, a, lda, ipiv, b, ldb)
}
/// Solves `A X = B` (`A` is `n x n`, `B` is `n x nrhs`): [`getrf_f64`] on `A`, then [`getrs_f64`] into `B`.
/// On `Err(j)` (`U[j][j]` exactly zero) `A` holds the factorization and `B` is unchanged.
/// Panics as [`getrf_f64`] and [`getrs_f64`] do, before anything is written.
pub fn gesv_f64(n: usize, nrhs: usize, a: &mut [f64], lda: usize, ipiv: &mut [usize], b: &mut [f64], ldb: usize) -> Result<(), usize> {
    gesv(O64, n, nrhs, a, lda, ipiv, b, ldb)
}
pub fn gesv_f32(n: usize, nrhs: usize, a: &mut [f32], lda: usize, ipiv: &mut [usize], b: &mut [f32], ldb: usize) -> Result<(), usize> {
    gesv(O32, n, nrhs, a, lda, ipiv, b, ldb)
}
fn chk(f: &str, x: &str, len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::{f}: ld{x}={ld} < {}", rows.max(1));
    let need = if rows == 0 || cols == 0 { Some(0) } else { ld.checked_mul(cols - 1).and_then(|v| v.checked_add(rows)) };
    let need = need.unwrap_or_else(|| panic!("bismuth::{f}: ld{x}={ld} * {} + {rows} overflows usize", cols - 1));
    assert!(len >= need, "bismuth::{f}: {x} has {len} elements, needs {need}");
}
/// Swaps row `k0 + i` with row `piv[i]` in the first `cols` columns, `i` ascending (`rev`: descending).
fn laswp<T>(a: &mut [T], lda: usize, cols: usize, piv: &[usize], k0: usize, rev: bool) {
    let order = |k: usize| if rev { piv.len() - 1 - k } else { k };
    for c in 0..cols { for i in (0..piv.len()).map(order) { a.swap(c * lda + k0 + i, c * lda + piv[i]) } }
}
fn gesv<T>(o: Ops<T>, n: usize, nrhs: usize, a: &mut [T], lda: usize, ipiv: &mut [usize], b: &mut [T], ldb: usize)
    -> Result<(), usize> where T: Copy + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    chk("gesv", "b", b.len(), ldb, n, nrhs);
    getrf(o, n, n, a, lda, ipiv).map(|()| getrs(o, NoTrans, n, nrhs, a, lda, ipiv, b, ldb))
}
fn getrf<T>(o: Ops<T>, m: usize, n: usize, a: &mut [T], lda: usize, ipiv: &mut [usize]) -> Result<(), usize>
where T: Copy + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    chk("getrf", "a", a.len(), lda, m, n);
    assert!(ipiv.len() >= m.min(n), "bismuth::getrf: ipiv has {} elements, needs {}", ipiv.len(), m.min(n));
    if m == 0 || n == 0 { return Ok(()) }
    o.4.with(|s| rec(o, &mut s.borrow_mut(), m, n, a, lda, &mut ipiv[..m.min(n)]))
}
fn rec<T>(o: Ops<T>, s: &mut Vec<T>, m: usize, n: usize, a: &mut [T], lda: usize, ipiv: &mut [usize]) -> Result<(), usize>
where T: Copy + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    let ((gemm, trsm, abs, one, _), k, zero) = (o, m.min(n), o.3 - o.3);
    if k <= 8 { // unblocked: pivot, swap the panel's rows, scale below the pivot, rank-1 update the panel's rest
        let mut info = Ok(());
        for j in 0..k {
            let p = (j..m).fold(j, |p, i| if abs(a[i + j * lda]) > abs(a[p + j * lda]) { i } else { p });
            ipiv[j] = p;
            if p != j { for c in 0..n { a.swap(j + c * lda, p + c * lda) } }
            let d = a[j + j * lda];
            if d == zero { info = info.and(Err(j)) } else { for i in j + 1..m { a[i + j * lda] = a[i + j * lda] / d } }
            for c in j + 1..n { let f = a[j + c * lda]; for i in j + 1..m { a[i + c * lda] = a[i + c * lda] - a[i + j * lda] * f } }
        }
        return info;
    }
    let n1 = (k / 2 / 8 * 8).max(8); // split on min(m, n), so n1 < m and n1 < n also for wide blocks
    let n2 = n - n1;
    let (l, r) = a.split_at_mut(n1 * lda);
    let e1 = rec(o, s, m, n1, l, lda, &mut ipiv[..n1]);
    laswp(r, lda, n2, &ipiv[..n1], 0, false);
    trsm(ColMajor, Left, Uplo::Lower, NoTrans, Diag::Unit, n1, n2, one, l, lda, r, lda);
    if s.len() < n1 * n2 { s.resize(n1 * n2, zero) }
    for j in 0..n2 { s[j * n1..][..n1].copy_from_slice(&r[j * lda..][..n1]) } // A12 copied out: shares columns with A22
    gemm(ColMajor, NoTrans, NoTrans, m - n1, n2, n1, zero - one, &l[n1..], lda, &s[..n1 * n2], n1, one, &mut r[n1..], lda);
    let e2 = rec(o, s, m - n1, n2, &mut r[n1..], lda, &mut ipiv[n1..]).map_err(|j| j + n1);
    for p in &mut ipiv[n1..] { *p += n1 }
    laswp(l, lda, n1, &ipiv[n1..], n1, false);
    e1.and(e2)
}
fn getrs<T: Copy>(o: Ops<T>, trans: Transpose, n: usize, nrhs: usize, a: &[T], lda: usize, ipiv: &[usize], b: &mut [T], ldb: usize) {
    chk("getrs", "a", a.len(), lda, n, if nrhs == 0 { 0 } else { n });
    chk("getrs", "b", b.len(), ldb, n, nrhs);
    if n == 0 || nrhs == 0 { return }
    assert!(ipiv.len() >= n, "bismuth::getrs: ipiv has {} elements, needs {n}", ipiv.len());
    let (nt, l, u) = (trans == NoTrans, (Uplo::Lower, Diag::Unit), (Uplo::Upper, Diag::NonUnit));
    if nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, false) } // NoTrans: P^T B, L, U; Trans: U^T, L^T, then P
    for (uplo, diag) in if nt { [l, u] } else { [u, l] } { o.1(ColMajor, Left, uplo, trans, diag, n, nrhs, o.3, a, lda, b, ldb) }
    if !nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, true) }
}
