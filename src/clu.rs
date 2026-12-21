//! Single-complex LU (`cgetrf`), solves (`cgetrs`, `cgesv`) and inversion (`cgetri`) on interleaved `[re, im]`
//! column-major storage. Each call copies the logical operands into compact `[f64; 2]` buffers (exact), runs the
//! double-complex routine of [`crate::zlu`] and rounds the logical result back once; padding rows are never touched.
use crate::{zgetrf, zgetri, zgetrs, CTranspose};
type C = [f32; 2];
type Z = [f64; 2];
/// Panics unless `ld >= max(1, rows)` and `len` covers the minimal LAPACK length of a `rows x cols` operand.
fn chk(f: &str, x: &str, len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::{f}: ld{x}={ld} < {}", rows.max(1));
    let need = if rows == 0 || cols == 0 { Some(0) } else { ld.checked_mul(cols - 1).and_then(|v| v.checked_add(rows)) }
        .unwrap_or_else(|| panic!("bismuth::{f}: ld{x}={ld} * {} + {rows} overflows usize", cols - 1));
    assert!(len >= need, "bismuth::{}: {} has {} elements, needs {}", f, x, len, need);
}
/// Panics unless `ipiv` has `n` entries with `ipiv[i]` in `i..n`.
fn chk_piv(f: &str, n: usize, ipiv: &[usize]) {
    assert!(ipiv.len() >= n, "bismuth::{f}: ipiv has {} elements, needs {n}", ipiv.len());
    if let Some(i) = (0..n).find(|&i| ipiv[i] < i || ipiv[i] >= n) { panic!("bismuth::{f}: ipiv[{i}]={} outside {i}..{n}", ipiv[i]) }
}
/// Exact copy of the logical `rows x cols` block of `x` into a compact buffer with leading dimension `rows`.
fn up(x: &[C], ld: usize, rows: usize, cols: usize) -> Vec<Z> {
    (0..cols).flat_map(|j| x[j * ld..][..rows].iter().map(|v| [v[0] as f64, v[1] as f64])).collect()
}
/// Rounds the compact `rows x cols` block `z` back into the logical block of `x`.
fn down(z: &[Z], x: &mut [C], ld: usize, rows: usize) {
    if rows == 0 { return }
    for (col, src) in x.chunks_mut(ld).zip(z.chunks(rows)) {
        for (d, s) in col[..rows].iter_mut().zip(src) { *d = [s[0] as f32, s[1] as f32] }
    }
}
/// Single-complex LU with partial pivoting of the column-major `m x n` matrix `A`: `A = P L U` in place, pivots as
/// [`zgetrf`] (0-based, `ipiv[i] >= i`). The factorization runs in double precision and is rounded once.
/// `Err(j)`: the stored `U[j][j]` is exactly zero (the first such `j`, including any that rounded to zero); the
/// factorization still completes. Panics on `lda < max(1, m)`, `ipiv.len() < min(m, n)`, or `a` too short.
pub fn cgetrf(m: usize, n: usize, a: &mut [[f32; 2]], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    chk("cgetrf", "a", a.len(), lda, m, n);
    assert!(ipiv.len() >= m.min(n), "bismuth::cgetrf: ipiv has {} elements, needs {}", ipiv.len(), m.min(n));
    if m == 0 || n == 0 { return Ok(()) }
    let mut z = up(a, lda, m, n);
    let _ = zgetrf(m, n, &mut z, m, ipiv);
    down(&z, a, lda, m);
    (0..m.min(n)).find(|&j| a[j + j * lda] == [0.0, 0.0]).map_or(Ok(()), Err)
}
/// Solves `op(A) X = B` with the `n x n` factorization from [`cgetrf`]; `B` is `n x nrhs`, `X` overwrites it. Checks
/// both leading dimensions, then returns on empty solves. Otherwise panics unless `a`, `ipiv` (`>= n`, `ipiv[i]` in
/// `i..n`) and `b` cover their minimal lengths. Panics happen before `b` is written.
pub fn cgetrs(trans: CTranspose, n: usize, nrhs: usize, a: &[[f32; 2]], lda: usize, ipiv: &[usize], b: &mut [[f32; 2]], ldb: usize) {
    chk("cgetrs", "a", a.len(), lda, n, if nrhs == 0 { 0 } else { n });
    chk("cgetrs", "b", b.len(), ldb, n, nrhs);
    if n == 0 || nrhs == 0 { return }
    chk_piv("cgetrs", n, ipiv);
    let mut x = up(b, ldb, n, nrhs);
    zgetrs(trans, n, nrhs, &up(a, lda, n, n), n, ipiv, &mut x, n);
    down(&x, b, ldb, n);
}
/// Inverts `A` in place from the `n x n` factorization of [`cgetrf`]. Only rows `0..n` of the first `n` columns are
/// written. `Err(j)`: `U[j][j]` is exactly zero (the first such `j`); `A` is then unchanged.
/// Panics on `lda < max(1, n)`, `a` too short, `ipiv.len() < n` or `ipiv[i]` outside `i..n`.
pub fn cgetri(n: usize, a: &mut [[f32; 2]], lda: usize, ipiv: &[usize]) -> Result<(), usize> {
    chk("cgetri", "a", a.len(), lda, n, n);
    chk_piv("cgetri", n, ipiv);
    if let Some(j) = (0..n).find(|&j| a[j + j * lda] == [0.0, 0.0]) { return Err(j) }
    if n == 0 { return Ok(()) }
    let mut z = up(a, lda, n, n);
    zgetri(n, &mut z, n, ipiv).expect("promotion keeps the nonzero diagonal");
    down(&z, a, lda, n);
    Ok(())
}
/// Solves `A X = B` (`A` is `n x n`, `B` is `n x nrhs`): [`cgetrf`] on `A`, then [`cgetrs`] into `B`.
/// On `Err(j)` (`U[j][j]` exactly zero) `A` holds the factorization and `B` is unchanged.
/// Panics as [`cgetrf`] and [`cgetrs`] do, before anything is written.
pub fn cgesv(n: usize, nrhs: usize, a: &mut [[f32; 2]], lda: usize, ipiv: &mut [usize], b: &mut [[f32; 2]], ldb: usize) -> Result<(), usize> {
    chk("cgesv", "b", b.len(), ldb, n, nrhs);
    cgetrf(n, n, a, lda, ipiv).map(|()| cgetrs(CTranspose::NoTrans, n, nrhs, a, lda, ipiv, b, ldb))
}
