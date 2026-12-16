//! Blocked LU with rook pivoting (Neal & Poole 1992; Foster 1997), a complete-pivoting-class strategy: each pivot
//! is the largest entry in magnitude of both its row and its column in the current Schur complement, found by
//! alternating row and column searches. It is not exact global-maximum (complete) pivoting.
//! Within a block of `NB` steps the trailing update is delayed: each searched column or row is updated on demand
//! from the block's `L` and `U` (O((n - k) NB) per search), and the block's rank-`NB` update is flushed into the
//! trailing matrix by one bismuth GEMM.
#![allow(clippy::too_many_arguments)]
use crate::{Layout::ColMajor, Transpose::NoTrans};
const NB: usize = 32;
/// Rook-pivoted LU of the square column-major `n x n` matrix `A`: `P A Q = L U` in place (`L` unit lower, diagonal
/// not stored; `U` upper). Step `k` swapped row `k` with row `ipiv[k] >= k`, then column `k` with column
/// `jpiv[k] >= k` (0-based, applied in ascending `k`). Rows `n..lda` of each column are never touched.
/// `Err(k)`: the Schur complement after `k` steps is exactly zero (`A` has computed rank `k`). Then for `j >= k`,
/// `ipiv[j] = jpiv[j] = j` and rows and columns `k..n` of the trailing block of `L` and `U` are zero.
/// A zero leading column alone never fails: the search moves on to the next nonzero column.
/// Panics on `lda < max(1, n)`, `ipiv` or `jpiv` shorter than `n`, or `a` shorter than `lda * (n - 1) + n`.
pub fn getrf_full_piv(n: usize, a: &mut [f64], lda: usize, ipiv: &mut [usize], jpiv: &mut [usize]) -> Result<(), usize> {
    let _timer = crate::supervisor::monitor::enter("getrf_full_piv");
    assert!(lda >= n.max(1), "bismuth::getrf_full_piv: lda={lda} < {}", n.max(1));
    let need = if n == 0 { 0 } else { lda.checked_mul(n - 1).and_then(|v| v.checked_add(n)).expect("bismuth::getrf_full_piv: lda * (n - 1) + n overflows usize") };
    assert!(a.len() >= need, "bismuth::getrf_full_piv: a has {} elements, needs {need}", a.len());
    assert!(ipiv.len() >= n && jpiv.len() >= n, "bismuth::getrf_full_piv: ipiv/jpiv shorter than n={n}");
    let (mut v, mut w) = (vec![0.0; n], vec![0.0; n]);
    // Transpose the block rows of U once. Rook searches stream the rows in
    // pivot order, and the trailing GEMM consumes that same representation.
    let mut ub = vec![0.; n * NB.min(n)];
    let mut zc = vec![false; n]; // column known exactly zero in this block's Schur complement
    let mut k0 = 0;
    while k0 < n {
        let k1 = (k0 + NB).min(n);
        zc.iter_mut().for_each(|z| *z = false); // the GEMM flush rounds differently: recheck after it
        for k in k0..k1 {
            let mut c = k; // first nonzero updated column (fallback when column k is zero)
            loop {
                while c < n && zc[c] { c += 1 }
                if c == n { break }
                col(a, lda, k0, k, n, c, &mut v);
                if v[k..n].iter().any(|&x| x != 0.0) { break }
                zc[c] = true;
                c += 1;
            }
            if c == n { // the whole Schur complement is exactly zero: rank k
                for j in k..n { ipiv[j] = j; jpiv[j] = j; a[j * lda + k..j * lda + n].iter_mut().for_each(|x| *x = 0.0) }
                return Err(k);
            }
            // Rook search: move only on a strictly larger magnitude, so it terminates on ties (and on NaN).
            let mut r = argmax(&v, k, k, n);
            loop {
                row(a, lda, k0, k, n, r, &mut w, &ub);
                let c2 = argmax(&w, c, k, n);
                if c2 == c { break }
                c = c2;
                col(a, lda, k0, k, n, c, &mut v);
                let r2 = argmax(&v, r, k, n);
                if r2 == r { break }
                r = r2;
            }
            ipiv[k] = r;
            jpiv[k] = c;
            if r != k { (0..n).for_each(|j| a.swap(j * lda + k, j * lda + r)); v.swap(k, r) }
            if c != k {
                let (l, h) = a.split_at_mut(c * lda);
                l[k*lda..][..n].swap_with_slice(&mut h[..n]);
                for u in ub.chunks_exact_mut(n).take(k - k0) { u.swap(k, c); }
                w.swap(k, c);
                zc.swap(k, c);
            }
            ub[(k-k0)*n+k+1..(k-k0+1)*n].copy_from_slice(&w[k+1..n]);
            a[k * lda + k..k * lda + n].copy_from_slice(&v[k..n]); // updated pivot column, then row
            for j in k + 1..n { a[j * lda + k] = w[j] }
            let d = v[k];
            a[k * lda + k + 1..k * lda + n].iter_mut().for_each(|x| *x /= d);
        }
        if k1 < n { // flush: A22 -= L21 * U12
            let (m2, kb) = (n - k1, k1 - k0);
            let (l, r) = a.split_at_mut(k1 * lda);
            crate::gemm_f64(ColMajor, NoTrans, crate::Transpose::Trans, m2, m2, kb, -1.0,
                            &l[k0 * lda + k1..], lda, &ub[k1..], n, 1.0, &mut r[k1..], lda);
        }
        k0 = k1;
    }
    Ok(())
}
/// Index of the first entry of largest magnitude in `x[lo..hi]` (NaN counts as largest); `s` wins ties.
fn argmax(x: &[f64], s: usize, lo: usize, hi: usize) -> usize {
    let mag = |t: f64| if t.is_nan() { f64::INFINITY } else { t.abs() };
    (lo..hi).fold(s, |p, i| if mag(x[i]) > mag(x[p]) { i } else { p })
}
/// `v[k..n]` = column `c` of the Schur complement after step `k`: stored column minus the block's delayed `L U`.
fn col(a: &[f64], lda: usize, k0: usize, k: usize, n: usize, c: usize, v: &mut [f64]) {
    v[k..n].copy_from_slice(&a[c * lda + k..c * lda + n]);
    for j in k0..k {
        let u = a[c * lda + j];
        v[k..n].iter_mut().zip(&a[j * lda + k..j * lda + n]).for_each(|(x, l)| *x -= l * u);
    }
}
/// `w[k..n]` = row `r` of the Schur complement after step `k`, same operation order as [`col`].
fn row(a: &[f64], lda: usize, k0: usize, k: usize, n: usize, r: usize, w: &mut [f64], ub: &[f64]) {
    for c in k..n { w[c] = a[c*lda + r]; }
    for j in k0..k {
        let l = a[j*lda + r];
        let u = &ub[(j-k0)*n..];
        for (x, &y) in w[k..n].iter_mut().zip(&u[k..n]) { *x -= l * y; }
    }
}
