use super::{Band, CTranspose};
use crate::tridiagonal::Ops;

pub(super) fn check_rhs(n: usize, nrhs: usize, len: usize, ldb: usize) {
    assert!(ldb >= n.max(1), "band solve: ldb is smaller than the row count");
    if n > 0 && nrhs > 0 {
        assert!(len >= n && (len - n) / ldb >= nrhs - 1, "band solve: RHS is too short");
    }
}

pub(super) fn solve<T: Copy>(
    trans: CTranspose, band: Band, nrhs: usize, ab: &[T], piv: &[usize], b: &mut [T], ldb: usize, ops: Ops<T>,
) {
    let n = band.n;
    check_rhs(n, nrhs, b.len(), ldb);
    if n == 0 || nrhs == 0 { return }
    band.check(ab.len());
    assert!(piv.len() >= n && piv[..n].iter().enumerate().all(|(j, &p)| p >= j && p - j <= band.kl && p < n),
        "band solve: invalid pivot");
    let (sub, mul, div) = (ops.sub, ops.mul, ops.div);
    let at = |i, j| ab[band.at(i, j)];
    let bottom = |j: usize| (n - 1).min(j.saturating_add(band.kl));
    for rhs in b.chunks_mut(ldb).take(nrhs) {
        if trans == CTranspose::NoTrans {
            for j in 0..n - 1 {
                rhs.swap(j, piv[j]);
                for i in j + 1..=bottom(j) { rhs[i] = sub(rhs[i], mul(at(i, j), rhs[j])) }
            }
            for j in (0..n).rev() {
                let mut v = rhs[j];
                for c in j + 1..=(n - 1).min(j.saturating_add(band.kv)) { v = sub(v, mul(at(j, c), rhs[c])) }
                rhs[j] = div(v, at(j, j));
            }
        } else {
            let op = |x| if trans == CTranspose::ConjTrans { (ops.conj)(x) } else { x };
            for j in 0..n {
                let mut v = rhs[j];
                for i in j.saturating_sub(band.kv)..j { v = sub(v, mul(op(at(i, j)), rhs[i])) }
                rhs[j] = div(v, op(at(j, j)));
            }
            for j in (0..n - 1).rev() {
                for i in j + 1..=bottom(j) { rhs[j] = sub(rhs[j], mul(op(at(i, j)), rhs[i])) }
                rhs.swap(j, piv[j]);
            }
        }
    }
}
