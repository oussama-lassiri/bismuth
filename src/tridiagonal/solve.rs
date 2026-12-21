use super::{factor::check_diagonals, CTranspose, Ops};

pub(super) fn check_rhs(n: usize, nrhs: usize, len: usize, ldb: usize) {
    assert!(ldb >= n.max(1), "tridiagonal solve: ldb is smaller than the row count");
    if n > 0 && nrhs > 0 {
        assert!(len >= n && (len - n) / ldb >= nrhs - 1, "tridiagonal solve: RHS is too short");
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve<T: Copy>(
    trans: CTranspose, n: usize, nrhs: usize, dl: &[T], d: &[T], du: &[T], du2: &[T], piv: &[usize],
    b: &mut [T], ldb: usize, ops: Ops<T>,
) {
    check_rhs(n, nrhs, b.len(), ldb);
    if n == 0 || nrhs == 0 { return }
    check_diagonals(n, dl.len(), d.len(), du.len());
    assert!(du2.len() >= n.saturating_sub(2) && piv.len() >= n, "tridiagonal solve: incomplete factors");
    assert!(piv[..n].iter().enumerate().all(|(i, &p)| p == i || p == i + 1 && p < n), "tridiagonal solve: invalid pivot");
    let (sub, mul, div) = (ops.sub, ops.mul, ops.div);
    for rhs in b.chunks_mut(ldb).take(nrhs) {
        if trans == CTranspose::NoTrans {
            for i in 0..n - 1 {
                if piv[i] != i { rhs.swap(i, i + 1) }
                rhs[i + 1] = sub(rhs[i + 1], mul(dl[i], rhs[i]));
            }
            for i in (0..n).rev() {
                let mut v = rhs[i];
                if i + 1 < n { v = sub(v, mul(du[i], rhs[i + 1])) }
                if i + 2 < n { v = sub(v, mul(du2[i], rhs[i + 2])) }
                rhs[i] = div(v, d[i]);
            }
        } else {
            let op = |x| if trans == CTranspose::ConjTrans { (ops.conj)(x) } else { x };
            for i in 0..n {
                let mut v = rhs[i];
                if i > 0 { v = sub(v, mul(op(du[i - 1]), rhs[i - 1])) }
                if i > 1 { v = sub(v, mul(op(du2[i - 2]), rhs[i - 2])) }
                rhs[i] = div(v, op(d[i]));
            }
            for i in (0..n - 1).rev() {
                rhs[i] = sub(rhs[i], mul(op(dl[i]), rhs[i + 1]));
                if piv[i] != i { rhs.swap(i, i + 1) }
            }
        }
    }
}
