use super::Ops;

pub(super) fn check_diagonals(n: usize, dl: usize, d: usize, du: usize) {
    assert!(d >= n && dl >= n.saturating_sub(1) && du >= n.saturating_sub(1),
        "tridiagonal storage does not cover the three diagonals");
}

pub(super) fn factor<T: Copy + Default + PartialEq>(
    n: usize, dl: &mut [T], d: &mut [T], du: &mut [T], du2: &mut [T], piv: &mut [usize], ops: Ops<T>,
) -> Result<(), usize> {
    check_diagonals(n, dl.len(), d.len(), du.len());
    assert!(du2.len() >= n.saturating_sub(2) && piv.len() >= n, "tridiagonal factor output is too short");
    let zero = T::default();
    let du2 = &mut du2[..n.saturating_sub(2)];
    du2.fill(zero);
    for (i, out) in piv[..n].iter_mut().enumerate() { *out = i }
    for i in 0..n.saturating_sub(1) {
        if (ops.abs1)(d[i]) >= (ops.abs1)(dl[i]) {
            if d[i] != zero {
                let f = (ops.div)(dl[i], d[i]);
                dl[i] = f;
                d[i + 1] = (ops.sub)(d[i + 1], (ops.mul)(f, du[i]));
            }
        } else {
            let f = (ops.div)(d[i], dl[i]);
            d[i] = dl[i];
            dl[i] = f;
            let old = du[i];
            du[i] = d[i + 1];
            d[i + 1] = (ops.sub)(old, (ops.mul)(f, du[i]));
            if i < du2.len() {
                du2[i] = du[i + 1];
                du[i + 1] = (ops.sub)(zero, (ops.mul)(f, du2[i]));
            }
            piv[i] = i + 1;
        }
    }
    d[..n].iter().position(|&x| x == zero).map_or(Ok(()), Err)
}
