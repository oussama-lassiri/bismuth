use super::*;
use super::complex_lapack::{argument, extent, lapack_info};
use super::eigen::{read_c, read_d, read_s, read_z};
use crate::indefinite::{factor, index, packed, solve, unusable};
use crate::number::{Number, Z};
use std::any::TypeId;

pub(super) unsafe fn factor_matrix<T, W: Number>(
    order: Layout, up: Uplo, n: usize, a: *mut T, ld: usize, ipiv: *mut BlasInt,
    read: unsafe fn(*const T, bool) -> W, write: fn(W) -> T,
) -> BlasInt {
    let pos = |i,j| offset(order, index(n,up,i), index(n,up,j), ld);
    // SAFETY: caller provides the validated selected triangle and pivot array.
    unsafe {
        let mut matrix = packed(n, |i,j| read(a.add(pos(i,j)), i == j));
        let mut piv = vec![0; n];
        let status = factor(n, up, &mut matrix, &mut piv);
        for j in 0..n { for i in j..n { a.add(pos(i,j)).write_unaligned(write(matrix[i+j*n])); } }
        let first = |p: &usize| index(n,up,*p-1);
        let rounded = unusable(n, up, &piv, |i,j| read(a.add(pos(i,j)), i == j));
        for (i,p) in piv.into_iter().enumerate() { ipiv.add(i).write_unaligned(p as BlasInt); }
        status.err().into_iter().chain(rounded).min_by_key(first).map_or(0, |p| p as BlasInt)
    }
}

pub(super) unsafe fn solve_matrix<T: 'static, W: Number + 'static>(
    order: Layout, up: Uplo, n: usize, nrhs: usize, a: *const T, ld: usize, ipiv: *const BlasInt,
    b: *mut T, ldb: usize, read: unsafe fn(*const T, bool) -> W, write: fn(W) -> T,
) -> BlasInt {
    // SAFETY: caller provides validated factor, pivots, and initialized writable RHS cells.
    unsafe {
        // A lower column-major factor in the working type is solved with where it is.
        let in_place = TypeId::of::<T>() == TypeId::of::<W>() && order == Layout::ColMajor && up == Uplo::Lower;
        let copy;
        let (a, ld) = if in_place && a.cast::<W>().is_aligned() { (a.cast::<W>(), ld) } else {
            copy = packed(n, |i,j| read(a.add(offset(order,index(n,up,i),index(n,up,j),ld)), i == j));
            (copy.as_ptr(), n)
        };
        let piv: Vec<_> = (0..n).map(|i| isize::try_from(ipiv.add(i).read_unaligned()).unwrap_or(0)).collect();
        let mut rhs = vec![W::default(); n*nrhs];
        let rhs_pos = |i,j| offset(order,index(n,up,i),j,ldb);
        for j in 0..nrhs { for i in 0..n { rhs[i+j*n] = read(b.add(rhs_pos(i,j)),false); } }
        if let Err(p) = solve(n, up, a, ld, &piv, &mut rhs) { return p as BlasInt }
        for j in 0..nrhs { for i in 0..n { b.add(rhs_pos(i,j)).write_unaligned(write(rhs[i+j*n])); } }
    }
    0
}

fn offset(order: Layout, i: usize, j: usize, ld: usize) -> usize {
    if order == Layout::RowMajor { i*ld+j } else { j*ld+i }
}

/// Validate the conventional LAPACK query and minimum unblocked workspace.
unsafe fn workspace<T>(work: *mut T, lwork: *const BlasInt, arg: BlasInt, one: T) -> Result<bool, BlasInt> {
    if !given(lwork) { return Err(-arg) }
    // SAFETY: caller supplies readable LWORK and writable WORK(1).
    let n = unsafe { lwork.read_unaligned() };
    if n != -1 && n < 1 { return Err(-arg) }
    if work.is_null() { return Err(1-arg) }
    // SAFETY: writable WORK(1), including for a query.
    unsafe { work.write_unaligned(one) };
    Ok(n == -1)
}

mod entries;

/// A factor read where it lies gives the bits of a copied one, whatever the unread cells hold.
#[cfg(test)]
#[test]
fn a_factor_in_place_solves_like_its_copy() {
    let (n, ld, nrhs) = (19, 22, 3);
    let (mut a, mut piv) = (vec![[f64::NAN; 2]; ld*n], vec![0; n]);
    for j in 0..n {
        for i in j..n { a[i+j*ld] = [((i*i+3*j) % 11) as f64 - 5.0, ((i+2*j) % 5) as f64 - 2.0]; }
        if j % 3 == 0 { a[j+j*ld][0] = 40.0 }
    }
    let b: Vec<Z> = (0..n*nrhs).map(|i| [(i % 7) as f64 - 3.0, (i % 4) as f64]).collect();
    // SAFETY: every buffer holds the extent that its order and leading dimension name.
    unsafe {
        assert_eq!(factor_matrix(Layout::ColMajor, Uplo::Lower, n, a.as_mut_ptr(), ld, piv.as_mut_ptr(), read_z, |x| x), 0);
        assert!(piv.iter().any(|&p| p < 0) && piv.iter().any(|&p| p > 0));
        let mut rows = vec![[f64::NAN; 2]; n*n];
        for j in 0..n { a[j+j*ld][1] = f64::NAN; for i in j..n { rows[i*n+j] = a[i+j*ld]; } }
        let (mut x, mut y) = (b.clone(), (0..n*nrhs).map(|k| b[k / nrhs + k % nrhs * n]).collect::<Vec<_>>());
        assert_eq!(solve_matrix(Layout::ColMajor, Uplo::Lower, n, nrhs, a.as_ptr(), ld, piv.as_ptr(), x.as_mut_ptr(), n, read_z, |x| x), 0);
        assert_eq!(solve_matrix(Layout::RowMajor, Uplo::Lower, n, nrhs, rows.as_ptr(), n, piv.as_ptr(), y.as_mut_ptr(), nrhs, read_z, |x| x), 0);
        for (i, v) in x.iter().enumerate() { assert_eq!(v.map(f64::to_bits), y[i % n * nrhs + i / n].map(f64::to_bits)); }
    }
}
