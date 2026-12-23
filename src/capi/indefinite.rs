use super::*;
use super::complex_lapack::{argument, extent, lapack_info};
use super::eigen::{read_c, read_d, read_s, read_z};
use crate::indefinite::{factor, index, packed, solve};
use crate::number::{Number, Z};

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
        for (i,p) in piv.into_iter().enumerate() { ipiv.add(i).write_unaligned(p as BlasInt); }
        status.err().map_or(0, |p| p as BlasInt)
    }
}

pub(super) unsafe fn solve_matrix<T, W: Number>(
    order: Layout, up: Uplo, n: usize, nrhs: usize, a: *const T, ld: usize, ipiv: *const BlasInt,
    b: *mut T, ldb: usize, read: unsafe fn(*const T, bool) -> W, write: fn(W) -> T,
) -> BlasInt {
    // SAFETY: caller provides validated factor, pivots, and initialized writable RHS cells.
    unsafe {
        let a = packed(n, |i,j| read(a.add(offset(order,index(n,up,i),index(n,up,j),ld)), i == j));
        let piv: Vec<_> = (0..n).map(|i| isize::try_from(ipiv.add(i).read_unaligned()).unwrap_or(0)).collect();
        let mut rhs = vec![W::default(); n*nrhs];
        let rhs_pos = |i,j| offset(order,index(n,up,i),j,ldb);
        for j in 0..nrhs { for i in 0..n { rhs[i+j*n] = read(b.add(rhs_pos(i,j)),false); } }
        if let Err(p) = solve(n, up, &a, &piv, &mut rhs) { return p as BlasInt }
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
