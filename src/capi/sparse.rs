//! One-call sparse solver for C and Fortran.
use super::{attempt, dims, BlasInt};
use crate::{iterative::Settings, sparse::Csr};
use core::slice::from_raw_parts;
use std::ffi::c_int;

macro_rules! sparse_solve { ($name:ident, $t:ty, $build:ident) => {
/// Returns 0 if all columns met `tol`, 1 if not, `-i` if argument `i` is wrong, and -99 if the solver failed inside.
#[no_mangle]
pub unsafe extern "C" fn $name(
    n: BlasInt, nrhs: BlasInt, start: *const BlasInt, col: *const BlasInt, val: *const $t, b: *const $t, ldb: BlasInt,
    x: *mut $t, ldx: BlasInt, tol: f64, max_steps: BlasInt, out_steps: *mut BlasInt, out_max_res: *mut f64,
) -> c_int {
    let mut code: c_int = -99;
    attempt(|| {
        let least = n.max(1);
        let wrong = [n < 0, nrhs < 0, start.is_null() || !start.is_aligned(), !col.is_aligned(), !val.is_aligned(), !b.is_aligned(), ldb < least, !x.is_aligned(), ldx < least, !(tol > 0.0 && tol.is_finite()), max_steps < 0];
        if let Some(i) = wrong.iter().position(|&w| w) { code = -1 - i as c_int; return }
        let (n, nrhs, ldb, ldx) = (n as usize, nrhs as usize, ldb as usize, ldx as usize);
        // SAFETY: the caller passes n + 1 numbers in `start`.
        let given = unsafe { from_raw_parts(start, n + 1) };
        let base = given[0];
        if !(0..=1).contains(&base) || given.windows(2).any(|s| s[0] > s[1]) { code = -3; return }
        let stored = (given[n] - base) as usize;
        if stored > 0 && (col.is_null() || val.is_null()) { code = if col.is_null() { -4 } else { -5 }; return }
        let size = [dims(crate::Layout::ColMajor, n, nrhs, ldb), dims(crate::Layout::ColMajor, n, nrhs, ldx)];
        if size[0] > 0 && (b.is_null() || x.is_null()) { code = if b.is_null() { -6 } else { -8 }; return }
        // SAFETY: the pointers are not null, and `start` says that `col` and `val` hold this many entries.
        let (col, val): (&[BlasInt], &[$t]) = if stored > 0 { unsafe { (from_raw_parts(col, stored), from_raw_parts(val, stored)) } } else { (&[], &[]) };
        if col.iter().any(|&c| c < base || (c - base) as usize >= n) { code = -4; return }
        let start: Vec<usize> = given.iter().map(|&s| (s - base) as usize).collect();
        let index = |c: BlasInt| (c - base) as usize;
        let sorted = start.windows(2).all(|s| col[s[0]..s[1]].windows(2).all(|c| c[0] < c[1]));
        let a = if sorted { Csr::new(n, n, start, col.iter().map(|&c| index(c) as u32).collect(), val.to_vec()) } else {
            // Any order, and repeated entries add up.
            let entries: Vec<_> = (0..n).flat_map(|i| (start[i]..start[i + 1]).map(move |e| (i, index(col[e]), val[e]))).collect();
            Csr::$build(n, n, &entries)
        };
        let Ok(a) = a else { code = -4; return };
        let mut rhs = crate::gather(n * nrhs, None);
        // SAFETY: `b` holds nrhs columns of n numbers, ldb apart. They are copied before anything is written to `x`.
        if size[0] > 0 { for l in 0..nrhs { rhs.extend_from_slice(unsafe { from_raw_parts(b.add(l * ldb), n) }) } }
        let (answer, report, _) = a.solve(nrhs, &rhs, &Settings { tol, max_steps: max_steps as usize, whole: false });
        for (l, column) in answer.chunks(n.max(1)).enumerate() {
            // SAFETY: `x` holds nrhs columns of n numbers, ldx apart.
            unsafe { core::ptr::copy_nonoverlapping(column.as_ptr(), x.add(l * ldx), n) }
        }
        // SAFETY: both are null or point to one number.
        unsafe {
            if !out_steps.is_null() { out_steps.write(report.steps as BlasInt) }
            if !out_max_res.is_null() { out_max_res.write(report.residuals.iter().fold(0.0, |m, &r| if r <= m || m.is_nan() { m } else { r })) }
        }
        code = if report.converged { 0 } else { 1 };
    });
    code
}
} }
sparse_solve!(bismuth_dsparse_solve, f64, from_entries);
sparse_solve!(bismuth_zsparse_solve, [f64; 2], from_complex_entries);
