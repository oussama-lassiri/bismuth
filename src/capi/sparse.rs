//! One-call sparse solver for C and Fortran.
use super::{attempt, col_ref, dims, BlasInt};
use crate::{iterative::Settings, sparse::Csr};
use std::{borrow::Cow, ffi::c_int};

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
        // Column numbers are kept in 32 bits, and no array may be larger than the memory a pointer can reach.
        let most = isize::MAX as usize / size_of::<$t>();
        let [rows, sides] = [n, nrhs].map(|v| v.max(0) as usize);
        let far = |ld: BlasInt| dims(crate::Layout::ColMajor, rows, sides, ld.max(0) as usize) > most;
        let wrong = [(1, n < 0 || rows > u32::MAX as usize), (2, nrhs < 0 || rows.checked_mul(sides).is_none_or(|k| k > most)), (3, start.is_null()),
            (7, ldb < least || far(ldb)), (9, ldx < least || far(ldx)), (10, !(tol > 0.0 && tol.is_finite())), (11, max_steps < 0)];
        if let Some((i, _)) = wrong.iter().find(|w| w.1) { code = -i; return }
        let (n, nrhs, ldb, ldx) = (n as usize, nrhs as usize, ldb as usize, ldx as usize);
        // SAFETY: the caller passes n + 1 numbers in `start`.
        let given = unsafe { col_ref(start, n + 1, 1, n + 1) };
        let base = given[0];
        if !(0..=1).contains(&base) || given.windows(2).any(|s| s[0] > s[1]) { code = -3; return }
        let stored = (given[n] - base) as usize;
        if stored > most.min(isize::MAX as usize / size_of::<BlasInt>()) { code = -3; return }
        if stored > 0 && (col.is_null() || val.is_null()) { code = if col.is_null() { -4 } else { -5 }; return }
        let size = [dims(crate::Layout::ColMajor, n, nrhs, ldb), dims(crate::Layout::ColMajor, n, nrhs, ldx)];
        if size[0] > 0 && (b.is_null() || x.is_null()) { code = if b.is_null() { -6 } else { -8 }; return }
        // SAFETY: the pointers are not null, and `start` says that `col` and `val` hold this many entries.
        let (col, val): (Cow<[BlasInt]>, Cow<[$t]>) = if stored > 0 { unsafe { (col_ref(col, stored, 1, stored), col_ref(val, stored, 1, stored)) } } else { Default::default() };
        let (col, val) = (&*col, &*val);
        if col.iter().any(|&c| c < base || (c - base) as usize >= n) { code = -4; return }
        let start: Vec<usize> = crate::gather(n + 1, given.iter().map(|&s| (s - base) as usize));
        let index = |c: BlasInt| (c - base) as usize;
        let sorted = start.windows(2).all(|s| col[s[0]..s[1]].windows(2).all(|c| c[0] < c[1]));
        let a = if sorted { Csr::new(n, n, start, crate::gather(stored, col.iter().map(|&c| index(c) as u32)), crate::gather(stored, val.iter().copied())) } else {
            // Any order, and repeated entries add up.
            let entries = crate::gather(stored, (0..n).flat_map(|i| (start[i]..start[i + 1]).map(move |e| (i, index(col[e]), val[e]))));
            Csr::$build(n, n, &entries)
        };
        let Ok(a) = a else { code = -4; return };
        let mut rhs = crate::gather(n * nrhs, None);
        // SAFETY: `b` holds nrhs columns of n numbers, ldb apart. They are copied before anything is written to `x`.
        if size[0] > 0 { for l in 0..nrhs { rhs.extend_from_slice(&unsafe { col_ref(b.add(l * ldb), n, 1, n) }) } }
        let (answer, report, _) = a.solve(nrhs, &rhs, &Settings { tol, max_steps: max_steps as usize, whole: false });
        for (l, column) in answer.chunks(n.max(1)).enumerate() {
            // SAFETY: `x` holds nrhs columns of n numbers, ldx apart.
            unsafe { core::ptr::copy_nonoverlapping(column.as_ptr().cast::<u8>(), x.add(l * ldx).cast(), size_of_val(column)) }
        }
        // SAFETY: both are null or point to one number.
        unsafe {
            if !out_steps.is_null() { out_steps.write_unaligned(report.steps as BlasInt) }
            if !out_max_res.is_null() { out_max_res.write_unaligned(report.residuals.iter().fold(0.0, |m, &r| if r <= m || m.is_nan() { m } else { r })) }
        }
        code = if report.converged { 0 } else { 1 };
    });
    code
}
} }
sparse_solve!(bismuth_dsparse_solve, f64, from_entries);
sparse_solve!(bismuth_zsparse_solve, [f64; 2], from_complex_entries);

#[test]
fn sizes_beyond_any_memory_are_illegal_arguments() {
    let (start, col, val, b, mut x) = ([0 as BlasInt, 1], [0 as BlasInt], [2.0f64], [6.0f64], [0.0f64]);
    let mut solve = |n: BlasInt, nrhs: BlasInt, ldb: BlasInt, ldx: BlasInt| {
        // SAFETY: one equation; larger sizes are refused before any array is read.
        let code = unsafe { bismuth_dsparse_solve(n, nrhs, start.as_ptr(), col.as_ptr(), val.as_ptr(), b.as_ptr(), ldb, x.as_mut_ptr(), ldx, 1e-10, 9,
            std::ptr::null_mut(), std::ptr::null_mut()) };
        (code, x[0])
    };
    let most = BlasInt::MAX;
    assert_eq!(solve(1, 1, 1, 1), (0, 3.0));
    #[cfg(not(feature = "ilp64"))]
    assert_eq!([solve(most, most, most, most).0, solve(1, most, most, 1).0, solve(1, most, 1, most).0], [-2, -7, -9]);
    #[cfg(feature = "ilp64")]
    {
        assert_eq!([solve(most, 1, most, most).0, solve(1 << 32, 1, 1 << 32, 1 << 32).0], [-1, -1]); // no row is lost in 32 bits
        assert_eq!([solve(1 << 31, 1 << 33, most, most).0, solve(1, most, 1, 1).0], [-2, -2]);
        assert_eq!([solve(1, 3, most, 1).0, solve(1, 3, 1, most).0], [-7, -9]);
        // SAFETY: the number of entries is refused before they are read.
        let many = unsafe { bismuth_dsparse_solve(1, 1, [0, most].as_ptr(), col.as_ptr(), val.as_ptr(), b.as_ptr(), 1, [0.0].as_mut_ptr(), 1, 1e-10, 9,
            std::ptr::null_mut(), std::ptr::null_mut()) };
        assert_eq!(many, -3);
    }
}
