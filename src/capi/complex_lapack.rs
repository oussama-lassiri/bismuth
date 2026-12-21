use super::*;
use crate::{cgetrf, cgetri, cgetrs, cpotrf, cpotri, cpotrs, zpotrf, zpotri, zpotrs};
fortran_getrf!(cgetrf_, [f32; 2], cgetrf);
fortran_getrs!(cgetrs_, [f32; 2], cgetrs, ctrans);
fortran_getri!(cgetri_, [f32; 2], cgetri, |n| [f32_work_ceil(n), 0.0]);
fortran_gesv!(cgesv_, [f32; 2], cgetrf, cgetrs, CTranspose::NoTrans);

/// Reads optional Fortran scalars and validates them in LAPACK argument order.
/// SAFETY: Each non-null scalar points to a readable, aligned BlasInt.
pub(super) unsafe fn argument(p: *const BlasInt, min: BlasInt, index: BlasInt) -> Result<usize, BlasInt> {
    if p.is_null() { return Err(-index) }
    // SAFETY: caller provides a readable scalar at the non-null pointer.
    let x = unsafe { p.read() };
    if x < min { return Err(-index) }
    usize::try_from(x).map_err(|_| -index)
}

pub(super) fn extent<T>(p: *const T, n: usize, cols: usize, ld: usize, index: BlasInt) -> Result<usize, BlasInt> {
    let len = dims(Layout::ColMajor, n, cols, ld);
    if len != 0 && (p.is_null() || len > isize::MAX as usize / size_of::<T>()) { return Err(-index) }
    Ok(len)
}
/// Runs a checked LAPACK action and writes its status, including negative argument indices.
pub(super) unsafe fn lapack_info(name: Routine, info: *mut BlasInt, action: impl FnOnce() -> Result<BlasInt, BlasInt>) {
    // SAFETY: the caller passes a writable info scalar or null.
    ffi_info(name, info, |info| unsafe { set_info(info, action().unwrap_or_else(|arg| arg)) });
}

macro_rules! complex_pot_matrix {
    ($name:ident, $t:ty, $func:ident, $real_diag:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(up: *const c_char, n: *const BlasInt, a: *mut [$t; 2], lda: *const BlasInt, info: *mut BlasInt) {
            // SAFETY: Fortran ABI supplies each live cell and scalar; POTRF's input diagonal need only be real.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                let u = f_up(rd_ch(up)).ok_or(-1)?;
                let n = argument(n, 0, 2)?;
                let lda = argument(lda, (n as BlasInt).max(1), 4)?;
                if n == 0 { return Ok(0) }
                extent(a, n, n, lda, 3)?;
                if !$real_diag {
                    let mut factor = ColMut::new(a, Some(u), n, n, lda, false);
                    return Ok($func(u, n, factor.slice(), n).map_or_else(|j| (j + 1) as BlasInt, |()| 0));
                }
                let mut factor = vec![[0.0; 2]; n * n];
                for j in 0..n {
                    factor[j * n + j][0] = a.add(j * lda + j).cast::<$t>().read_unaligned();
                    let rows = if u == Uplo::Lower { j + 1..n } else { 0..j };
                    for i in rows { factor[j * n + i] = a.add(j * lda + i).read_unaligned(); }
                }
                let completed = $func(u, n, &mut factor, n).err().unwrap_or(n);
                for j in 0..n {
                    for i in live_rows(Some(u), n, j) {
                        if i.min(j) < completed || (i == j && i == completed) {
                            a.add(j * lda + i).write_unaligned(factor[j * n + i]);
                        }
                    }
                }
                Ok(if completed == n { 0 } else { (completed + 1) as BlasInt })
            }) };
        }
    };
}
macro_rules! complex_pot_solve {
    ($rs:ident, $t:ty, $solve:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $rs(up: *const c_char, n: *const BlasInt, nrhs: *const BlasInt, a: *const [$t; 2], lda: *const BlasInt,
                                     b: *mut [$t; 2], ldb: *const BlasInt, info: *mut BlasInt) {
            // SAFETY: copy only initialized factor cells; after the copy, the RHS can be borrowed or copied independently.
            unsafe { lapack_info(const { routine(stringify!($rs)) }, info, || {
                let u = f_up(rd_ch(up)).ok_or(-1)?;
                let n = argument(n, 0, 2)?;
                let nrhs = argument(nrhs, 0, 3)?;
                let lda = argument(lda, (n as BlasInt).max(1), 5)?;
                let ldb = argument(ldb, (n as BlasInt).max(1), 7)?;
                if n == 0 || nrhs == 0 { return Ok(0) }
                extent(a, n, n, lda, 4)?;
                extent(b, n, nrhs, ldb, 6)?;
                let mut factor = vec![[0.0; 2]; n * n];
                copy_cols(a, lda, factor.as_mut_ptr(), n, Some(u), n, n);
                $solve(u, n, nrhs, &factor, n, ColMut::new(b, None, n, nrhs, ldb, false).slice(), n);
                Ok(0)
            }) };
        }
    };
}

complex_pot_matrix!(cpotrf_, f32, cpotrf, true);
complex_pot_matrix!(zpotrf_, f64, zpotrf, true);
complex_pot_matrix!(cpotri_, f32, cpotri, false);
complex_pot_matrix!(zpotri_, f64, zpotri, false);
complex_pot_solve!(cpotrs_, f32, cpotrs);
complex_pot_solve!(zpotrs_, f64, zpotrs);

macro_rules! fortran_posv {
    ($name:ident, $t:ty, $rf:ident, $rs:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(up: *const c_char, n: *const BlasInt, nrhs: *const BlasInt, a: *mut $t, lda: *const BlasInt,
                                       b: *mut $t, ldb: *const BlasInt, info: *mut BlasInt) {
            // SAFETY: Fortran ABI supplies live cells and scalars. Validate both operands before factorizing.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                f_up(rd_ch(up)).ok_or(-1)?;
                let order = argument(n, 0, 2)?;
                let rhs = argument(nrhs, 0, 3)?;
                let stride_a = argument(lda, (order as BlasInt).max(1), 5)?;
                let stride_b = argument(ldb, (order as BlasInt).max(1), 7)?;
                let na = extent(a, order, order, stride_a, 4)?;
                let nb = extent(b, order, rhs, stride_b, 6)?;
                if overlaps(a, na, b, nb) { return Err(-6) }
                let mut rc = 0;
                $rf(up, n, a, lda, &mut rc);
                if rc == 0 && rhs != 0 { $rs(up, n, nrhs, a, lda, b, ldb, &mut rc); }
                Ok(rc)
            }) };
        }
    };
}
fortran_posv!(sposv_, f32, spotrf_, spotrs_);
fortran_posv!(dposv_, f64, dpotrf_, dpotrs_);
fortran_posv!(cposv_, [f32; 2], cpotrf_, cpotrs_);
fortran_posv!(zposv_, [f64; 2], zpotrf_, zpotrs_);
