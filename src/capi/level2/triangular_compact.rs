use super::*;
use super::triangular_ops::*;
use super::triangular_storage::{Compact, TriStorage};
use crate::{Diag, Uplo};
use crate::capi::{diag, f_flag, uplo};

#[inline]
unsafe fn compact<T: Copy>(
    order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, a: *const T, x: *mut T,
    inc: BlasInt, storage: Compact, solve: bool, ops: TriOps<T>,
) {
    let (Some((transpose, conjugate)), Some(up), Some(dg)) = (operation(trans), uplo(up), diag(dg)) else { return };
    if n <= 0 || (n == 1 && dg == Diag::Unit) || !readable(a) { return }
    let Some(v) = Vector::new(n, x, inc) else { return };
    let n = n as usize;
    let upper = up == Uplo::Upper;
    let Some(matrix) = TriStorage::new::<T>(order, n, upper, transpose, storage) else { return };
    // SAFETY: vector and matrix extents were validated; only elements in the stored band are accessed.
    unsafe { apply(a, x, v, n, matrix.width(), (upper != transpose, dg == Diag::Unit, conjugate, solve), |i, j| matrix.at(i, j), ops) };
}

unsafe fn fortran_flags(up: *const c_char, trans: *const c_char, dg: *const c_char) -> (c_int, c_int, c_int) {
    // SAFETY: the caller passes readable Fortran character arguments; null is mapped to invalid flags.
    unsafe { (f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0),
        f_blas_tr(rd_ch(trans)).unwrap_or(0), f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0)) }
}

macro_rules! band {
    ($t:ty, $cblas:ident, $fortran:ident, $solve:expr, $ops:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, k: BlasInt, a: *const $t,
            ld: BlasInt, x: *mut $t, inc: BlasInt,
        ) {
            if bad_triangular(const { routine(stringify!($cblas)) }, order, up, trans, dg, n, Some(k), Some(ld), inc) { return }
            // SAFETY: compact validates the storage supplied by the caller before accessing cells.
            unsafe { compact(order, up, trans, dg, n, a, x, inc, Compact::Band { k, ld }, $solve, $ops) };
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            up: *const c_char, trans: *const c_char, dg: *const c_char, n: *const BlasInt, k: *const BlasInt,
            a: *const $t, ld: *const BlasInt, x: *mut $t, inc: *const BlasInt,
        ) {
            if ![n, k, ld, inc].into_iter().all(readable) { return }
            // SAFETY: the Fortran caller provides the flags and dimensions by reference.
            unsafe {
                let (up, trans, dg) = fortran_flags(up, trans, dg);
                $cblas(102, up, trans, dg, *n, *k, a, *ld, x, *inc);
            }
        }
    };
}

macro_rules! packed {
    ($t:ty, $cblas:ident, $fortran:ident, $solve:expr, $ops:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, a: *const $t, x: *mut $t, inc: BlasInt,
        ) {
            if bad_triangular(const { routine(stringify!($cblas)) }, order, up, trans, dg, n, None, None, inc) { return }
            // SAFETY: compact validates the storage supplied by the caller before accessing cells.
            unsafe { compact(order, up, trans, dg, n, a, x, inc, Compact::Packed, $solve, $ops) };
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            up: *const c_char, trans: *const c_char, dg: *const c_char, n: *const BlasInt, a: *const $t,
            x: *mut $t, inc: *const BlasInt,
        ) {
            if ![n, inc].into_iter().all(readable) { return }
            // SAFETY: the Fortran caller provides the flags and dimensions by reference.
            unsafe {
                let (up, trans, dg) = fortran_flags(up, trans, dg);
                $cblas(102, up, trans, dg, *n, a, x, *inc);
            }
        }
    };
}

band!(f32, cblas_stbmv, stbmv_, false, REAL32);
band!(f32, cblas_stbsv, stbsv_, true, REAL32);
band!(f64, cblas_dtbmv, dtbmv_, false, REAL64);
band!(f64, cblas_dtbsv, dtbsv_, true, REAL64);
band!([f32; 2], cblas_ctbmv, ctbmv_, false, COMPLEX32);
band!([f32; 2], cblas_ctbsv, ctbsv_, true, COMPLEX32);
band!([f64; 2], cblas_ztbmv, ztbmv_, false, COMPLEX64);
band!([f64; 2], cblas_ztbsv, ztbsv_, true, COMPLEX64);
packed!(f32, cblas_stpmv, stpmv_, false, REAL32);
packed!(f32, cblas_stpsv, stpsv_, true, REAL32);
packed!(f64, cblas_dtpmv, dtpmv_, false, REAL64);
packed!(f64, cblas_dtpsv, dtpsv_, true, REAL64);
packed!([f32; 2], cblas_ctpmv, ctpmv_, false, COMPLEX32);
packed!([f32; 2], cblas_ctpsv, ctpsv_, true, COMPLEX32);
packed!([f64; 2], cblas_ztpmv, ztpmv_, false, COMPLEX64);
packed!([f64; 2], cblas_ztpsv, ztpsv_, true, COMPLEX64);
