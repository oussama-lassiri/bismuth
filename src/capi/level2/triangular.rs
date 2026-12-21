use super::*;
use super::triangular_ops::*;
use crate::{Diag, Uplo};

macro_rules! triangular {
    ($t:ty, $solve:ident, $solve_f:ident, $multiply:ident, $multiply_f:ident,
        $ops:expr) => {
        const _: () = {
            unsafe fn run(
                order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt,
                a: *const $t, ld: BlasInt, x: *mut $t, inc: BlasInt, solve: bool,
            ) {
                let (Some((rs, cs)), Some((transpose, conjugate)), Some(up), Some(dg)) =
                    (matrix::<$t>(order, n, n, ld), operation(trans), super::super::uplo(up), super::super::diag(dg))
                else { return };
                if (n == 1 && dg == Diag::Unit) || !readable(a) { return }
                let Some(v) = Vector::new(n, x, inc) else { return };
                let (rs, cs) = if transpose { (cs, rs) } else { (rs, cs) };
                let upper = (up == Uplo::Upper) != transpose;
                let n = n as usize;
                // SAFETY: matrix and vector shapes are validated; the matrix offset selects only live cells.
                unsafe { apply(a, x, v, n, n - 1, (upper, dg == Diag::Unit, conjugate, solve), |i, j| i * rs + j * cs, $ops) }
            }

            tri_entrypoints!($t, $solve, $solve_f, true);
            tri_entrypoints!($t, $multiply, $multiply_f, false);
        };
    };
}

macro_rules! tri_entrypoints {
    ($t:ty, $cblas:ident, $fortran:ident, $solve:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, a: *const $t, ld: BlasInt, x: *mut $t, inc: BlasInt,
        ) {
            if bad_triangular(const { routine(stringify!($cblas)) }, order, up, trans, dg, n, None, Some(ld), inc) { return }
            // SAFETY: run validates the shape and accesses only the live cells supplied by the caller.
            unsafe { run(order, up, trans, dg, n, a, ld, x, inc, $solve) }
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            up: *const c_char, trans: *const c_char, dg: *const c_char, n: *const BlasInt,
            a: *const $t, ld: *const BlasInt, x: *mut $t, inc: *const BlasInt,
        ) {
            if ![n, ld, inc].into_iter().all(readable) { return }
            // SAFETY: Fortran caller provides the flag, dimension, and increment pointers.
            unsafe {
                let up = super::super::f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
                let dg = super::super::f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0);
                let trans = f_blas_tr(rd_ch(trans)).unwrap_or(0);
                $cblas(102, up, trans, dg, *n, a, *ld, x, *inc);
            }
        }
    };
}

triangular!(f32, cblas_strsv, strsv_, cblas_strmv, strmv_, REAL32);
triangular!(f64, cblas_dtrsv, dtrsv_, cblas_dtrmv, dtrmv_, REAL64);
triangular!([f32; 2], cblas_ctrsv, ctrsv_, cblas_ctrmv, ctrmv_, COMPLEX32);
triangular!([f64; 2], cblas_ztrsv, ztrsv_, cblas_ztrmv, ztrmv_, COMPLEX64);
