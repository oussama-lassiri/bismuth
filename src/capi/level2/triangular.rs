//! Products with triangular matrices, and solves, in dense, packed and band storage.
use super::*;
use super::triangle::{Shape, Triangle};
use super::super::{diag, f_flag, uplo};
use crate::Diag;

#[allow(clippy::too_many_arguments)]
fn bad_triangular(name: Routine, order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, shape: Shape, inc: BlasInt) -> bool {
    let (bad_k, ld_arg, bad_ld, inc_arg) = match shape {
        Shape::Dense(ld) => (false, 6, ld < n.max(1), 8),
        Shape::Packed => (false, 0, false, 7),
        Shape::Banded(k, ld) => (k < 0, 7, ld <= k, 9),
    };
    invalid(name, &[(0, layout(order).is_none()), (1, uplo(up).is_none()), (2, operation(trans).is_none()),
        (3, diag(dg).is_none()), (4, n < 0), (5, bad_k), (ld_arg, bad_ld), (inc_arg, inc == 0)])
}

/// `x = op(A) x`, or the solution of `op(A) x = b` in place of `b`.
/// # Safety
/// The vector and the stored triangle are initialized; a unit diagonal and what lies outside the band need not be.
#[allow(clippy::too_many_arguments)]
unsafe fn apply<T: Scalar>(order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, shape: Shape, a: *const T, x: *mut T, inc: BlasInt, solve: bool) {
    let (Some((transpose, conjugate)), Some(dg), Some(tri)) = (operation(trans), diag(dg), Triangle::new::<T>(order, up, n, shape)) else { return };
    let unit = dg == Diag::Unit;
    if (tri.n == 1 && unit) || !readable(a) { return }
    let Some(v) = Vector::new(n, x, inc) else { return };
    let (x, step) = v.line_mut(x);
    // The lines of the storage are rows or columns of op(A). A row takes the sum of what other elements add to its own,
    // a column adds its element to the others. Every element is used before the product, or after the solve, replaces it.
    let rows = tri.row_major != transpose;
    let upward = (tri.upper != rows) == solve;
    for k in 0..tri.n {
        let j = if upward { tri.n - 1 - k } else { k };
        let (off, start) = tri.line(j);
        // SAFETY: the triangle and the vector were validated; only stored elements and live vector cells are used.
        unsafe {
            let (line, others) = ((a.wrapping_add(start + off.start), 1), (x.wrapping_offset(off.start as isize * step), step));
            let diagonal = || { let d = a.add(start + j).read_unaligned(); if conjugate { d.conj() } else { d } };
            let p = x.offset(j as isize * step);
            let mut value = p.read_unaligned();
            if rows {
                if !solve && !unit { value = diagonal().mul(value) }
                let others = (others.0.cast_const(), step);
                value = match (solve, conjugate) {
                    (false, false) => sum(value, off.len(), line, others, T::mul),
                    (false, true) => sum(value, off.len(), line, others, |a, x| a.conj().mul(x)),
                    (true, false) => sum(value, off.len(), line, others, |a, x| a.mul(x).neg()),
                    (true, true) => sum(value, off.len(), line, others, |a, x| a.conj().mul(x).neg()),
                };
                if solve && !unit { value = value.div(diagonal()) }
            } else {
                if solve && !unit { value = value.div(diagonal()) }
                add_scaled(off.len(), if solve { value.neg() } else { value }, conjugate, line, others);
                if !solve && !unit { value = diagonal().mul(value) }
            }
            p.write_unaligned(value);
        }
    }
}

macro_rules! triangular {
    ($variant:ident [$($k:ident)?] [$($ld:ident)?], $cblas:ident, $fortran:ident, $t:ty, $solve:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, $($k: BlasInt,)? a: *const $t, $($ld: BlasInt,)? x: *mut $t, inc: BlasInt,
        ) {
            let shape = shape!($variant $(, $k)? $(, $ld)?);
            if bad_triangular(const { routine(stringify!($cblas)) }, order, up, trans, dg, n, shape, inc) { return }
            // SAFETY: apply validates the shape and accesses only the live cells supplied by the caller.
            unsafe { apply(order, up, trans, dg, n, shape, a, x, inc, $solve) }
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            up: *const c_char, trans: *const c_char, dg: *const c_char, n: *const BlasInt, $($k: *const BlasInt,)?
            a: *const $t, $($ld: *const BlasInt,)? x: *mut $t, inc: *const BlasInt,
        ) {
            if ![n, inc $(, $k)? $(, $ld)?].into_iter().all(given) { return }
            // SAFETY: Fortran caller provides the flags, dimensions and increment by reference.
            unsafe {
                let up = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
                let dg = f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0);
                let trans = f_blas_tr(rd_ch(trans)).unwrap_or(0);
                $cblas(102, up, trans, dg, *n, $(*$k,)? a, $(*$ld,)? x, *inc);
            }
        }
    };
}

triangular!(dense [] [ld], cblas_strmv, strmv_, f32, false);
triangular!(dense [] [ld], cblas_strsv, strsv_, f32, true);
triangular!(dense [] [ld], cblas_dtrmv, dtrmv_, f64, false);
triangular!(dense [] [ld], cblas_dtrsv, dtrsv_, f64, true);
triangular!(dense [] [ld], cblas_ctrmv, ctrmv_, [f32; 2], false);
triangular!(dense [] [ld], cblas_ctrsv, ctrsv_, [f32; 2], true);
triangular!(dense [] [ld], cblas_ztrmv, ztrmv_, [f64; 2], false);
triangular!(dense [] [ld], cblas_ztrsv, ztrsv_, [f64; 2], true);
triangular!(packed [] [], cblas_stpmv, stpmv_, f32, false);
triangular!(packed [] [], cblas_stpsv, stpsv_, f32, true);
triangular!(packed [] [], cblas_dtpmv, dtpmv_, f64, false);
triangular!(packed [] [], cblas_dtpsv, dtpsv_, f64, true);
triangular!(packed [] [], cblas_ctpmv, ctpmv_, [f32; 2], false);
triangular!(packed [] [], cblas_ctpsv, ctpsv_, [f32; 2], true);
triangular!(packed [] [], cblas_ztpmv, ztpmv_, [f64; 2], false);
triangular!(packed [] [], cblas_ztpsv, ztpsv_, [f64; 2], true);
triangular!(band [k] [ld], cblas_stbmv, stbmv_, f32, false);
triangular!(band [k] [ld], cblas_stbsv, stbsv_, f32, true);
triangular!(band [k] [ld], cblas_dtbmv, dtbmv_, f64, false);
triangular!(band [k] [ld], cblas_dtbsv, dtbsv_, f64, true);
triangular!(band [k] [ld], cblas_ctbmv, ctbmv_, [f32; 2], false);
triangular!(band [k] [ld], cblas_ctbsv, ctbsv_, [f32; 2], true);
triangular!(band [k] [ld], cblas_ztbmv, ztbmv_, [f64; 2], false);
triangular!(band [k] [ld], cblas_ztbsv, ztbsv_, [f64; 2], true);
