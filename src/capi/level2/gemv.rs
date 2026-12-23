use super::*;

use std::ops::Range;

fn bad_gemv(name: Routine, order: c_int, trans: c_int, m: BlasInt, n: BlasInt,
    ld: BlasInt, ix: BlasInt, iy: BlasInt) -> bool {
    let (m, n) = row_major_pair(order, m, n);
    invalid(name, &[(0, layout(order).is_none()), (1, operation(trans).is_none()),
        (2, m < 0), (3, n < 0), (6, ld < m.max(1)), (8, ix == 0), (11, iy == 0)])
}

/// The caller supplies initialized matrix elements at `offset` for each live row interval.
#[inline]
pub(super) unsafe fn matrix_vector<T: Copy + PartialEq>(
    m: BlasInt, n: BlasInt, alpha: T, beta: T, a: *const T, x: *const T, ix: BlasInt, y: *mut T, iy: BlasInt,
    zero: T, one: T, conjugate: bool, range: impl Fn(usize) -> Range<usize>, offset: impl Fn(usize, usize) -> usize,
    add: impl Fn(T, T) -> T, mul: impl Fn(T, T) -> T, conj: impl Fn(T) -> T,
) {
    if alpha == zero && beta == one { return }
    let Some(vy) = Vector::new(m, y, iy) else { return };
    if alpha == zero {
        // SAFETY: Y's live cells are writable and initialized only when beta is nonzero.
        for i in vy.indices() { unsafe {
            let p = y.add(i);
            p.write_unaligned(if beta == zero { zero } else { mul(beta, p.read_unaligned()) });
        } }
        return
    }
    let Some(vx) = Vector::new(n, x, ix) else { return };
    if !readable(a) { return }
    for (row, i) in vy.indices().enumerate() {
        let mut sum = zero;
        // SAFETY: only initialized A and X cells are read, and only live Y is written.
        unsafe {
            for j in range(row) {
                let value = a.add(offset(row, j)).read_unaligned();
                sum = add(sum, mul(if conjugate { conj(value) } else { value }, x.add(vx.at(j)).read_unaligned()));
            }
            let p = y.add(i);
            let ax = mul(alpha, sum);
            p.write_unaligned(if beta == zero { ax } else if beta == one { add(ax, p.read_unaligned()) } else { add(ax, mul(beta, p.read_unaligned())) });
        }
    }
}

macro_rules! gemv {
    ($t:ty, $mode:ident, $cblas:ident, $fortran:ident, $zero:expr, $one:expr, $add:expr, $mul:expr, $conj:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, trans: c_int, m: BlasInt, n: BlasInt, al: scalar_type!($mode, $t),
            a: *const $t, ld: BlasInt, x: *const $t, ix: BlasInt, be: scalar_type!($mode, $t), y: *mut $t, iy: BlasInt,
        ) {
            if bad_gemv(const { routine(stringify!($cblas)) }, order, trans, m, n, ld, ix, iy) { return }
            let (Some((rs, cs)), Some((transpose, conjugate))) = (matrix::<$t>(order, m, n, ld), operation(trans)) else { return };
            let (m, n, rs, cs) = if transpose { (n, m, cs, rs) } else { (m, n, rs, cs) };
            let (alpha, beta) = (scalar!($mode, al), scalar!($mode, be));
            // SAFETY: the stored matrix extent was checked; only logical elements are addressed.
            unsafe { matrix_vector(m, n, alpha, beta, a, x, ix, y, iy, $zero, $one, conjugate,
                |_| 0..n as usize, |i, j| i * rs + j * cs, $add, $mul, $conj) }
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            trans: *const c_char, m: *const BlasInt, n: *const BlasInt, al: *const $t, a: *const $t, ld: *const BlasInt,
            x: *const $t, ix: *const BlasInt, be: *const $t, y: *mut $t, iy: *const BlasInt,
        ) {
            if ![m, n, ld, ix, iy].into_iter().all(readable) { return }
            // SAFETY: Fortran caller provides the flag, dimension, and increment pointers.
            let (m, n, ld, ix, iy, trans) = unsafe { (*m, *n, *ld, *ix, *iy, f_blas_tr(rd_ch(trans)).unwrap_or(0)) };
            if bad_gemv(const { routine(stringify!($fortran)) }, 102, trans, m, n, ld, ix, iy) { return }
            if m <= 0 || n <= 0 { return }
            let (al, be) = (forward!($mode, al), forward!($mode, be));
            // SAFETY: operands are passed through to the validated column-major CBLAS entry point.
            unsafe { $cblas(102, trans, m, n, al, a, ld, x, ix, be, y, iy) }
        }
    };
}

gemv!(f32, val, cblas_sgemv, sgemv_, 0.0, 1.0, |a, b| a + b, |a, b| a * b, |a| a);
gemv!(f64, val, cblas_dgemv, dgemv_, 0.0, 1.0, |a, b| a + b, |a, b| a * b, |a| a);
gemv!([f32; 2], ptr, cblas_cgemv, cgemv_, [0.0; 2], [1.0, 0.0], complex_add!(f32), complex_mul!(f32), complex_conj!(f32));
gemv!([f64; 2], ptr, cblas_zgemv, zgemv_, [0.0; 2], [1.0, 0.0], complex_add!(f64), complex_mul!(f64), complex_conj!(f64));
