use super::*;
use super::gemv::matrix_vector;

fn bad_gbmv(name: Routine, order: c_int, trans: c_int, m: BlasInt, n: BlasInt,
    kl: BlasInt, ku: BlasInt, ld: BlasInt, ix: BlasInt, iy: BlasInt) -> bool {
    let (m, n) = row_major_pair(order, m, n);
    let (kl, ku) = row_major_pair(order, kl, ku);
    let band = kl as i128 + ku as i128 + 1;
    invalid(name, &[(0, layout(order).is_none()), (1, operation(trans).is_none()),
        (2, m < 0), (3, n < 0), (4, kl < 0), (5, ku < 0), (8, (ld as i128) < band),
        (10, ix == 0), (13, iy == 0)])
}

macro_rules! gbmv {
    ($t:ty, $mode:ident, $cblas:ident, $fortran:ident, $zero:expr, $one:expr, $add:expr, $mul:expr, $conj:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, trans: c_int, m: BlasInt, n: BlasInt, kl: BlasInt, ku: BlasInt, al: scalar_type!($mode, $t),
            a: *const $t, ld: BlasInt, x: *const $t, ix: BlasInt, be: scalar_type!($mode, $t), y: *mut $t, iy: BlasInt,
        ) {
            if bad_gbmv(const { routine(stringify!($cblas)) }, order, trans, m, n, kl, ku, ld, ix, iy) { return }
            let (Some(lay), Some((transpose, conjugate))) = (layout(order), operation(trans)) else { return };
            if m <= 0 || n <= 0 { return }
            let [Ok(ld), Ok(kl), Ok(ku), Ok(rows), Ok(cols)] = [ld, kl, ku, m, n].map(usize::try_from) else { return };
            let Some(band) = kl.checked_add(ku).and_then(|k| k.checked_add(1)) else { return };
            let (stored_cols, stored_upper) = if lay == Layout::RowMajor { (rows, kl) } else { (cols, ku) };
            if !valid_extent::<$t>(band, stored_cols, ld) { return }
            let (m, n, lower, upper) = if transpose { (n, m, ku, kl) } else { (m, n, kl, ku) };
            let alpha = scalar!($mode, al);
            let beta = scalar!($mode, be);
            let range = |i: usize| i.saturating_sub(lower)..(n as usize).min(i.saturating_add(upper).saturating_add(1));
            let offset = |i: usize, j: usize| {
                let (i, j) = if transpose != (lay == Layout::RowMajor) { (j, i) } else { (i, j) };
                let within = if i >= j { stored_upper + (i - j) } else { stored_upper - (j - i) };
                j * ld + within
            };
            // SAFETY: the band extent is validated and the offsets refer only to stored band entries.
            unsafe { matrix_vector(m, n, alpha, beta, a, x, ix, y, iy, $zero, $one, conjugate,
                range, offset, $add, $mul, $conj) };
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            trans: *const c_char, m: *const BlasInt, n: *const BlasInt, kl: *const BlasInt, ku: *const BlasInt,
            al: *const $t, a: *const $t, ld: *const BlasInt, x: *const $t, ix: *const BlasInt,
            be: *const $t, y: *mut $t, iy: *const BlasInt,
        ) {
            if ![m, n, kl, ku, ld, ix, iy].into_iter().all(readable) { return }
            // SAFETY: Fortran callers pass readable flags, dimensions, and increments by reference.
            let (m, n, kl, ku, ld, ix, iy, trans) = unsafe { (*m, *n, *kl, *ku, *ld, *ix, *iy, f_blas_tr(rd_ch(trans)).unwrap_or(0)) };
            if bad_gbmv(const { routine(stringify!($fortran)) }, 102, trans, m, n, kl, ku, ld, ix, iy) { return }
            if m <= 0 || n <= 0 { return }
            let (al, be) = (forward!($mode, al), forward!($mode, be));
            // SAFETY: column-major CBLAS validates the structures supplied by the Fortran caller.
            unsafe { $cblas(102, trans, m, n, kl, ku, al, a, ld, x, ix, be, y, iy) };
        }
    };
}

gbmv!(f32, val, cblas_sgbmv, sgbmv_, 0.0, 1.0, |a, b| a + b, |a, b| a * b, |a| a);
gbmv!(f64, val, cblas_dgbmv, dgbmv_, 0.0, 1.0, |a, b| a + b, |a, b| a * b, |a| a);
gbmv!([f32; 2], ptr, cblas_cgbmv, cgbmv_, [0.0; 2], [1.0, 0.0], complex_add!(f32), complex_mul!(f32), complex_conj!(f32));
gbmv!([f64; 2], ptr, cblas_zgbmv, zgbmv_, [0.0; 2], [1.0, 0.0], complex_add!(f64), complex_mul!(f64), complex_conj!(f64));
