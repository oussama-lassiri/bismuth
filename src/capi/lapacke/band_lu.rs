use super::*;
use super::band_storage::BandMatrix;
use crate::capi::band_lu::*;

macro_rules! interface_pair {
    ($high:ident, $work:ident, $run:ident, [$($arg:ident: $ty:ty),*]) => {
        #[no_mangle] pub unsafe extern "C" fn $high($($arg: $ty),*) -> BlasInt {
            // SAFETY: delegates the LAPACKE input contracts to the shared implementation.
            unsafe { $run(true, $($arg),*) }
        }
        #[no_mangle] pub unsafe extern "C" fn $work($($arg: $ty),*) -> BlasInt {
            // SAFETY: delegates the LAPACKE input contracts to the shared implementation.
            unsafe { $run(false, $($arg),*) }
        }
    };
}

macro_rules! band_lu {
    ($t:ty, $nan:expr, $trf:ident, $trs:ident, $sv:ident,
        $trf_high:ident, $trf_work:ident, $trs_high:ident, $trs_work:ident, $sv_high:ident, $sv_work:ident) => {
        const _: () = {
            unsafe fn factor(high: bool, layout: c_int, m: BlasInt, n: BlasInt, kl: BlasInt, ku: BlasInt,
                ab: *mut $t, ldab: BlasInt, piv: *mut BlasInt) -> BlasInt {
                run(const { routine(stringify!($trf)) }, || {
                    let layout = checked_layout(layout)?;
                    nonnegative(&[(m, -2), (n, -3), (kl, -4), (ku, -5)])?;
                    let a = BandMatrix::new(ab, layout, [m, n, kl, ku], ldab, -6)?;
                    // SAFETY: reads only the original band; store writes the returned factor band.
                    unsafe {
                        if high { a.scan(false, $nan)? }
                        let (copy, ptr, ld) = a.col(false)?;
                        let mut info = 0;
                        $trf(&m, &n, &kl, &ku, ptr, &ld, piv, &mut info);
                        if info >= 0 { a.store(&copy) }
                        Ok(shifted(info))
                    }
                })
            }

            unsafe fn solve(high: bool, layout: c_int, trans: c_char, n: BlasInt, kl: BlasInt, ku: BlasInt, nrhs: BlasInt,
                ab: *const $t, ldab: BlasInt, piv: *const BlasInt, b: *mut $t, ldb: BlasInt) -> BlasInt {
                run(const { routine(stringify!($trs)) }, || {
                    let layout = checked_layout(layout)?;
                    f_tr((trans as u8).to_ascii_uppercase()).ok_or(-2)?;
                    nonnegative(&[(n, -3), (kl, -4), (ku, -5), (nrhs, -6)])?;
                    let a = BandMatrix::new(ab, layout, [n, n, kl, ku], ldab, -7)?;
                    let b = Matrix::new(b, layout, (n, nrhs), ldb, -11)?;
                    // SAFETY: band factors and RHS live cells are provided by the caller.
                    unsafe {
                        if high { a.scan(true, $nan)?; b.check_nan(None, None, $nan)? }
                        let (_a, ap, ald) = a.col(true)?;
                        let (rhs, bp) = b.col(None, None)?;
                        let mut info = 0;
                        $trs(&trans, &n, &kl, &ku, &nrhs, ap, &ald, piv, bp, &b.col_ld(), &mut info);
                        if info == 0 { b.store(&rhs, None, None) }
                        Ok(shifted(info))
                    }
                })
            }

            unsafe fn driver(high: bool, layout: c_int, n: BlasInt, kl: BlasInt, ku: BlasInt, nrhs: BlasInt,
                ab: *mut $t, ldab: BlasInt, piv: *mut BlasInt, b: *mut $t, ldb: BlasInt) -> BlasInt {
                run(const { routine(stringify!($sv)) }, || {
                    let layout = checked_layout(layout)?;
                    nonnegative(&[(n, -2), (kl, -3), (ku, -4), (nrhs, -5)])?;
                    let a = BandMatrix::new(ab, layout, [n, n, kl, ku], ldab, -6)?;
                    let b = Matrix::new(b, layout, (n, nrhs), ldb, -10)?;
                    // SAFETY: band and RHS live cells are provided by the caller.
                    unsafe {
                        if high { a.scan(false, $nan)?; b.check_nan(None, None, $nan)? }
                        let (copy, ap, ald) = a.col(false)?;
                        let (rhs, bp) = b.col(None, None)?;
                        let mut info = 0;
                        $sv(&n, &kl, &ku, &nrhs, ap, &ald, piv, bp, &b.col_ld(), &mut info);
                        if info >= 0 { a.store(&copy) }
                        if info == 0 { b.store(&rhs, None, None) }
                        Ok(shifted(info))
                    }
                })
            }

            interface_pair!($trf_high, $trf_work, factor, [layout: c_int, m: BlasInt, n: BlasInt, kl: BlasInt, ku: BlasInt,
                ab: *mut $t, ldab: BlasInt, piv: *mut BlasInt]);
            interface_pair!($trs_high, $trs_work, solve, [layout: c_int, trans: c_char, n: BlasInt, kl: BlasInt, ku: BlasInt,
                nrhs: BlasInt, ab: *const $t, ldab: BlasInt, piv: *const BlasInt, b: *mut $t, ldb: BlasInt]);
            interface_pair!($sv_high, $sv_work, driver, [layout: c_int, n: BlasInt, kl: BlasInt, ku: BlasInt, nrhs: BlasInt,
                ab: *mut $t, ldab: BlasInt, piv: *mut BlasInt, b: *mut $t, ldb: BlasInt]);
        };
    };
}

band_lu!(f32, f32::is_nan, sgbtrf_, sgbtrs_, sgbsv_, LAPACKE_sgbtrf, LAPACKE_sgbtrf_work, LAPACKE_sgbtrs, LAPACKE_sgbtrs_work, LAPACKE_sgbsv, LAPACKE_sgbsv_work);
band_lu!(f64, f64::is_nan, dgbtrf_, dgbtrs_, dgbsv_, LAPACKE_dgbtrf, LAPACKE_dgbtrf_work, LAPACKE_dgbtrs, LAPACKE_dgbtrs_work, LAPACKE_dgbsv, LAPACKE_dgbsv_work);
band_lu!([f32; 2], |z: [f32; 2]| z[0].is_nan() || z[1].is_nan(), cgbtrf_, cgbtrs_, cgbsv_, LAPACKE_cgbtrf, LAPACKE_cgbtrf_work, LAPACKE_cgbtrs, LAPACKE_cgbtrs_work, LAPACKE_cgbsv, LAPACKE_cgbsv_work);
band_lu!([f64; 2], |z: [f64; 2]| z[0].is_nan() || z[1].is_nan(), zgbtrf_, zgbtrs_, zgbsv_, LAPACKE_zgbtrf, LAPACKE_zgbtrf_work, LAPACKE_zgbtrs, LAPACKE_zgbtrs_work, LAPACKE_zgbsv, LAPACKE_zgbsv_work);
