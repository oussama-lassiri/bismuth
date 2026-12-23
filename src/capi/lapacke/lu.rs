use super::*;
use super::super::complex_lapack::{cgesv_, cgetrf_, cgetri_, cgetrs_};

macro_rules! lu_entries {
    ($t:ty, $nan:expr, $rf:ident, $rs:ident, $ri:ident, $sv:ident,
     $getrf:ident, $getrf_work:ident, $getrs:ident, $getrs_work:ident,
     $getri:ident, $getri_work:ident, $gesv:ident, $gesv_work:ident) => {
        lapacke_entry!($getrf, $getrf_work, |high, layout, m: BlasInt, n: BlasInt, a: *mut $t, lda: BlasInt, piv: *mut BlasInt| {
            let layout = checked_layout(layout)?;
            nonnegative(&[(m, -2), (n, -3)])?;
            let a = Matrix::new(a, layout, (m, n), lda, -5)?;
            if m == 0 || n == 0 { return Ok(0) }
            if piv.is_null() { return Err(-6) }
            let mut info = 0;
            // SAFETY: LAPACKE provides the live A cells and min(m,n) writable pivot entries.
            unsafe {
                if high { a.check_nan(None, None, $nan)?; }
                let (copy, ap) = a.col(None, None)?;
                $rf(&m, &n, ap, &a.col_ld(), piv, &mut info);
                if info >= 0 { a.store(&copy, None, None); }
            }
            Ok(shifted(info))
        });

        lapacke_entry!($getrs, $getrs_work, |high, layout, trans: c_char, n: BlasInt, r: BlasInt,
                    a: *const $t, lda: BlasInt, piv: *const BlasInt, b: *mut $t, ldb: BlasInt| {
            let layout = checked_layout(layout)?;
            f_tr((trans as u8).to_ascii_uppercase()).ok_or(-2)?;
            nonnegative(&[(n, -3), (r, -4)])?;
            let a = Matrix::new(a, layout, (n, n), lda, -6)?;
            let b = Matrix::new(b, layout, (n, r), ldb, -9)?;
            let mut info = 0;
            // SAFETY: LAPACKE provides readable A/pivots and writable initialized RHS.
            unsafe {
                if high { a.check_nan(None, None, $nan)?; b.check_nan(None, None, $nan)?; }
                if n == 0 || r == 0 { return Ok(0) }
                let (_keep_a, ap) = a.col(None, None)?;
                let (copy, bp) = b.col(None, None)?;
                $rs(&trans, &n, &r, ap, &a.col_ld(), piv, bp, &b.col_ld(), &mut info);
                if info == 0 { b.store(&copy, None, None); }
            }
            Ok(shifted(info))
        });

        #[no_mangle]
        pub unsafe extern "C" fn $getri(layout: c_int, n: BlasInt, a: *mut $t, lda: BlasInt, piv: *const BlasInt) -> BlasInt {
            run(const { routine(stringify!($ri)) }, || {
                let order = checked_layout(layout)?;
                nonnegative(&[(n, -2)])?;
                let matrix = Matrix::new(a, order, (n, n), lda, -4)?;
                // SAFETY: LAPACKE provides initialized live matrix cells and pivots.
                unsafe {
                    matrix.check_nan(None, None, $nan)?;
                    let len = n.max(1);
                    let mut work = zeros(len as usize, WORK_MEMORY_ERROR)?;
                    Ok($getri_work(layout, n, a, lda, piv, work.as_mut_ptr(), len))
                }
            })
        }

        #[no_mangle]
        pub unsafe extern "C" fn $getri_work(layout: c_int, n: BlasInt, a: *mut $t, lda: BlasInt, piv: *const BlasInt,
                                             work: *mut $t, lwork: BlasInt) -> BlasInt {
            run(const { routine(stringify!($ri)) }, || {
                let layout = checked_layout(layout)?;
                nonnegative(&[(n, -2)])?;
                let a = Matrix::new(a, layout, (n, n), lda, -4)?;
                if lwork != -1 && lwork < n.max(1) { return Err(-7) }
                if work.is_null() { return Err(-6) }
                let mut info = 0;
                // SAFETY: workspace has its advertised size, or one entry on query; query never reads A or pivots.
                unsafe {
                    if lwork == -1 { $ri(&n, a.p, &a.col_ld(), piv, work, &lwork, &mut info); }
                    else {
                        let (copy, ap) = a.col(None, None)?;
                        $ri(&n, ap, &a.col_ld(), piv, work, &lwork, &mut info);
                        if info == 0 { a.store(&copy, None, None); }
                    }
                }
                Ok(shifted(info))
            })
        }

        lapacke_entry!($gesv, $gesv_work, |high, layout, n: BlasInt, r: BlasInt, a: *mut $t, lda: BlasInt,
                    piv: *mut BlasInt, b: *mut $t, ldb: BlasInt| {
            let layout = checked_layout(layout)?;
            nonnegative(&[(n, -2), (r, -3)])?;
            let a = Matrix::new(a, layout, (n, n), lda, -5)?;
            let b = Matrix::new(b, layout, (n, r), ldb, -8)?;
            let mut info = 0;
            // SAFETY: LAPACKE provides initialized A and RHS and writable pivots; both operands remain live.
            unsafe {
                if high { a.check_nan(None, None, $nan)?; b.check_nan(None, None, $nan)?; }
                let (acopy, ap) = a.col(None, None)?;
                let (bcopy, bp) = b.col(None, None)?;
                $sv(&n, &r, ap, &a.col_ld(), piv, bp, &b.col_ld(), &mut info);
                if info >= 0 { a.store(&acopy, None, None); }
                if info == 0 { b.store(&bcopy, None, None); }
            }
            Ok(shifted(info))
        });
    };
}

macro_rules! lapacke_entry {
    ($high_fn:ident, $work_fn:ident, |$high:ident, $layout:ident, $($arg:ident: $t:ty),+| $body:block) => {
        #[no_mangle]
        pub unsafe extern "C" fn $high_fn($layout: c_int, $($arg: $t),+) -> BlasInt { let $high = true; run(const { routine(stringify!($high_fn)) }, || $body) }
        #[no_mangle]
        pub unsafe extern "C" fn $work_fn($layout: c_int, $($arg: $t),+) -> BlasInt { let $high = false; run(const { routine(stringify!($high_fn)) }, || $body) }
    };
}

pub(super) use lapacke_entry;

lu_entries!(f32, f32::is_nan, sgetrf_, sgetrs_, sgetri_, sgesv_, LAPACKE_sgetrf, LAPACKE_sgetrf_work, LAPACKE_sgetrs, LAPACKE_sgetrs_work, LAPACKE_sgetri, LAPACKE_sgetri_work, LAPACKE_sgesv, LAPACKE_sgesv_work);
lu_entries!(f64, f64::is_nan, dgetrf_, dgetrs_, dgetri_, dgesv_, LAPACKE_dgetrf, LAPACKE_dgetrf_work, LAPACKE_dgetrs, LAPACKE_dgetrs_work, LAPACKE_dgetri, LAPACKE_dgetri_work, LAPACKE_dgesv, LAPACKE_dgesv_work);
lu_entries!([f32; 2], |z| z[0].is_nan() || z[1].is_nan(), cgetrf_, cgetrs_, cgetri_, cgesv_, LAPACKE_cgetrf, LAPACKE_cgetrf_work, LAPACKE_cgetrs, LAPACKE_cgetrs_work, LAPACKE_cgetri, LAPACKE_cgetri_work, LAPACKE_cgesv, LAPACKE_cgesv_work);
lu_entries!([f64; 2], |z| z[0].is_nan() || z[1].is_nan(), zgetrf_, zgetrs_, zgetri_, zgesv_, LAPACKE_zgetrf, LAPACKE_zgetrf_work, LAPACKE_zgetrs, LAPACKE_zgetrs_work, LAPACKE_zgetri, LAPACKE_zgetri_work, LAPACKE_zgesv, LAPACKE_zgesv_work);
