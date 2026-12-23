use super::*;
use super::super::condition::*;

macro_rules! lapacke_condition {
    ($entry:ident, $middle:ident, $impl:ident, $f77:ident, $t:ty, $r:ty, $w:ty, $nan:expr, $part:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $entry(layout: c_int, flag: c_char, n: BlasInt, a: *const $t, lda: BlasInt,
                                        anorm: $r, rcond: *mut $r) -> BlasInt {
            // SAFETY: LAPACKE supplies initialized live factor cells and writable RCOND.
            unsafe { $impl(true, layout, flag, n, a, lda, anorm, rcond, core::ptr::null_mut(), core::ptr::null_mut()) }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $middle(layout: c_int, flag: c_char, n: BlasInt, a: *const $t, lda: BlasInt,
                                         anorm: $r, rcond: *mut $r, work: *mut $t, aux: *mut $w) -> BlasInt {
            // SAFETY: as for the high-level entry; WORK/AUX are not needed by this implementation.
            unsafe { $impl(false, layout, flag, n, a, lda, anorm, rcond, work, aux) }
        }

        unsafe fn $impl(high: bool, layout: c_int, flag: c_char, n: BlasInt, a: *const $t, lda: BlasInt,
                        anorm: $r, rcond: *mut $r, work: *mut $t, aux: *mut $w) -> BlasInt {
            run(const { routine(stringify!($f77)) }, || {
                let layout = checked_layout(layout)?;
                let part = ($part)((flag as u8).to_ascii_uppercase()).ok_or(-2)?;
                nonnegative(&[(n, -3)])?;
                let a = Matrix::new(a, layout, (n, n), lda, -5)?;
                let mut info = 0;
                // SAFETY: the live factor region is readable; the solver does not access A for a trivial anorm.
                unsafe {
                    if high {
                        a.check_nan(part, None, $nan)?;
                        if anorm.is_nan() { return Err(UNREPORTED - 6) }
                    }
                    if n == 0 || anorm <= 0.0 || !anorm.is_finite() {
                        $f77(&flag, &n, a.p, &a.col_ld(), &anorm, rcond, work, aux, &mut info);
                    } else {
                        let (_keep, ptr) = a.col(part, None)?;
                        $f77(&flag, &n, ptr, &a.col_ld(), &anorm, rcond, work, aux, &mut info);
                    }
                }
                Ok(shifted(info))
            })
        }
    };
}

fn lu(code: u8) -> Option<Option<Uplo>> { condition_norm(code).map(|_| None) }
fn cholesky(code: u8) -> Option<Option<Uplo>> { f_up(code).map(Some) }

lapacke_condition!(LAPACKE_sgecon, LAPACKE_sgecon_work, sgecon, sgecon_, f32, f32, BlasInt, f32::is_nan, lu);
lapacke_condition!(LAPACKE_dgecon, LAPACKE_dgecon_work, dgecon, dgecon_, f64, f64, BlasInt, f64::is_nan, lu);
lapacke_condition!(LAPACKE_cgecon, LAPACKE_cgecon_work, cgecon, cgecon_, [f32; 2], f32, f32, |z| z[0].is_nan() || z[1].is_nan(), lu);
lapacke_condition!(LAPACKE_zgecon, LAPACKE_zgecon_work, zgecon, zgecon_, [f64; 2], f64, f64, |z| z[0].is_nan() || z[1].is_nan(), lu);
lapacke_condition!(LAPACKE_spocon, LAPACKE_spocon_work, spocon, spocon_, f32, f32, BlasInt, f32::is_nan, cholesky);
lapacke_condition!(LAPACKE_dpocon, LAPACKE_dpocon_work, dpocon, dpocon_, f64, f64, BlasInt, f64::is_nan, cholesky);
lapacke_condition!(LAPACKE_cpocon, LAPACKE_cpocon_work, cpocon, cpocon_, [f32; 2], f32, f32, |z| z[0].is_nan() || z[1].is_nan(), cholesky);
lapacke_condition!(LAPACKE_zpocon, LAPACKE_zpocon_work, zpocon, zpocon_, [f64; 2], f64, f64, |z| z[0].is_nan() || z[1].is_nan(), cholesky);
