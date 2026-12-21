use super::*;
use super::lu::lapacke_entry;
use super::super::complex_lapack::*;

macro_rules! pot_matrix {
    ($high_fn:ident, $work_fn:ident, $t:ty, $nan:expr, $diag:expr, $func:ident, $partial:expr) => {
        lapacke_entry!($high_fn, $work_fn, |high, layout, up: c_char, n: BlasInt, a: *mut $t, lda: BlasInt| {
            let layout = checked_layout(layout)?;
            let part = Some(f_up((up as u8).to_ascii_uppercase()).ok_or(-2)?);
            nonnegative(&[(n, -3)])?;
            let a = Matrix::new(a, layout, (n, n), lda, -5)?;
            let mut info = 0;
            // SAFETY: LAPACKE provides the live triangle; the factor diagonal reader need only read the real part.
            unsafe {
                if high { a.check_nan(part, $diag, $nan)?; }
                let (copy, ap) = a.col(part, $diag)?;
                $func(&up, &n, ap, &a.col_ld(), &mut info);
                if info >= 0 {
                    let prefix = ($partial && info > 0).then(|| (info - 1) as usize);
                    a.store(&copy, part, prefix);
                }
            }
            Ok(shifted(info))
        });
    };
}

macro_rules! pot_rhs {
    ($high_fn:ident, $work_fn:ident, $t:ty, $ptr:ty, $nan:expr, $diag:expr, $func:ident, $factor:expr, $partial:expr) => {
        lapacke_entry!($high_fn, $work_fn, |high, layout, up: c_char, n: BlasInt, r: BlasInt,
                    a: $ptr, lda: BlasInt, b: *mut $t, ldb: BlasInt| {
            let layout = checked_layout(layout)?;
            let part = Some(f_up((up as u8).to_ascii_uppercase()).ok_or(-2)?);
            nonnegative(&[(n, -3), (r, -4)])?;
            let a = Matrix::new(a, layout, (n, n), lda, -6)?;
            let b = Matrix::new(b, layout, (n, r), ldb, -8)?;
            let mut info = 0;
            // SAFETY: LAPACKE provides the selected A triangle and initialized writable RHS.
            unsafe {
                if high { a.check_nan(part, $diag, $nan)?; b.check_nan(None, None, $nan)?; }
                if n == 0 || (r == 0 && !$factor) { return Ok(0) }
                let (acopy, ap) = a.col(part, $diag)?;
                let (bcopy, bp) = b.col(None, None)?;
                $func(&up, &n, &r, ap, &a.col_ld(), bp, &b.col_ld(), &mut info);
                if $factor && info >= 0 {
                    let prefix = ($partial && info > 0).then(|| (info - 1) as usize);
                    a.store(&acopy, part, prefix);
                }
                if info == 0 { b.store(&bcopy, None, None); }
            }
            Ok(shifted(info))
        });
    };
}

macro_rules! pot_entries {
    ($t:ty, $nan:expr, $diag:expr, $partial:expr, $rf:ident, $rs:ident, $ri:ident, $sv:ident,
     $potrf:ident, $potrf_work:ident, $potrs:ident, $potrs_work:ident,
     $potri:ident, $potri_work:ident, $posv:ident, $posv_work:ident) => {
        pot_matrix!($potrf, $potrf_work, $t, $nan, $diag, $rf, $partial);
        pot_matrix!($potri, $potri_work, $t, $nan, None, $ri, false);
        pot_rhs!($potrs, $potrs_work, $t, *const $t, $nan, None, $rs, false, false);
        pot_rhs!($posv, $posv_work, $t, *mut $t, $nan, $diag, $sv, true, $partial);
    };
}

unsafe fn real32(p: *const [f32; 2]) -> [f32; 2] {
    // SAFETY: the live cell has a readable real component; its imaginary component need not be initialized.
    unsafe { [p.cast::<f32>().read_unaligned(), 0.0] }
}
unsafe fn real64(p: *const [f64; 2]) -> [f64; 2] {
    // SAFETY: the live cell has a readable real component; its imaginary component need not be initialized.
    unsafe { [p.cast::<f64>().read_unaligned(), 0.0] }
}

pot_entries!(f32, f32::is_nan, None, false, spotrf_, spotrs_, spotri_, sposv_,
    LAPACKE_spotrf, LAPACKE_spotrf_work, LAPACKE_spotrs, LAPACKE_spotrs_work,
    LAPACKE_spotri, LAPACKE_spotri_work, LAPACKE_sposv, LAPACKE_sposv_work);
pot_entries!(f64, f64::is_nan, None, false, dpotrf_, dpotrs_, dpotri_, dposv_,
    LAPACKE_dpotrf, LAPACKE_dpotrf_work, LAPACKE_dpotrs, LAPACKE_dpotrs_work,
    LAPACKE_dpotri, LAPACKE_dpotri_work, LAPACKE_dposv, LAPACKE_dposv_work);
pot_entries!([f32; 2], |z| z[0].is_nan() || z[1].is_nan(), Some(real32), true, cpotrf_, cpotrs_, cpotri_, cposv_,
    LAPACKE_cpotrf, LAPACKE_cpotrf_work, LAPACKE_cpotrs, LAPACKE_cpotrs_work,
    LAPACKE_cpotri, LAPACKE_cpotri_work, LAPACKE_cposv, LAPACKE_cposv_work);
pot_entries!([f64; 2], |z| z[0].is_nan() || z[1].is_nan(), Some(real64), true, zpotrf_, zpotrs_, zpotri_, zposv_,
    LAPACKE_zpotrf, LAPACKE_zpotrf_work, LAPACKE_zpotrs, LAPACKE_zpotrs_work,
    LAPACKE_zpotri, LAPACKE_zpotri_work, LAPACKE_zposv, LAPACKE_zposv_work);
