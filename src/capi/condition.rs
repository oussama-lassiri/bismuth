use super::*;
use super::complex_lapack::{argument, extent, lapack_info};
use crate::condition::*;

pub(super) fn condition_norm(c: u8) -> Option<ConditionNorm> {
    match c {
        b'1' | b'O' => Some(ConditionNorm::One),
        b'I' => Some(ConditionNorm::Infinity),
        _ => None,
    }
}

macro_rules! condition_abi {
    ($name:ident, $func:ident, $t:ty, $r:ty, $w:ty, $flag:ident, $part:expr, $lu:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(opt: *const c_char, n: *const BlasInt, a: *const $t, lda: *const BlasInt,
            anorm: *const $r, rcond: *mut $r, _work: *mut $t, _aux: *mut $w, info: *mut BlasInt) {
            // SAFETY: Fortran supplies readable input scalars and live factor cells, and writable RCOND/INFO outputs.
            unsafe { let mut unusable = false; lapack_info(const { routine(stringify!($name)) }, info, || {
                let kind = $flag(rd_ch(opt)).ok_or(-1)?;
                let n = argument(n, 0, 2)?;
                let lda = argument(lda, (n as BlasInt).max(1), 4)?;
                if anorm.is_null() || anorm.read_unaligned() < 0.0 { return Err(-5) }
                if rcond.is_null() { return Err(-6) }
                let anorm = anorm.read_unaligned();
                if n == 0 || anorm == 0.0 {
                    rcond.write_unaligned(if n == 0 { 1.0 } else { 0.0 });
                    return Ok(0);
                }
                if !anorm.is_finite() {
                    rcond.write_unaligned(if anorm.is_nan() { <$r>::NAN } else { 0.0 });
                    unusable = $lu;
                    return Ok(0);
                }
                extent(a, n, n, lda, 3)?;
                let part = ($part)(kind);
                let value = if part.is_some() {
                    let mut copy = vec![<$t>::default(); n * n];
                    copy_cols(a, lda, copy.as_mut_ptr(), n, part, n, n);
                    $func(kind, n, &copy, n, anorm)
                } else {
                    $func(kind, n, &col_ref(a, n, n, lda), n, anorm)
                };
                rcond.write_unaligned(value);
                Ok(if $lu && !value.is_finite() { 1 } else { 0 })
            });
            // LAPACK has this status for a norm of NaN or infinity as well, but does not call XERBLA for it.
            if unusable { set_info(info, -5) } };
        }
    };
}

condition_abi!(sgecon_, sgecon, f32, f32, BlasInt, condition_norm, |_| None, true);
condition_abi!(dgecon_, dgecon, f64, f64, BlasInt, condition_norm, |_| None, true);
condition_abi!(cgecon_, cgecon, [f32; 2], f32, f32, condition_norm, |_| None, true);
condition_abi!(zgecon_, zgecon, [f64; 2], f64, f64, condition_norm, |_| None, true);
condition_abi!(spocon_, spocon, f32, f32, BlasInt, f_up, Some, false);
condition_abi!(dpocon_, dpocon, f64, f64, BlasInt, f_up, Some, false);
condition_abi!(cpocon_, cpocon, [f32; 2], f32, f32, f_up, Some, false);
condition_abi!(zpocon_, zpocon, [f64; 2], f64, f64, f_up, Some, false);
