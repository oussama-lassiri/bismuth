use super::*;
use super::complex_lapack::{argument, extent, lapack_info};
use crate::geev::{compute32, compute64};
pub(super) mod real;

macro_rules! geev_abi {
    ($name:ident, $solve:ident, $t:ty, $r:ty, $value:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(jl: *const c_char, jr: *const c_char, n: *const BlasInt, a: *mut $t,
            lda: *const BlasInt, w: *mut $t, vl: *mut $t, ldvl: *const BlasInt, vr: *mut $t, ldvr: *const BlasInt,
            work: *mut $t, lwork: *const BlasInt, _rwork: *mut $r, info: *mut BlasInt) {
            // SAFETY: Fortran supplies initialized live A and writable W, plus the requested vector outputs.
            // Query validates scalar dimensions without accessing any operand other than WORK.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                let left = super::eigen::job(rd_ch(jl)).ok_or(-1)?;
                let right = super::eigen::job(rd_ch(jr)).ok_or(-2)?;
                let n = argument(n, 0, 3)?;
                let lda = argument(lda, (n as BlasInt).max(1), 5)?;
                let ldvl = argument(ldvl, if left { (n as BlasInt).max(1) } else { 1 }, 8)?;
                let ldvr = argument(ldvr, if right { (n as BlasInt).max(1) } else { 1 }, 10)?;
                let need = n.saturating_mul(2).max(1);
                if lwork.is_null() || (*lwork != -1 && usize::try_from(*lwork).ok().is_none_or(|x| x < need)) { return Err(-12) }
                if work.is_null() { return Err(-11) }
                work.write_unaligned(($value)(need));
                if *lwork == -1 || n == 0 { return Ok(0) }
                extent(a, n, n, lda, 4)?;
                extent(w, n, 1, n, 6)?;
                if left { extent(vl, n, n, ldvl, 7)?; }
                if right { extent(vr, n, n, ldvr, 9)?; }
                let (out, unfinished) = $solve(n, &col_ref(a, n, n, lda), n, left, right);
                for (i, &v) in out.values.iter().enumerate().skip(unfinished) { w.add(i).write_unaligned(v); }
                if unfinished == 0 {
                    if left { copy_cols(out.left.as_ptr(), n, vl, ldvl, None, n, n); }
                    if right { copy_cols(out.right.as_ptr(), n, vr, ldvr, None, n, n); }
                }
                Ok(unfinished as BlasInt)
            }) };
        }
    };
}

geev_abi!(cgeev_, compute32, [f32; 2], f32, |n| [f32_work_ceil(n), 0.0]);
geev_abi!(zgeev_, compute64, [f64; 2], f64, |n| [f64_work_ceil(n), 0.0]);
