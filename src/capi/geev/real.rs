use super::*;
use crate::geev::{dgeev, sgeev};

macro_rules! real_geev {
    ($name:ident, $solve:ident, $t:ty, $value:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(jl: *const c_char, jr: *const c_char, n: *const BlasInt, a: *mut $t,
            lda: *const BlasInt, wr: *mut $t, wi: *mut $t, vl: *mut $t, ldvl: *const BlasInt, vr: *mut $t,
            ldvr: *const BlasInt, work: *mut $t, lwork: *const BlasInt, info: *mut BlasInt) {
            // SAFETY: Fortran supplies initialized live A and writable WR/WI, plus the requested vector outputs.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                let left = super::super::eigen::job(rd_ch(jl)).ok_or(-1)?;
                let right = super::super::eigen::job(rd_ch(jr)).ok_or(-2)?;
                let n = argument(n, 0, 3)?;
                let lda = argument(lda, (n as BlasInt).max(1), 5)?;
                let ldvl = argument(ldvl, if left { (n as BlasInt).max(1) } else { 1 }, 9)?;
                let ldvr = argument(ldvr, if right { (n as BlasInt).max(1) } else { 1 }, 11)?;
                let need = n.saturating_mul(if left || right { 4 } else { 3 }).max(1);
                if lwork.is_null() || (*lwork != -1 && usize::try_from(*lwork).ok().is_none_or(|x| x < need)) { return Err(-13) }
                if work.is_null() { return Err(-12) }
                work.write_unaligned(($value)(need));
                if *lwork == -1 || n == 0 { return Ok(0) }
                extent(a, n, n, lda, 4)?;
                extent(wr, n, 1, n, 6)?;
                extent(wi, n, 1, n, 7)?;
                if left { extent(vl, n, n, ldvl, 8)?; }
                if right { extent(vr, n, n, ldvr, 10)?; }
                let out = match $solve(n, &col_ref(a, n, n, lda), n, left, right) {
                    Ok(out) => out,
                    Err(unfinished) => return Ok(unfinished as BlasInt),
                };
                copy_cols(out.wr.as_ptr(), n, wr, n, None, n, 1);
                copy_cols(out.wi.as_ptr(), n, wi, n, None, n, 1);
                if left { copy_cols(out.left.as_ptr(), n, vl, ldvl, None, n, n); }
                if right { copy_cols(out.right.as_ptr(), n, vr, ldvr, None, n, n); }
                Ok(0)
            }) };
        }
    };
}

real_geev!(sgeev_, sgeev, f32, f32_work_ceil);
real_geev!(dgeev_, dgeev, f64, f64_work_ceil);
