use super::*;
use super::complex_lapack::{argument, extent, lapack_info};
use crate::svd::{cgesvd, dgesvd, sgesvd, zgesvd, SvdVectors};

pub(super) fn svd_job(code: u8) -> Option<(SvdVectors, bool)> {
    match code {
        b'N' => Some((SvdVectors::None, false)),
        b'S' => Some((SvdVectors::Thin, false)),
        b'A' => Some((SvdVectors::Full, false)),
        b'O' => Some((SvdVectors::Thin, true)),
        _ => None,
    }
}

pub(super) fn svd_count(job: (SvdVectors, bool), full: usize, k: usize) -> usize {
    match job {
        (_, true) | (SvdVectors::None, _) => 0,
        (SvdVectors::Thin, _) => k,
        (SvdVectors::Full, _) => full,
    }
}

pub(super) fn svd_work(m: usize, n: usize, omit_tall: bool, complex: bool) -> usize {
    let (k, d) = (m.min(n), m.max(n));
    if k == 0 { return 1 }
    let short = omit_tall && d >= k.saturating_mul(8) / 5;
    if short { return k.saturating_mul(if complex { 3 } else { 5 }) }
    let base = k.saturating_mul(if complex { 2 } else { 3 }).saturating_add(d);
    if complex { base } else { base.max(k.saturating_mul(5)) }
}

macro_rules! gesvd_abi {
    ($name:ident, $solve:ident, $t:ty, $r:ty, $value:expr $(, $rwork:ident)?) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(ju: *const c_char, jv: *const c_char, m: *const BlasInt, n: *const BlasInt,
            a: *mut $t, lda: *const BlasInt, s: *mut $r, u: *mut $t, ldu: *const BlasInt,
            vt: *mut $t, ldvt: *const BlasInt, work: *mut $t, lwork: *const BlasInt, $($rwork: *mut $r,)? info: *mut BlasInt) {
            // SAFETY: Fortran supplies readable scalars and live input/output cells at their checked strides.
            // Jobs N/O do not access the corresponding external vector matrix.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                let left = svd_job(rd_ch(ju)).ok_or(-1)?;
                let right = svd_job(rd_ch(jv)).filter(|x| !(left.1 && x.1)).ok_or(-2)?;
                let m = argument(m, 0, 3)?;
                let n = argument(n, 0, 4)?;
                let lda = argument(lda, (m as BlasInt).max(1), 6)?;
                let k = m.min(n);
                let uc = svd_count(left, m, k);
                let vr = svd_count(right, n, k);
                let ldu_min = if !left.1 && left.0 != SvdVectors::None { m } else { 1 };
                let ldu = argument(ldu, (ldu_min as BlasInt).max(1), 9)?;
                let ldvt = argument(ldvt, (vr as BlasInt).max(1), 11)?;
                let omit_tall = if m >= n { left.0 == SvdVectors::None } else { right.0 == SvdVectors::None };
                let need = svd_work(m, n, omit_tall, size_of::<$t>() != size_of::<$r>());
                if lwork.is_null() || (*lwork != -1 && usize::try_from(*lwork).ok().is_none_or(|x| x < need)) { return Err(-13) }
                if work.is_null() { return Err(-12) }
                work.write_unaligned(($value)(need));
                if *lwork == -1 || k == 0 { return Ok(0) }
                extent(a, m, n, lda, 5)?;
                extent(s, k, 1, k, 7)?;
                extent(u, m, uc, ldu, 8)?;
                extent(vt, vr, n, ldvt, 10)?;
                let result = $solve(m, n, &col_ref(a, m, n, lda), m, left.0, right.0);
                let result = match result { Ok(value) => value, Err(i) => return Ok(i as BlasInt) };
                copy_cols(result.values.as_ptr(), k, s, k, None, k, 1);
                if left.1 { copy_cols(result.u.as_ptr(), m, a, lda, None, m, k); }
                else if uc != 0 { copy_cols(result.u.as_ptr(), m, u, ldu, None, m, uc); }
                if right.1 { copy_cols(result.vh.as_ptr(), k, a, lda, None, k, n); }
                else if vr != 0 { copy_cols(result.vh.as_ptr(), vr, vt, ldvt, None, vr, n); }
                Ok(0)
            }) };
        }
    };
}

gesvd_abi!(sgesvd_, sgesvd, f32, f32, f32_work_ceil);
gesvd_abi!(dgesvd_, dgesvd, f64, f64, f64_work_ceil);
gesvd_abi!(cgesvd_, cgesvd, [f32; 2], f32, |n| [f32_work_ceil(n), 0.0], _rwork);
gesvd_abi!(zgesvd_, zgesvd, [f64; 2], f64, |n| [f64_work_ceil(n), 0.0], _rwork);
