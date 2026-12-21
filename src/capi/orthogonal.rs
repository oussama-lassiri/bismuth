use super::*;
use super::complex_lapack::{argument, extent, lapack_info};
use crate::orthogonal::*;

pub(super) mod gels;

/// Fortran workspace header; query writes one value without accessing any operands.
unsafe fn workspace<T>(p: *mut T, lwork: *const BlasInt, need: usize, arg: BlasInt,
                       value: fn(usize) -> T) -> Result<bool, BlasInt> {
    if lwork.is_null() { return Err(-arg) }
    // SAFETY: Fortran supplies the aligned scalar; valid WORK has at least one writable entry.
    unsafe {
        let n = lwork.read();
        if n != -1 && usize::try_from(n).ok().is_none_or(|n| n < need) { return Err(-arg) }
        if p.is_null() { return Err(1 - arg) }
        p.write_unaligned(value(need));
        Ok(n == -1)
    }
}

macro_rules! factor_abi {
    ($name:ident, $t:ty, $lq:expr, $factor:ident, $value:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(m: *const BlasInt, n: *const BlasInt, a: *mut $t, lda: *const BlasInt,
                                       tau: *mut $t, work: *mut $t, lwork: *const BlasInt, info: *mut BlasInt) {
            // SAFETY: Fortran supplies initialized live matrix cells, scalar inputs and writable TAU/WORK/INFO.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                let m = argument(m, 0, 1)?;
                let n = argument(n, 0, 2)?;
                let lda = argument(lda, (m as BlasInt).max(1), 4)?;
                let k = m.min(n);
                let need = if k == 0 { 1 } else if $lq { m } else { n };
                if workspace(work, lwork, need, 7, $value)? || k == 0 { return Ok(0) }
                extent(a, m, n, lda, 3)?;
                extent(tau, k, 1, k, 5)?;
                let mut factors = vec![<$t>::default(); k];
                $factor(m, n, ColMut::new(a, None, m, n, lda, false).slice(), m, &mut factors);
                for (j, t) in factors.into_iter().enumerate() { tau.add(j).write_unaligned(t); }
                Ok(0)
            }) };
        }
    };
}

macro_rules! form_abi {
    ($name:ident, $t:ty, $lq:expr, $form:ident, $value:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(m: *const BlasInt, n: *const BlasInt, k: *const BlasInt, a: *mut $t, lda: *const BlasInt,
                                       tau: *const $t, work: *mut $t, lwork: *const BlasInt, info: *mut BlasInt) {
            // SAFETY: only the reflector tails and TAU must be initialized; every output cell is writable.
            unsafe { lapack_info(const { routine(stringify!($name)) }, info, || {
                let m = argument(m, 0, 1)?;
                let n = argument(n, if $lq { m as BlasInt } else { 0 }, 2)?;
                if !$lq && n > m { return Err(-2) }
                let k = argument(k, 0, 3)?;
                if k > m.min(n) { return Err(-3) }
                let lda = argument(lda, (m as BlasInt).max(1), 5)?;
                let need = (if $lq { m } else { n }).max(1);
                if workspace(work, lwork, need, 8, $value)? || m == 0 || n == 0 { return Ok(0) }
                extent(a, m, n, lda, 4)?;
                extent(tau, k, 1, k, 6)?;
                let mut packed = vec![<$t>::default(); m * n];
                for j in 0..n {
                    let rows = if $lq { 0..j.min(k) } else if j < k { j + 1..m } else { 0..0 };
                    for i in rows { packed[i + j * m] = a.add(i + j * lda).read_unaligned(); }
                }
                let tau: Vec<_> = (0..k).map(|j| tau.add(j).read_unaligned()).collect();
                $form(m, n, k, &mut packed, m, &tau);
                copy_cols(packed.as_ptr(), m, a, lda, None, m, n);
                Ok(0)
            }) };
        }
    };
}

factor_abi!(sgeqrf_, f32, false, sgeqrf, f32_work_ceil);
factor_abi!(dgeqrf_, f64, false, dgeqrf, f64_work_ceil);
factor_abi!(cgeqrf_, [f32; 2], false, cgeqrf, |n| [f32_work_ceil(n), 0.0]);
factor_abi!(zgeqrf_, [f64; 2], false, zgeqrf, |n| [f64_work_ceil(n), 0.0]);
factor_abi!(sgelqf_, f32, true, sgelqf, f32_work_ceil);
factor_abi!(dgelqf_, f64, true, dgelqf, f64_work_ceil);
factor_abi!(cgelqf_, [f32; 2], true, cgelqf, |n| [f32_work_ceil(n), 0.0]);
factor_abi!(zgelqf_, [f64; 2], true, zgelqf, |n| [f64_work_ceil(n), 0.0]);

form_abi!(sorgqr_, f32, false, sorgqr, f32_work_ceil);
form_abi!(dorgqr_, f64, false, dorgqr, f64_work_ceil);
form_abi!(cungqr_, [f32; 2], false, cungqr, |n| [f32_work_ceil(n), 0.0]);
form_abi!(zungqr_, [f64; 2], false, zungqr, |n| [f64_work_ceil(n), 0.0]);
form_abi!(sorglq_, f32, true, sorglq, f32_work_ceil);
form_abi!(dorglq_, f64, true, dorglq, f64_work_ceil);
form_abi!(cunglq_, [f32; 2], true, cunglq, |n| [f32_work_ceil(n), 0.0]);
form_abi!(zunglq_, [f64; 2], true, zunglq, |n| [f64_work_ceil(n), 0.0]);
