use super::*;
use super::super::orthogonal::*;

macro_rules! orth_entry {
    ($entry:ident, $work_entry:ident, |$high:ident, $layout:ident, $($arg:ident: $t:ty),+;
      $work:ident, $lwork:ident: $scalar:ty| $body:block) => {
        #[no_mangle]
        pub unsafe extern "C" fn $entry($layout: c_int, $($arg: $t),+) -> BlasInt {
            let ($high, $work, $lwork) = (true, core::ptr::null_mut::<$scalar>(), 0);
            run(const { routine(stringify!($entry)) }, || $body)
        }

        #[no_mangle]
        pub unsafe extern "C" fn $work_entry($layout: c_int, $($arg: $t),+,
                                              $work: *mut $scalar, $lwork: BlasInt) -> BlasInt {
            let $high = false;
            run(const { routine(stringify!($entry)) }, || $body)
        }
    };
}

mod form;
mod gels;

pub(super) fn prepare_work<T: Copy + Default>(high: bool, need: BlasInt, p: *mut T, lwork: BlasInt,
                                    arg: BlasInt) -> Result<(Vec<T>, *mut T, BlasInt), BlasInt> {
    if high {
        let len = usize::try_from(need).map_err(|_| WORK_MEMORY_ERROR)?;
        let mut work = zeros(len, WORK_MEMORY_ERROR)?;
        let ptr = work.as_mut_ptr();
        return Ok((work, ptr, need));
    }
    if lwork != -1 && lwork < need { return Err(arg) }
    if p.is_null() { return Err(arg + 1) }
    Ok((Vec::new(), p, lwork))
}

macro_rules! orth_factor {
    ($entry:ident, $work_entry:ident, $t:ty, $lq:expr, $nan:expr, $factor:ident) => {
        orth_entry!($entry, $work_entry, |high, layout, m: BlasInt, n: BlasInt, a: *mut $t,
                    lda: BlasInt, tau: *mut $t; work, lwork: $t| {
            let layout = checked_layout(layout)?;
            nonnegative(&[(m, -2), (n, -3)])?;
            let a = Matrix::new(a, layout, (m, n), lda, -5)?;
            let need = if m.min(n) == 0 { 1 } else if $lq { m } else { n };
            let (_work, work, lwork) = prepare_work(high, need, work, lwork, -8)?;
            let mut info = 0;
            // SAFETY: operands follow LAPACKE's ABI; query need not access any matrix cells or tau.
            unsafe {
                if lwork == -1 { $factor(&m, &n, a.p, &a.col_ld(), tau, work, &lwork, &mut info); }
                else {
                    if high { a.check_nan(None, None, $nan)?; }
                    let (copy, ptr) = a.col(None, None)?;
                    $factor(&m, &n, ptr, &a.col_ld(), tau, work, &lwork, &mut info);
                    if info == 0 { a.store(&copy, None, None); }
                }
            }
            Ok(shifted(info))
        });
    };
}

orth_factor!(LAPACKE_sgeqrf, LAPACKE_sgeqrf_work, f32, false, f32::is_nan, sgeqrf_);
orth_factor!(LAPACKE_dgeqrf, LAPACKE_dgeqrf_work, f64, false, f64::is_nan, dgeqrf_);
orth_factor!(LAPACKE_cgeqrf, LAPACKE_cgeqrf_work, [f32; 2], false, |z| z[0].is_nan() || z[1].is_nan(), cgeqrf_);
orth_factor!(LAPACKE_zgeqrf, LAPACKE_zgeqrf_work, [f64; 2], false, |z| z[0].is_nan() || z[1].is_nan(), zgeqrf_);
orth_factor!(LAPACKE_sgelqf, LAPACKE_sgelqf_work, f32, true, f32::is_nan, sgelqf_);
orth_factor!(LAPACKE_dgelqf, LAPACKE_dgelqf_work, f64, true, f64::is_nan, dgelqf_);
orth_factor!(LAPACKE_cgelqf, LAPACKE_cgelqf_work, [f32; 2], true, |z| z[0].is_nan() || z[1].is_nan(), cgelqf_);
orth_factor!(LAPACKE_zgelqf, LAPACKE_zgelqf_work, [f64; 2], true, |z| z[0].is_nan() || z[1].is_nan(), zgelqf_);
