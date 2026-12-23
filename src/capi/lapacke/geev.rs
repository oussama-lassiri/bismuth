use super::*;
use super::orthogonal::prepare_work;
use super::super::geev::{cgeev_, zgeev_, real::{dgeev_, sgeev_}};
use super::svd::output;

macro_rules! lapacke_geev {
    ($entry:ident, $middle:ident, $impl:ident, $f77:ident, $t:ty, $r:ty, $nan:expr, $real:expr
     $(, $wi:ident)? $(; $rwork:ident)?) => {
        #[no_mangle]
        pub unsafe extern "C" fn $entry(layout: c_int, jl: c_char, jr: c_char, n: BlasInt, a: *mut $t,
            lda: BlasInt, w: *mut $t, $($wi: *mut $r,)? vl: *mut $t, ldvl: BlasInt, vr: *mut $t, ldvr: BlasInt) -> BlasInt {
            $(let $rwork = core::ptr::null_mut();)?
            // SAFETY: LAPACKE provides initialized input cells and writable W and requested vector matrices.
            unsafe { $impl(true, layout, jl, jr, n, a, lda, w, $($wi,)? vl, ldvl, vr, ldvr, core::ptr::null_mut(), 0 $(, $rwork)?) }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $middle(layout: c_int, jl: c_char, jr: c_char, n: BlasInt, a: *mut $t,
            lda: BlasInt, w: *mut $t, $($wi: *mut $r,)? vl: *mut $t, ldvl: BlasInt, vr: *mut $t, ldvr: BlasInt,
            work: *mut $t, lwork: BlasInt $(, $rwork: *mut $r)?) -> BlasInt {
            // SAFETY: same input/output contract as the high-level entry; WORK holds one value on a query.
            unsafe { $impl(false, layout, jl, jr, n, a, lda, w, $($wi,)? vl, ldvl, vr, ldvr, work, lwork $(, $rwork)?) }
        }

        unsafe fn $impl(high: bool, layout: c_int, jl: c_char, jr: c_char, n: BlasInt, a: *mut $t, lda: BlasInt, w: *mut $t,
            $($wi: *mut $r,)? vl: *mut $t, ldvl: BlasInt, vr: *mut $t, ldvr: BlasInt, work: *mut $t, lwork: BlasInt
            $(, $rwork: *mut $r)?) -> BlasInt {
            run(const { routine(stringify!($f77)) }, || {
                let layout = checked_layout(layout)?;
                let left = super::super::eigen::job(jl as u8).ok_or(-2)?;
                let right = super::super::eigen::job(jr as u8).ok_or(-3)?;
                nonnegative(&[(n, -4)])?;
                let a = Matrix::new(a, layout, (n, n), lda, -6)?;
                let shift = BlasInt::from($real);
                if ldvl < 1 { return Err(-9 - shift) }
                if ldvr < 1 { return Err(-11 - shift) }
                let vl_shape = if left { (n, n) } else { (0, 0) };
                let vr_shape = if right { (n, n) } else { (0, 0) };
                let vl = Matrix::new(vl, layout, vl_shape, ldvl, -9 - shift)?;
                let vr = Matrix::new(vr, layout, vr_shape, ldvr, -11 - shift)?;
                let factor = if !$real { 2 } else if left || right { 4 } else { 3 };
                let need = n.checked_mul(factor).ok_or(-13 - shift)?.max(1);
                let (_work, work, lwork) = prepare_work(high, need, work, lwork, -13 - shift)?;
                let mut info = 0;
                // SAFETY: do not read output-only eigenvectors. Queries only require scalars and WORK.
                unsafe {
                    if lwork == -1 || n == 0 {
                        $f77(&jl, &jr, &n, a.p, &a.col_ld(), w, $($wi,)? vl.p, &vl.col_ld(),
                             vr.p, &vr.col_ld(), work, &lwork, $($rwork,)? &mut info);
                        return Ok(shifted(info));
                    }
                    if high { a.check_nan(None, None, $nan)?; }
                    vl.require_storage()?;
                    vr.require_storage()?;
                    let (_acopy, ap) = a.col(None, None)?;
                    let (lbuf, lp) = output(&vl)?;
                    let (rbuf, rp) = output(&vr)?;
                    $f77(&jl, &jr, &n, ap, &a.col_ld(), w, $($wi,)? lp, &vl.col_ld(), rp, &vr.col_ld(),
                         work, &lwork, $($rwork,)? &mut info);
                    if info == 0 {
                        vl.store(&lbuf, None, None);
                        vr.store(&rbuf, None, None);
                    }
                }
                Ok(shifted(info))
            })
        }
    };
}

lapacke_geev!(LAPACKE_sgeev, LAPACKE_sgeev_work, s_core, sgeev_, f32, f32, f32::is_nan, true, wi);
lapacke_geev!(LAPACKE_dgeev, LAPACKE_dgeev_work, d_core, dgeev_, f64, f64, f64::is_nan, true, wi);
lapacke_geev!(LAPACKE_cgeev, LAPACKE_cgeev_work, c_core, cgeev_, [f32; 2], f32, |z| z[0].is_nan() || z[1].is_nan(), false; rwork);
lapacke_geev!(LAPACKE_zgeev, LAPACKE_zgeev_work, z_core, zgeev_, [f64; 2], f64, |z| z[0].is_nan() || z[1].is_nan(), false; rwork);
