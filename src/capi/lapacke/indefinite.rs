use super::*;
use super::eigen::check_nan;
use super::super::eigen::{read_c, read_d, read_s, read_z};
use super::super::indefinite::{factor_matrix, solve_matrix};
use crate::number::{Number, Z};

unsafe fn run_indefinite<T: Copy + Default + 'static, W: Number + 'static>(
    name: Routine, high: bool, factor: bool, order: c_int, up: c_char, n: BlasInt, a: *const T, lda: BlasInt, ipiv: *const BlasInt,
    rhs: Option<(*mut T, BlasInt, BlasInt)>, work: Option<(*mut T, BlasInt)>, one: T,
    read: unsafe fn(*const T, bool) -> W, write: fn(W) -> T,
) -> BlasInt {
    run(name, || {
        let order = checked_layout(order)?;
        let up = f_up((up as u8).to_ascii_uppercase()).ok_or(-2)?;
        let nrhs = rhs.map_or(0, |(_, nrhs, _)| nrhs);
        nonnegative(&[(n, -3), (nrhs, -4)])?;
        let ld_arg = if rhs.is_some() { -6 } else { -5 };
        let min_lda = if order == Layout::RowMajor { n } else { n.max(1) };
        if lda < min_lda { return Err(ld_arg) }
        let min_ldb = if order == Layout::RowMajor { nrhs } else { n.max(1) };
        if rhs.is_some_and(|(_, _, ldb)| ldb < min_ldb) { return Err(-9) }
        if let Some((ptr, len)) = work {
            let arg = if rhs.is_some() { 11 } else { 8 };
            if len != -1 && len < 1 { return Err(-arg) }
            if ptr.is_null() { return Err(1-arg) }
            // SAFETY: caller provides writable WORK(1), including for a query.
            unsafe { ptr.write_unaligned(one) };
            if len == -1 { return Ok(0) }
        }
        if n == 0 || (!factor && nrhs == 0) { return Ok(0) }
        let a = Matrix::new(a, order, (n,n), lda, ld_arg)?;
        let b = rhs.map(|(b,r,ld)| Matrix::new(b, order, (n,r), ld, -9)).transpose()?;
        a.require_storage()?;
        if ipiv.is_null() || a.n > isize::MAX as usize / size_of::<BlasInt>() { return Err(ld_arg-1) }
        if let Some(b) = &b { b.require_storage()?; }
        // SAFETY: live storage is validated, and factor modes receive a writable triangle and pivot array.
        unsafe {
            if high {
                check_nan(&a, Some(up), read)?;
                if let Some(b) = &b { check_nan(b, None, read)?; }
            }
            if factor {
                let info = factor_matrix(order, up, a.n, a.p, a.ld, ipiv.cast_mut(), read, write);
                if info != 0 { return Ok(info) }
            }
            Ok(b.filter(|b| b.n > 0).map_or(0, |b| solve_matrix(order,up,a.n,b.n,a.p,a.ld,ipiv,b.p,b.ld,read,write)))
        }
    })
}

macro_rules! lapacke_indefinite {
    ($rf:ident, $rfw:ident, $rs:ident, $rsw:ident, $sv:ident, $svw:ident, $t:ty, $one:expr, $read:ident, $write:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $rf(
            order: c_int, up: c_char, n: BlasInt, a: *mut $t, ld: BlasInt, ipiv: *mut BlasInt,
        ) -> BlasInt {
            // SAFETY: the ABI caller supplies the input/output factor storage and writable pivots.
            unsafe { run_indefinite(const { routine(stringify!($rf)) }, true,true,order,up,n,a,ld,ipiv,None,None,$one,$read,$write) }
        }
        #[no_mangle] pub unsafe extern "C" fn $rfw(
            order: c_int, up: c_char, n: BlasInt, a: *mut $t, ld: BlasInt, ipiv: *mut BlasInt, work: *mut $t, lwork: BlasInt,
        ) -> BlasInt {
            // SAFETY: same contract as the high-level entry plus writable WORK(1).
            unsafe { run_indefinite(const { routine(stringify!($rf)) }, false,true,order,up,n,a,ld,ipiv,None,Some((work,lwork)),$one,$read,$write) }
        }
        #[no_mangle] pub unsafe extern "C" fn $rs(
            order: c_int, up: c_char, n: BlasInt, nrhs: BlasInt, a: *const $t, ld: BlasInt, ipiv: *const BlasInt, b: *mut $t, ldb: BlasInt,
        ) -> BlasInt {
            // SAFETY: the ABI caller supplies the factors and pivot array plus initialized writable RHS.
            unsafe { run_indefinite(const { routine(stringify!($rs)) }, true,false,order,up,n,a,ld,ipiv,Some((b,nrhs,ldb)),None,$one,$read,$write) }
        }
        #[no_mangle] pub unsafe extern "C" fn $rsw(
            order: c_int, up: c_char, n: BlasInt, nrhs: BlasInt, a: *const $t, ld: BlasInt, ipiv: *const BlasInt, b: *mut $t, ldb: BlasInt,
        ) -> BlasInt {
            // SAFETY: same factor/pivot/RHS requirements as the high-level solve.
            unsafe { run_indefinite(const { routine(stringify!($rs)) }, false,false,order,up,n,a,ld,ipiv,Some((b,nrhs,ldb)),None,$one,$read,$write) }
        }
        #[no_mangle] pub unsafe extern "C" fn $sv(
            order: c_int, up: c_char, n: BlasInt, nrhs: BlasInt, a: *mut $t, ld: BlasInt, ipiv: *mut BlasInt, b: *mut $t, ldb: BlasInt,
        ) -> BlasInt {
            // SAFETY: caller supplies selected A and the writable RHS and pivots.
            unsafe { run_indefinite(const { routine(stringify!($sv)) }, true,true,order,up,n,a,ld,ipiv,Some((b,nrhs,ldb)),None,$one,$read,$write) }
        }
        #[no_mangle] pub unsafe extern "C" fn $svw(
            order: c_int, up: c_char, n: BlasInt, nrhs: BlasInt, a: *mut $t, ld: BlasInt, ipiv: *mut BlasInt, b: *mut $t, ldb: BlasInt,
            work: *mut $t, lwork: BlasInt,
        ) -> BlasInt {
            // SAFETY: same A/RHS/pivot requirements as the high-level driver plus writable WORK(1).
            unsafe { run_indefinite(const { routine(stringify!($sv)) }, false,true,order,up,n,a,ld,ipiv,Some((b,nrhs,ldb)),Some((work,lwork)),$one,$read,$write) }
        }
    };
}
lapacke_indefinite!(LAPACKE_ssytrf, LAPACKE_ssytrf_work, LAPACKE_ssytrs, LAPACKE_ssytrs_work, LAPACKE_ssysv, LAPACKE_ssysv_work, f32, 1.0, read_s, |x: f64| x as f32);
lapacke_indefinite!(LAPACKE_dsytrf, LAPACKE_dsytrf_work, LAPACKE_dsytrs, LAPACKE_dsytrs_work, LAPACKE_dsysv, LAPACKE_dsysv_work, f64, 1.0, read_d, |x: f64| x);
lapacke_indefinite!(LAPACKE_chetrf, LAPACKE_chetrf_work, LAPACKE_chetrs, LAPACKE_chetrs_work, LAPACKE_chesv, LAPACKE_chesv_work, [f32;2], [1.0,0.0], read_c, |x: Z| x.map(|v| v as f32));
lapacke_indefinite!(LAPACKE_zhetrf, LAPACKE_zhetrf_work, LAPACKE_zhetrs, LAPACKE_zhetrs_work, LAPACKE_zhesv, LAPACKE_zhesv_work, [f64;2], [1.0,0.0], read_z, |x: Z| x);
