use super::*;
use super::eigen::check_nan;
use super::super::eigen::{job, read_c, read_d, read_s, read_z, workspace};
use super::super::generalized_eigen::compute;
use crate::number::{Number, Z};

unsafe fn solve<T: Copy + Default, W: Number, R: Copy>(
    name: Routine, order: c_int, itype: BlasInt, jobz: c_char, up: c_char, n: BlasInt, a: *mut T, lda: BlasInt, b: *mut T, ldb: BlasInt,
    w: *mut R, work: Option<(*mut T, BlasInt)>, factor: BlasInt, make_work: fn(usize) -> T,
    read: unsafe fn(*const T, bool) -> W, write: fn(W) -> T, real: fn(f64) -> R,
) -> BlasInt {
    run(name, || {
        let order = checked_layout(order)?;
        if !(1..=3).contains(&itype) { return Err(-2) }
        let vectors = job(jobz as u8).ok_or(-3)?;
        let up = f_up((up as u8).to_ascii_uppercase()).ok_or(-4)?;
        nonnegative(&[(n, -5)])?;
        let min_ld = if order == Layout::RowMajor { n } else { n.max(1) };
        if lda < min_ld { return Err(-7) }
        if ldb < min_ld { return Err(-9) }
        if let Some((ptr, len)) = work {
            let need = workspace(n, factor).ok_or(-12)?;
            if len != -1 && len < need { return Err(-12) }
            if ptr.is_null() { return Err(-11) }
            let need = usize::try_from(need).map_err(|_| -12)?;
            // SAFETY: caller provides writable WORK(1), including for a query.
            unsafe { ptr.write_unaligned(make_work(need)) };
            if len == -1 { return Ok(0) }
        }
        if n == 0 { return Ok(0) }
        let a = Matrix::new(a, order, (n,n), lda, -7)?;
        let b = Matrix::new(b, order, (n,n), ldb, -9)?;
        a.require_storage()?;
        b.require_storage()?;
        if w.is_null() { return Err(-10) }
        // SAFETY: live triangle and output extents were validated.
        unsafe {
            if work.is_none() { check_nan(&a, Some(up), read)?; check_nan(&b, Some(up), read)?; }
            Ok(compute(itype as usize, order, up, vectors, a.n, a.p, a.ld, b.p, b.ld, w, read, write, real))
        }
    })
}

macro_rules! gen_entry {
    ($high:ident, $entry:ident, $t:ty, $r:ty, $factor:expr, $read:ident, $make_work:expr, $write:expr $(, $rwork:ident)?) => {
        #[no_mangle] pub unsafe extern "C" fn $high(
            order: c_int, itype: BlasInt, jobz: c_char, up: c_char, n: BlasInt, a: *mut $t, lda: BlasInt, b: *mut $t, ldb: BlasInt, w: *mut $r,
        ) -> BlasInt {
            // SAFETY: ABI caller provides selected input cells and writable output cells.
            unsafe { solve(const { routine(stringify!($high)) }, order, itype, jobz, up, n, a, lda, b, ldb, w, None, $factor, $make_work, $read, $write, |x| x as $r) }
        }
        #[no_mangle] pub unsafe extern "C" fn $entry(
            order: c_int, itype: BlasInt, jobz: c_char, up: c_char, n: BlasInt, a: *mut $t, lda: BlasInt, b: *mut $t, ldb: BlasInt,
            w: *mut $r, work: *mut $t, lwork: BlasInt $(, $rwork: *mut $r)?,
        ) -> BlasInt {
            // SAFETY: same input/output contract as high-level, plus a writable WORK(1).
            unsafe { solve(const { routine(stringify!($high)) }, order, itype, jobz, up, n, a, lda, b, ldb, w, Some((work,lwork)), $factor, $make_work, $read, $write, |x| x as $r) }
        }
    };
}
gen_entry!(LAPACKE_ssygv, LAPACKE_ssygv_work, f32, f32, 3, read_s, f32_work_ceil, |x: f64| x as f32);
gen_entry!(LAPACKE_dsygv, LAPACKE_dsygv_work, f64, f64, 3, read_d, f64_work_ceil, |x: f64| x);
gen_entry!(LAPACKE_chegv, LAPACKE_chegv_work, [f32;2], f32, 2, read_c, |n| [f32_work_ceil(n),0.0], |x: Z| x.map(|v| v as f32), _rwork);
gen_entry!(LAPACKE_zhegv, LAPACKE_zhegv_work, [f64;2], f64, 2, read_z, |n| [f64_work_ceil(n),0.0], |x: Z| x, _rwork);
