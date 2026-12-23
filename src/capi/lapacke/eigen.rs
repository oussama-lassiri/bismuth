use super::*;
use super::super::eigen::{driver, job, read_c, read_d, read_s, read_z, workspace};
use crate::number::{Number, Z};

pub(super) unsafe fn check_nan<T: Copy + Default, W: Number>(
    a: &Matrix<T>, part: Option<Uplo>, read: unsafe fn(*const T, bool) -> W,
) -> Result<(), BlasInt> {
    if !nan_check() { return Ok(()) }
    for j in 0..a.n {
        for i in live_rows(part, a.m, j) {
            // SAFETY: caller provides the selected cells. Triangular diagonal readers skip imaginary storage.
            let x = unsafe { read(a.p.add(a.offset(i, j)), part.is_some() && i == j) };
            if x.pair().iter().any(|v| v.is_nan()) { return Err(UNREPORTED + a.arg) }
        }
    }
    Ok(())
}

unsafe fn solve<T: Copy + Default, W: Number, R: Copy>(
    name: Routine, order: c_int, jobz: c_char, up: c_char, n: BlasInt, a: *mut T, ld: BlasInt, w: *mut R,
    work: Option<(*mut T, BlasInt)>, factor: BlasInt, make_work: fn(usize) -> T,
    read: unsafe fn(*const T, bool) -> W, write: fn(W) -> T, real: fn(f64) -> R,
) -> BlasInt {
    run(name, || {
        let order = checked_layout(order)?;
        let vectors = job(jobz as u8).ok_or(-2)?;
        let up = f_up((up as u8).to_ascii_uppercase()).ok_or(-3)?;
        nonnegative(&[(n, -4)])?;
        let min_ld = if order == Layout::RowMajor { n } else { n.max(1) };
        if ld < min_ld { return Err(-6) }
        if let Some((p, len)) = work {
            let need = workspace(n, factor).ok_or(-9)?;
            if len != -1 && len < need { return Err(-9) }
            if p.is_null() { return Err(-8) }
            let need = usize::try_from(need).map_err(|_| -9)?;
            // SAFETY: caller provides writable WORK(1), including for a query.
            unsafe { p.write_unaligned(make_work(need)) };
            if len == -1 { return Ok(0) }
        }
        if n == 0 { return Ok(0) }
        let a = Matrix::new(a, order, (n, n), ld, -6)?;
        a.require_storage()?;
        if w.is_null() { return Err(-7) }
        // SAFETY: only the selected cells are inspected.
        if work.is_none() { unsafe { check_nan(&a, Some(up), read)?; } }
        // SAFETY: the live triangle and output extents were validated.
        Ok(unsafe { driver(order, up, vectors, a.n, a.p, a.ld, w, read, write, real) })
    })
}

macro_rules! lapacke_eigen {
    ($high:ident, $entry:ident, $t:ty, $r:ty, $factor:expr, $read:ident, $make_work:expr, $write:expr $(, $rwork:ident)?) => {
        #[no_mangle] pub unsafe extern "C" fn $high(
            order: c_int, jobz: c_char, up: c_char, n: BlasInt, a: *mut $t, ld: BlasInt, w: *mut $r,
        ) -> BlasInt {
            // SAFETY: ABI caller provides selected input cells and writable output cells.
            unsafe { solve(const { routine(stringify!($high)) }, order, jobz, up, n, a, ld, w, None, $factor, $make_work, $read, $write, |x| x as $r) }
        }
        #[no_mangle] pub unsafe extern "C" fn $entry(
            order: c_int, jobz: c_char, up: c_char, n: BlasInt, a: *mut $t, ld: BlasInt, w: *mut $r,
            work: *mut $t, lwork: BlasInt $(, $rwork: *mut $r)?,
        ) -> BlasInt {
            // SAFETY: same input/output contract as high-level, plus a writable WORK(1).
            unsafe { solve(const { routine(stringify!($high)) }, order, jobz, up, n, a, ld, w, Some((work, lwork)), $factor, $make_work, $read, $write, |x| x as $r) }
        }
    };
}
lapacke_eigen!(LAPACKE_ssyev, LAPACKE_ssyev_work, f32, f32, 3, read_s, f32_work_ceil, |x: f64| x as f32);
lapacke_eigen!(LAPACKE_dsyev, LAPACKE_dsyev_work, f64, f64, 3, read_d, f64_work_ceil, |x: f64| x);
lapacke_eigen!(LAPACKE_cheev, LAPACKE_cheev_work, [f32; 2], f32, 2, read_c, |n| [f32_work_ceil(n), 0.0], |x: Z| x.map(|v| v as f32), _rwork);
lapacke_eigen!(LAPACKE_zheev, LAPACKE_zheev_work, [f64; 2], f64, 2, read_z, |n| [f64_work_ceil(n), 0.0], |x: Z| x, _rwork);
