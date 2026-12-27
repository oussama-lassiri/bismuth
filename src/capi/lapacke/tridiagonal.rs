use super::*;
use crate::capi::tridiagonal::*;

fn length(n: BlasInt, trim: usize) -> usize { (n.max(0) as usize).saturating_sub(trim) }

unsafe fn scan<T: Copy>(p: *const T, n: usize, arg: BlasInt, is_nan: fn(T) -> bool) -> Result<(), BlasInt> {
    if n == 0 { return Ok(()) }
    if p.is_null() || n > isize::MAX as usize / size_of::<T>() { return Err(arg) }
    // SAFETY: ABI caller provides the initialized diagonal at its validated extent.
    if (0..n).any(|i| is_nan(unsafe { p.add(i).read_unaligned() })) { Err(UNREPORTED + arg) } else { Ok(()) }
}

/// Separate native and row-major views of the RHS; only live cells are staged.
unsafe fn solve_rhs<T: Copy + Default>(
    high: bool, layout: c_int, shape: (BlasInt, BlasInt), n_arg: BlasInt, b: *mut T, ldb: BlasInt,
    b_arg: BlasInt, nan: fn(T) -> bool, mut call: impl FnMut(*mut T, BlasInt) -> Result<BlasInt, BlasInt>,
) -> Result<BlasInt, BlasInt> {
    let layout = checked_layout(layout)?;
    nonnegative(&[(shape.0, n_arg), (shape.1, n_arg - 1)])?;
    let rhs = Matrix::new(b, layout, shape, ldb, b_arg - 1)?;
    // SAFETY: both operations visit only logical cells of the validated RHS.
    unsafe {
        if high { rhs.check_nan(None, None, nan)? }
        let (copy, ptr) = rhs.col(None, None)?;
        let info = call(ptr, rhs.col_ld())?;
        if info == 0 { rhs.store(&copy, None, None) }
        Ok(info)
    }
}

macro_rules! interface_pair {
    ($high:ident, $work:ident, $run:ident, [$($arg:ident: $ty:ty),*]) => {
        #[no_mangle] pub unsafe extern "C" fn $high($($arg: $ty),*) -> BlasInt {
            // SAFETY: delegates the LAPACKE array contracts to the shared implementation.
            unsafe { $run(true, $($arg),*) }
        }
        #[no_mangle] pub unsafe extern "C" fn $work($($arg: $ty),*) -> BlasInt {
            // SAFETY: delegates the LAPACKE array contracts to the shared implementation.
            unsafe { $run(false, $($arg),*) }
        }
    };
}

macro_rules! tridiagonal {
    ($t:ty, $nan:expr, $trf:ident, $trs:ident, $sv:ident,
        $trf_high:ident, $trf_work:ident, $trs_high:ident, $trs_work:ident, $sv_high:ident, $sv_work:ident) => {
        const _: () = {
            unsafe fn factor(high: bool, n: BlasInt, dl: *mut $t, d: *mut $t, du: *mut $t, du2: *mut $t, ipiv: *mut BlasInt) -> BlasInt {
                run(const { routine(stringify!($trf)) }, || {
                    // SAFETY: Fortran validates the arguments; high-level scans only initialized inputs.
                    unsafe {
                        if high && nan_check() {
                            for (p, trim, arg) in [(d, 0, -3), (dl, 1, -2), (du, 1, -4)] {
                                // Without a layout, only the Fortran routine reports the right number of an illegal argument.
                                scan(p, length(n, trim), arg, $nan).or_else(|arg| if arg < UNREPORTED { Err(arg) } else { Ok(()) })?;
                            }
                        }
                        let mut info = 0;
                        $trf(&n, dl, d, du, du2, ipiv, &mut info);
                        Ok(info)
                    }
                })
            }

            unsafe fn solve(high: bool, layout: c_int, trans: c_char, n: BlasInt, nrhs: BlasInt,
                dl: *const $t, d: *const $t, du: *const $t, du2: *const $t, ipiv: *const BlasInt, b: *mut $t, ldb: BlasInt) -> BlasInt {
                // SAFETY: rhs storage and extents are checked, and the callback scans only initialized factors.
                run(const { routine(stringify!($trs)) }, || unsafe {
                    checked_layout(layout)?;
                    f_tr((trans as u8).to_ascii_uppercase()).ok_or(-2)?;
                    solve_rhs(high, layout, (n, nrhs), -3, b, ldb, -10, $nan, |b, ldb| {
                        if high && nan_check() {
                            for (p, trim, arg) in [(d, 0, -6), (dl, 1, -5), (du, 1, -7), (du2, 2, -8)] { scan(p, length(n, trim), arg, $nan)? }
                        }
                        let mut info = 0;
                        $trs(&trans, &n, &nrhs, dl, d, du, du2, ipiv, b, &ldb, &mut info);
                        Ok(shifted(info))
                    })
                })
            }

            unsafe fn driver(high: bool, layout: c_int, n: BlasInt, nrhs: BlasInt,
                dl: *mut $t, d: *mut $t, du: *mut $t, b: *mut $t, ldb: BlasInt) -> BlasInt {
                // SAFETY: rhs storage and extents are checked, and the callback scans only initialized diagonals.
                run(const { routine(stringify!($sv)) }, || unsafe { solve_rhs(high, layout, (n, nrhs), -2, b, ldb, -7, $nan, |b, ldb| {
                    if high && nan_check() {
                        for (p, trim, arg) in [(d, 0, -5), (dl, 1, -4), (du, 1, -6)] { scan(p, length(n, trim), arg, $nan)? }
                    }
                    let mut info = 0;
                    $sv(&n, &nrhs, dl, d, du, b, &ldb, &mut info);
                    Ok(shifted(info))
                }) })
            }

            interface_pair!($trf_high, $trf_work, factor, [n: BlasInt, dl: *mut $t, d: *mut $t, du: *mut $t, du2: *mut $t, ipiv: *mut BlasInt]);
            interface_pair!($trs_high, $trs_work, solve, [layout: c_int, trans: c_char, n: BlasInt, nrhs: BlasInt, dl: *const $t,
                d: *const $t, du: *const $t, du2: *const $t, ipiv: *const BlasInt, b: *mut $t, ldb: BlasInt]);
            interface_pair!($sv_high, $sv_work, driver, [layout: c_int, n: BlasInt, nrhs: BlasInt, dl: *mut $t, d: *mut $t,
                du: *mut $t, b: *mut $t, ldb: BlasInt]);
        };
    };
}

tridiagonal!(f32, f32::is_nan, sgttrf_, sgttrs_, sgtsv_, LAPACKE_sgttrf, LAPACKE_sgttrf_work, LAPACKE_sgttrs, LAPACKE_sgttrs_work, LAPACKE_sgtsv, LAPACKE_sgtsv_work);
tridiagonal!(f64, f64::is_nan, dgttrf_, dgttrs_, dgtsv_, LAPACKE_dgttrf, LAPACKE_dgttrf_work, LAPACKE_dgttrs, LAPACKE_dgttrs_work, LAPACKE_dgtsv, LAPACKE_dgtsv_work);
tridiagonal!([f32; 2], |z: [f32; 2]| z[0].is_nan() || z[1].is_nan(), cgttrf_, cgttrs_, cgtsv_, LAPACKE_cgttrf, LAPACKE_cgttrf_work, LAPACKE_cgttrs, LAPACKE_cgttrs_work, LAPACKE_cgtsv, LAPACKE_cgtsv_work);
tridiagonal!([f64; 2], |z: [f64; 2]| z[0].is_nan() || z[1].is_nan(), zgttrf_, zgttrs_, zgtsv_, LAPACKE_zgttrf, LAPACKE_zgttrf_work, LAPACKE_zgttrs, LAPACKE_zgttrs_work, LAPACKE_zgtsv, LAPACKE_zgtsv_work);
