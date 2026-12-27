use super::*;
use std::sync::atomic::AtomicI32;
mod lu;
mod pot;
mod orthogonal;
mod eigen;
mod tridiagonal;
mod band_lu;
mod band_storage;
mod svd;
mod condition;
mod geev;
mod indefinite;
mod generalized_eigen;
mod matrix;
use matrix::Matrix;
use super::diagnostic::report;

const WORK_MEMORY_ERROR: BlasInt = -1010;
const TRANSPOSE_MEMORY_ERROR: BlasInt = -1011;
static NAN_CHECK: AtomicI32 = AtomicI32::new(-1); // -1: not yet read from the environment
/// Whether inputs are searched for NaN: as last set or, like LAPACKE, unless `LAPACKE_NANCHECK` is set to the number 0.
fn nan_check() -> bool {
    if NAN_CHECK.load(Relaxed) < 0 {
        let number = |v: String| v.trim_start().strip_prefix(['+', '-']).unwrap_or(v.trim_start()).chars().take_while(char::is_ascii_digit).any(|c| c != '0');
        let on = std::env::var("LAPACKE_NANCHECK").map_or(true, number);
        let _ = NAN_CHECK.compare_exchange(-1, on.into(), Relaxed, Relaxed);
    }
    NAN_CHECK.load(Relaxed) != 0
}
#[no_mangle]
pub extern "C" fn LAPACKE_set_nancheck(flag: c_int) { NAN_CHECK.store((flag != 0).into(), Relaxed); }
#[no_mangle]
pub extern "C" fn LAPACKE_get_nancheck() -> c_int { nan_check().into() }
/// Runs the body of a function that ends in the number of an illegal argument, and reports that number like the Fortran
/// routine of the given name, whose arguments begin after the layout.
fn run(name: Routine, action: impl FnOnce() -> Result<BlasInt, BlasInt>) -> BlasInt {
    match catch_unwind(AssertUnwindSafe(action)) {
        Ok(Ok(status)) => status,
        Ok(Err(arg)) if arg < UNREPORTED => arg - UNREPORTED,
        Ok(Err(arg)) => { if (-99..-1).contains(&arg) { report(name, -arg - 1) } arg }
        Err(_) => TRANSPOSE_MEMORY_ERROR,
    }
}
/// Added to the number of an argument that holds a NaN. LAPACKE only returns that number.
const UNREPORTED: BlasInt = -10_000;

fn checked_layout(code: c_int) -> Result<Layout, BlasInt> { layout(code).ok_or(-1) }
fn nonnegative(args: &[(BlasInt, BlasInt)]) -> Result<(), BlasInt> {
    args.iter().find(|&&(value, _)| value < 0).map_or(Ok(()), |&(_, arg)| Err(arg))
}
fn shifted(info: BlasInt) -> BlasInt { if info < 0 { info - 1 } else { info } }
fn zeros<T: Copy + Default>(len: usize, err: BlasInt) -> Result<Vec<T>, BlasInt> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|_| err)?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

/// As in LAPACKE, whose row-major functions compare the leading dimension with the number of columns alone. Such a matrix
/// has no cells, so its pointer is not used.
#[test]
fn a_row_major_matrix_without_columns_may_have_leading_dimension_zero() {
    use super::diagnostic::reported;
    use std::ptr::null_mut;
    let (a, b, w, p) = (null_mut::<f64>(), null_mut::<f64>(), null_mut::<f64>(), null_mut::<BlasInt>());
    let [up, vectors] = [b'U', b'V'].map(|c| c as c_char);
    for order in [101, 102] {
        // SAFETY: the matrices have no cells, so nothing is read or written.
        let status = |ld| unsafe { [
            lu::LAPACKE_dgetrf(order, 0, 0, a, ld, p), eigen::LAPACKE_dsyev(order, vectors, up, 0, a, ld, w),
            generalized_eigen::LAPACKE_dsygv(order, 1, vectors, up, 0, a, ld, b, 1, w), generalized_eigen::LAPACKE_dsygv(order, 1, vectors, up, 0, a, 1, b, ld, w),
            indefinite::LAPACKE_dsytrf(order, up, 0, a, ld, p), indefinite::LAPACKE_dsytrs(order, up, 0, 0, a, 1, p, b, ld),
        ] };
        assert_eq!(status(1), [0; 6]);
        let names = ["DGETRF", "DSYEV", "DSYGV", "DSYGV", "DSYTRF", "DSYTRS"];
        let want = if order == 101 { [0; 6] } else { [-5, -6, -7, -9, -5, -9] };
        let seen = reported(|| assert_eq!(status(0), want, "order {order}"));
        assert_eq!(seen, names.iter().zip(want).filter(|w| w.1 != 0).map(|(name, arg)| (name.to_string(), -arg - 1)).collect::<Vec<_>>());
    }
}

#[test]
fn an_illegal_transposition_counts_before_the_later_arguments() {
    use super::diagnostic::reported;
    extern "C" { // defined in this library, but inside blocks without a name
        fn LAPACKE_dgbtrs(layout: c_int, trans: c_char, n: BlasInt, kl: BlasInt, ku: BlasInt, nrhs: BlasInt, ab: *const f64, ldab: BlasInt,
            piv: *const BlasInt, b: *mut f64, ldb: BlasInt) -> BlasInt;
        fn LAPACKE_dgttrs(layout: c_int, trans: c_char, n: BlasInt, nrhs: BlasInt, dl: *const f64, d: *const f64, du: *const f64, du2: *const f64,
            piv: *const BlasInt, b: *mut f64, ldb: BlasInt) -> BlasInt;
    }
    let (mut pivot, trans) = ([0 as BlasInt; 1], b'N' as c_char);
    let p = pivot.as_mut_ptr();
    for order in [101, 102] {
        // SAFETY: the matrices have one cell at most.
        let seen = reported(|| unsafe {
            let (nan, wrong) = (&mut [f64::NAN; 4], b'X' as c_char);
            let nan = nan.as_mut_ptr();
            assert_eq!(LAPACKE_dgbtrs(order, wrong, 1, 0, 0, 1, nan, 1, p, nan, 1), -2);
            assert_eq!(LAPACKE_dgbtrs(order, wrong, -1, 0, 0, 1, nan, 1, p, nan, 1), -2);
            assert_eq!(LAPACKE_dgttrs(order, wrong, 1, 1, nan, nan, nan, nan, p, nan, 1), -2);
            assert_eq!(LAPACKE_dgttrs(order, wrong, -1, 1, nan, nan, nan, nan, p, nan, 1), -2);
            assert_eq!(LAPACKE_dgbtrs(order, trans, 1, 0, 0, 1, nan, 1, p, nan, 1), -7); // a NaN is only returned
        });
        assert_eq!(seen, ["DGBTRS", "DGBTRS", "DGTTRS", "DGTTRS"].map(|name| (name.to_string(), 1)));
    }
}
