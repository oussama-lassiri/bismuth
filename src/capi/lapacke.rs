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
