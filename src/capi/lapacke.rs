use super::*;
use std::sync::atomic::AtomicBool;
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

const WORK_MEMORY_ERROR: BlasInt = -1010;
const TRANSPOSE_MEMORY_ERROR: BlasInt = -1011;
static NAN_CHECK: AtomicBool = AtomicBool::new(true);
#[no_mangle]
pub extern "C" fn LAPACKE_set_nancheck(flag: c_int) { NAN_CHECK.store(flag != 0, Relaxed); }
#[no_mangle]
pub extern "C" fn LAPACKE_get_nancheck() -> c_int { NAN_CHECK.load(Relaxed) as c_int }
fn run(action: impl FnOnce() -> Result<BlasInt, BlasInt>) -> BlasInt {
    catch_unwind(AssertUnwindSafe(action))
        .map_or(TRANSPOSE_MEMORY_ERROR, |result| result.unwrap_or_else(|arg| arg))
}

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
