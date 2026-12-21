use super::*;
use crate::tridiagonal::*;

mod factor;
mod solve;

#[derive(Clone, Copy)]
pub(super) struct Span(*const u8, usize, BlasInt);

impl Span {
    pub(super) fn new<T>(p: *const T, n: usize, arg: BlasInt) -> Result<Self, BlasInt> {
        if n > 0 && (p.is_null() || !p.is_aligned() || n > isize::MAX as usize / size_of::<T>()) { return Err(arg) }
        Ok(Self(p.cast(), n * size_of::<T>(), arg))
    }

    pub(super) fn disjoint(self, other: Self) -> Result<(), BlasInt> {
        if overlaps(self.0, self.1, other.0, other.1) { Err(other.2) } else { Ok(()) }
    }
}

pub(super) fn check_distinct(operands: &[Span]) -> Result<(), BlasInt> {
    for (i, &span) in operands.iter().enumerate() {
        for &other in &operands[..i] { other.disjoint(span)? }
    }
    Ok(())
}

unsafe fn vector<'a, T>(p: *const T, n: usize) -> &'a [T] {
    // SAFETY: caller provides a validated extent and initialized elements when n is nonzero.
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

unsafe fn vector_mut<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    // SAFETY: caller provides nonoverlapping initialized writable elements when n is nonzero.
    if n == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(p, n) } }
}

pub(super) fn provided<T>(ptr: *const T) -> bool { !ptr.is_null() && ptr.is_aligned() }

pub(super) unsafe fn status(info: *mut BlasInt, f: impl FnOnce() -> Result<BlasInt, BlasInt>) {
    if !provided(info) { return }
    // SAFETY: caller provides the aligned status output per Fortran ABI.
    ffi_info(info, || unsafe { set_info(info, f().unwrap_or_else(|code| code)) });
}

pub(super) use factor::{cgttrf_, dgttrf_, sgttrf_, zgttrf_};
pub(super) use solve::{cgtsv_, cgttrs_, dgtsv_, dgttrs_, sgtsv_, sgttrs_, zgtsv_, zgttrs_};
