use super::*;
use crate::tridiagonal::*;

mod factor;
mod solve;

#[derive(Clone, Copy)]
pub(super) struct Span(*const u8, usize, BlasInt);

impl Span {
    pub(super) fn new<T>(p: *const T, n: usize, arg: BlasInt) -> Result<Self, BlasInt> {
        if n > 0 && (p.is_null() || n > isize::MAX as usize / size_of::<T>()) { return Err(arg) }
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

unsafe fn vector<'a, T: Copy + Default>(p: *const T, n: usize) -> Cow<'a, [T]> {
    // SAFETY: caller provides a validated extent and initialized elements when n is nonzero.
    if n == 0 { Cow::Borrowed(&[]) } else { unsafe { col_ref(p, n, 1, n) } }
}

unsafe fn vector_mut<T: Copy + Default>(p: *mut T, n: usize) -> ColMut<T> {
    // SAFETY: caller provides nonoverlapping initialized writable elements when n is nonzero.
    unsafe { ColMut::new(if n == 0 { std::ptr::dangling_mut() } else { p }, None, n, 1, n, false) }
}

pub(super) unsafe fn status(name: Routine, info: *mut BlasInt, f: impl FnOnce() -> Result<BlasInt, BlasInt>) {
    if !given(info) { return }
    // SAFETY: caller provides the aligned status output per Fortran ABI.
    unsafe { super::complex_lapack::lapack_info(name, info, f) };
}

pub(super) use factor::{cgttrf_, dgttrf_, sgttrf_, zgttrf_};
pub(super) use solve::{cgtsv_, cgttrs_, dgtsv_, dgttrs_, sgtsv_, sgttrs_, zgtsv_, zgttrs_};
