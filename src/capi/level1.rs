//! BLAS vector operands: foreign stride gaps need not contain initialized elements.
use super::{given, BlasInt};

mod dot;
mod reduce;
mod update;

#[derive(Clone, Copy)]
pub(super) struct Vector {
    pub(super) len: usize,
    step: isize,
    start: isize,
}

impl Vector {
    /// Negative increments use BLAS's low-address base convention.
    pub(super) fn new<T>(n: BlasInt, ptr: *const T, inc: BlasInt) -> Option<Self> {
        if n <= 0 || ptr.is_null() { return None }
        let len = usize::try_from(n).ok()?;
        let step = isize::try_from(inc).ok()?;
        let last = (len - 1).checked_mul(step.unsigned_abs())?;
        if last >= isize::MAX as usize / size_of::<T>() { return None }
        let start = if step < 0 { last as isize } else { 0 };
        Some(Self { len, step, start })
    }

    pub(super) fn at(self, i: usize) -> usize {
        (self.start + i as isize * self.step) as usize
    }

    /// The first element and the step to the next. `ptr` is the one that `new` checked.
    pub(super) fn line<T>(self, ptr: *const T) -> (*const T, isize) { (ptr.wrapping_offset(self.start), self.step) }
    pub(super) fn line_mut<T>(self, ptr: *mut T) -> (*mut T, isize) { (ptr.wrapping_offset(self.start), self.step) }

    pub(super) fn indices(self) -> impl Iterator<Item = usize> {
        (0..self.len).map(move |i| self.at(i))
    }
}
mod rotation;
mod extensions;
