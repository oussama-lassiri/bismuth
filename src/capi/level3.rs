//! Additional BLAS level-3 symbols, implemented on compact, initialized buffers.
use super::*;

fn valid<T>(ptr: *const T, rows: usize, cols: usize, ld: usize) -> bool {
    !ptr.is_null() && ptr.is_aligned() && valid_extent::<T>(rows, cols, ld)
}

/// Caller supplies live, initialized cells at the validated extent.
unsafe fn rect_ref<T: Copy + Default>(ptr: *const T, rows: usize, cols: usize, ld: usize) -> Vec<T> {
    let mut copy = vec![T::default(); rows * cols];
    // SAFETY: the live rectangle is readable per the caller; the private buffer is compact.
    unsafe { copy_cols(ptr, ld, copy.as_mut_ptr(), rows, None, rows, cols) };
    copy
}

macro_rules! scalar_type {
    (val, $ty:ty) => { $ty };
    (ptr, $ty:ty) => { *const $ty };
}
macro_rules! value {
    (val, $p:expr) => { $p };
    (ptr, $p:expr) => {{
        let p = $p;
        if p.is_null() || !p.is_aligned() { return }
        p.read()
    }};
}
macro_rules! forwarded {
    (val, $p:expr) => { value!(ptr, $p) };
    (ptr, $p:expr) => { $p };
}

mod trmm;
mod symm;
mod rankk;
