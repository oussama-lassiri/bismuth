use crate::Layout;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

thread_local! {
    static TOKEN: AtomicUsize = const { AtomicUsize::new(0) };
    static REQUESTED: Cell<bool> = const { Cell::new(false) };
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Returns a stable token address until this thread exits. Foreign callers
/// must synchronize with thread exit and use only atomic accesses to the token.
#[no_mangle]
pub extern "C" fn openblas_cancel_token() -> *mut usize {
    REQUESTED.set(true);
    TOKEN.with(AtomicUsize::as_ptr)
}

/// # Safety
/// A non-null token must refer to a live issuing thread's cancellation slot.
#[no_mangle]
pub unsafe extern "C" fn openblas_cancel(token: *mut usize, generation: usize) {
    if token.is_null() { return }
    // SAFETY: the caller keeps the issuing thread alive; its token is an aligned
    // AtomicUsize and valid for atomic accesses from any thread.
    let token = unsafe { AtomicUsize::from_ptr(token) };
    let _ = token.compare_exchange(generation, generation | 1, Release, Relaxed);
}

pub(crate) struct Operation {
    token: *const AtomicUsize, // not Send; owned by the issuing thread's TLS
    generation: usize,
}

pub(crate) fn begin() -> Option<Operation> {
    if !REQUESTED.get() || ACTIVE.replace(true) { return None }
    Some(TOKEN.with(|token| {
        let generation = (token.load(Relaxed) | 1).wrapping_add(1);
        token.store(generation, Release);
        Operation { token, generation }
    }))
}

impl Drop for Operation {
    fn drop(&mut self) { ACTIVE.set(false); }
}

impl Operation {
    pub(crate) fn cancelled(&self) -> bool {
        // SAFETY: Operation stays on its issuing thread, whose TLS is still live.
        unsafe { &*self.token }.load(Acquire) != self.generation
    }

    /// Poll between output tiles without splitting a dot product's reduction
    /// or abandoning a batch of pool jobs. One dot is the smallest work unit.
    pub(crate) fn tiles(
        &self, [m, n, k]: [usize; 3], mut gemm: impl FnMut([usize; 2], [usize; 2]),
    ) {
        let tile = ((1usize << 25) / k.max(1)).isqrt().clamp(1, 256);
        for j in (0..n).step_by(tile) {
            for i in (0..m).step_by(tile) {
                if self.cancelled() { return }
                gemm([i, j], [tile.min(m - i), tile.min(n - j)]);
            }
        }
    }
}

pub(crate) fn offset(layout: Layout, transposed: bool, row: usize, col: usize, ld: usize) -> usize {
    if (layout == Layout::RowMajor) ^ transposed { row * ld + col } else { col * ld + row }
}
