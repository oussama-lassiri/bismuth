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
/// Null if the thread has already given its storage back, as in a late exit handler.
#[no_mangle]
pub extern "C" fn openblas_cancel_token() -> *mut usize {
    let Ok(token) = TOKEN.try_with(AtomicUsize::as_ptr) else { return std::ptr::null_mut() };
    if REQUESTED.try_with(|r| r.set(true)).is_err() { return std::ptr::null_mut() }
    token
}

/// # Safety
/// A non-null token must refer to a live issuing thread's cancellation slot.
#[no_mangle]
pub unsafe extern "C" fn openblas_cancel(token: *mut usize, generation: usize) {
    if token.is_null() || !token.is_aligned() { return } // no token of ours is misaligned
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
    if !REQUESTED.try_with(Cell::get).unwrap_or(false) || ACTIVE.try_with(|a| a.replace(true)).unwrap_or(true) { return None }
    let operation = TOKEN.try_with(|token| {
        let generation = (token.load(Relaxed) | 1).wrapping_add(1);
        token.store(generation, Release);
        Operation { token, generation }
    });
    if operation.is_err() { let _ = ACTIVE.try_with(|a| a.set(false)); }
    operation.ok()
}

impl Drop for Operation {
    fn drop(&mut self) { let _ = ACTIVE.try_with(|a| a.set(false)); }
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

#[test]
fn only_an_aligned_token_is_cancelled() {
    let mut words = [2usize; 2];
    let token = words.as_mut_ptr();
    // SAFETY: the misaligned and null tokens must be refused; the last one is a live, aligned word of this thread.
    unsafe {
        openblas_cancel(std::ptr::null_mut(), 2);
        openblas_cancel(token.byte_add(1), 0x0200_0000_0000_0000_u64 as usize); // what a little-endian read there finds
        openblas_cancel(token.byte_add(1), 0);
    }
    assert_eq!(words, [2; 2]);
    // SAFETY: as above.
    unsafe { openblas_cancel(words.as_mut_ptr(), 2) };
    assert_eq!(words, [3, 2]);
}

#[test]
fn a_request_is_seen_by_the_next_operation_only() {
    std::thread::spawn(|| {
        assert!(begin().is_none()); // nobody asked for a token yet
        let token = openblas_cancel_token();
        assert!(!token.is_null() && token == openblas_cancel_token());
        let operation = begin().unwrap();
        assert!(begin().is_none() && !operation.cancelled()); // a nested call has no operation of its own
        // SAFETY: the token of this thread.
        unsafe { openblas_cancel(token, operation.generation) };
        assert!(operation.cancelled());
        drop(operation);
        assert!(!begin().unwrap().cancelled());
    }).join().unwrap();
}
