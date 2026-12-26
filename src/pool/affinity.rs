use super::{capi, workers};
use std::ffi::{c_int, c_void};
use std::os::unix::thread::{JoinHandleExt, RawPthread};

const ESRCH: c_int = 3;
const EFAULT: c_int = 14;
const EINVAL: c_int = 22;

unsafe extern "C" {
    fn __errno_location() -> *mut c_int;
    fn pthread_self() -> RawPthread;
    fn pthread_getaffinity_np(thread: RawPthread, size: usize, mask: *mut c_void) -> c_int;
    fn pthread_setaffinity_np(thread: RawPthread, size: usize, mask: *mut c_void) -> c_int;
}

unsafe fn affinity(
    index: c_int, size: usize, mask: *mut c_void,
    operation: unsafe extern "C" fn(RawPthread, usize, *mut c_void) -> c_int,
) -> c_int {
    let active = capi::limit();
    if index < 0 || index as usize >= active {
        // SAFETY: Linux libc provides a writable thread-local errno slot.
        unsafe { *__errno_location() = EINVAL };
        return -1;
    }
    if size == 0 { return EINVAL }
    if mask.is_null() { return EFAULT }
    let thread = if index as usize == active - 1 {
        // SAFETY: pthread_self always returns the current thread's handle.
        unsafe { pthread_self() }
    } else {
        let Some(worker) = workers().get(index as usize) else { return ESRCH };
        worker.handle.as_pthread_t()
    };
    // SAFETY: the handle identifies the current thread or a persistent worker,
    // and the caller supplies the mask storage required by the chosen operation.
    unsafe { operation(thread, size, mask) }
}

/// # Safety
/// A non-null mask for a valid index must be writable for at least `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn openblas_getaffinity(index: c_int, size: usize, mask: *mut c_void) -> c_int {
    // SAFETY: the caller supplies the required writable mask storage.
    unsafe { affinity(index, size, mask, pthread_getaffinity_np) }
}

/// # Safety
/// A non-null mask for a valid index must be readable for at least `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn openblas_setaffinity(index: c_int, size: usize, mask: *mut c_void) -> c_int {
    // SAFETY: the caller supplies the required readable mask storage.
    unsafe { affinity(index, size, mask, pthread_setaffinity_np) }
}
