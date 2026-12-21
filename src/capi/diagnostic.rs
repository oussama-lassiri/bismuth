use super::{c_char, c_int, BlasInt};
use std::ffi::{CStr, VaList};
use std::io::{self, Write};

extern "C" {
    fn vsnprintf(out: *mut c_char, size: usize, fmt: *const c_char, args: VaList<'_>) -> c_int;
}

/// Writes the explicitly requested CBLAS diagnostic to stderr and terminates with exit status -1.
///
/// # Safety
/// Non-null strings must be readable through their terminators. Variadic arguments must
/// match the format string as in C printf. Ordinary BLAS argument validation does not call this.
#[no_mangle]
pub unsafe extern "C" fn cblas_xerbla(p: BlasInt, rout: *const c_char, form: *const c_char, args: ...) {
    let mut err = io::stderr().lock();
    if p != 0 {
        let _ = write!(err, "Parameter {p} to routine ");
        if !rout.is_null() {
            // SAFETY: the C caller supplies a readable nul-terminated routine name.
            let _ = err.write_all(unsafe { CStr::from_ptr(rout) }.to_bytes());
        }
        let _ = err.write_all(b" was incorrect\n");
    }
    if !form.is_null() {
        let mut buffer = [0u8; 1024];
        // SAFETY: output extent is correct and C caller supplies the initialized format and matching arguments.
        let len = unsafe { vsnprintf(buffer.as_mut_ptr().cast(), buffer.len(), form, args.clone()) };
        if let Ok(len) = usize::try_from(len) {
            if len < buffer.len() {
                let _ = err.write_all(&buffer[..len]);
            } else {
                let mut longer = Vec::new();
                if longer.try_reserve_exact(len + 1).is_ok() {
                    longer.resize(len + 1, 0u8);
                    // SAFETY: same arguments and format, with an independently sized writable buffer.
                    let written = unsafe { vsnprintf(longer.as_mut_ptr().cast(), longer.len(), form, args) };
                    if let Ok(written) = usize::try_from(written) {
                        let _ = err.write_all(&longer[..written.min(len)]);
                    }
                }
            }
        }
    }
    let _ = err.flush();
    drop(err);
    std::process::exit(-1)
}
