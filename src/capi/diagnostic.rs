use super::{c_char, c_int, BlasInt};
use std::ffi::{c_void, CStr, VaList};
use std::io::{self, Write};
use std::sync::atomic::{AtomicPtr, Ordering::{AcqRel, Acquire}};

pub(super) mod level3;

extern "C" {
    fn vsnprintf(out: *mut c_char, size: usize, fmt: *const c_char, args: VaList<'_>) -> c_int;
    fn printf(fmt: *const c_char, ...) -> c_int;
}

pub type XerblaHandler = unsafe extern "C" fn(*const c_char, *const BlasInt, usize);
pub(super) type Routine = ([u8; 24], usize);
/// The installed handler, or null for the default. A lock here could stay locked for ever in a forked child.
static HANDLER: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

fn handler(installed: *mut c_void) -> XerblaHandler {
    if installed.is_null() { return default_handler }
    // SAFETY: only null and handlers are ever stored in `HANDLER`.
    unsafe { std::mem::transmute::<*mut c_void, XerblaHandler>(installed) }
}

unsafe extern "C" fn default_handler(name: *const c_char, info: *const BlasInt, len: usize) {
    let name = if name.is_null() { c"".as_ptr() } else { name };
    // SAFETY: dispatch supplies len bytes of name unless it is null, and info is null or readable.
    unsafe {
        let number = if info.is_null() { 0 } else { info.read_unaligned() };
        printf(c" ** On entry to %6.*s parameter number %2lld had an illegal value\n".as_ptr(),
            len.min(c_int::MAX as usize) as c_int, name, number as std::ffi::c_longlong);
    }
}

/// Installs a handler, or restores the default when passed NULL. Returns the previous handler.
#[no_mangle]
pub extern "C" fn openblas_set_xerbla(new: Option<XerblaHandler>) -> XerblaHandler {
    handler(HANDLER.swap(new.map_or(std::ptr::null_mut(), |f| f as *mut c_void), AcqRel))
}

unsafe fn dispatch(name: *const c_char, info: *const BlasInt, len: usize) {
    let handler = handler(HANDLER.load(Acquire));
    // SAFETY: the installed C handler is responsible for being callable concurrently.
    unsafe { handler(name, info, len) };
}

/// Reports an illegal argument using the Fortran entry point. Returns zero.
///
/// # Safety
/// A non-null name is readable for len bytes or through its NUL, whichever comes first;
/// info is null or points to a readable BLAS integer.
///
/// C callers pass `len` as a BLAS integer, as OpenBLAS and `bismuth_diagnostic.h` declare it, and Fortran compilers as a
/// `size_t`. Only the digits that both define are used here, and `report` passes on all of them.
#[no_mangle]
pub unsafe extern "C" fn xerbla_(name: *const c_char, info: *const BlasInt, len: usize) -> c_int {
    let limit = if name.is_null() { 0 } else { (len as BlasInt).max(0) as usize };
    let mut length = 0;
    // SAFETY: short-circuiting avoids reads past the first NUL or supplied length.
    while length < limit && unsafe { name.add(length).read() } != 0 { length += 1; }
    // SAFETY: both pointers cover their documented extents for the duration of dispatch.
    unsafe { dispatch(name, info, length) };
    0
}

static ENTRY: unsafe extern "C" fn(*const c_char, *const BlasInt, usize) -> c_int = xerbla_;

pub(super) const fn routine(symbol: &str) -> Routine {
    let source = symbol.as_bytes();
    let start = if source[0] == b'c' && source[1] == b'b' { 6 } else if source[0] == b'L' { 8 } else { 0 }; // cblas_, LAPACKE_
    let mut bytes = [b' '; 24];
    let mut end = 0;
    let stop = if source[source.len() - 1] == b'_' { source.len() - 1 } else { source.len() };
    while start + end < stop {
        bytes[end] = source[start + end].to_ascii_uppercase();
        end += 1;
    }
    // OpenBLAS pads standard names to six characters, and its complex GER entry
    // points other than CGERC have one extra trailing space.
    if end == 5 && (bytes[0] == b'Z' || (bytes[0] == b'C' && bytes[4] == b'U'))
        && bytes[1] == b'G' && bytes[2] == b'E' && bytes[3] == b'R' {
        end = 7;
    }
    (bytes, if end < 6 { 6 } else { end })
}

pub(super) const fn routine_with_space(symbol: &str) -> Routine {
    let (bytes, len) = routine(symbol);
    (bytes, len + 1)
}

#[cold]
pub(super) fn report((mut name, len): Routine, info: BlasInt) {
    name[len..].fill(0);
    // SAFETY: the address of a function. A volatile read keeps the compiler from assuming that it is the one above:
    // the dynamic linker puts the program's own `xerbla_` here if it has one, as BLAS promises.
    let entry = unsafe { std::ptr::read_volatile(&ENTRY) };
    // SAFETY: the local name, which ends with NUL, and info live until the callback returns.
    unsafe { entry(name.as_ptr().cast(), &info, len) };
}

/// Tests OpenBLAS argument conditions in priority order, using its one-based Fortran
/// parameter numbers (and zero for an invalid CBLAS layout).
#[inline]
pub(super) fn invalid(name: Routine, checks: &[(BlasInt, bool)]) -> bool {
    if let Some(&(info, _)) = checks.iter().find(|(_, bad)| *bad) {
        report(name, info);
        true
    } else {
        false
    }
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

/// The illegal arguments that `f` reports. The handler stays installed, because tests run side by side, and keeps the
/// reports of each thread apart.
#[cfg(test)]
pub(super) fn reported(f: impl FnOnce()) -> Vec<(String, BlasInt)> {
    thread_local!(static SEEN: std::cell::RefCell<Vec<(String, BlasInt)>> = const { std::cell::RefCell::new(Vec::new()) });
    unsafe extern "C" fn record(name: *const c_char, info: *const BlasInt, len: usize) {
        // SAFETY: `dispatch` passes `len` readable bytes and a readable number.
        let (name, info) = unsafe { (std::slice::from_raw_parts(name.cast::<u8>(), len), info.read_unaligned()) };
        SEEN.with_borrow_mut(|seen| seen.push((String::from_utf8_lossy(name).trim_end().to_string(), info)));
    }
    openblas_set_xerbla(Some(record));
    SEEN.take();
    f();
    SEEN.take()
}

#[test]
fn the_default_report_needs_neither_a_name_nor_a_number() {
    // SAFETY: null pointers are allowed, and the others are readable.
    unsafe {
        default_handler(std::ptr::null(), std::ptr::null(), 0);
        default_handler(c"PROBE".as_ptr(), std::ptr::null(), 5);
        default_handler(c"PROBE".as_ptr(), &3, 5);
    }
}

#[test]
fn a_name_length_counts_in_either_width() {
    let name = c"PROBE and more";
    // C callers may leave anything in the upper half of the register; a negative length is an empty name.
    let lengths = [(5, "PROBE"), (99, "PROBE and more"), (usize::MAX, "")];
    for (len, want) in lengths {
        // SAFETY: the name ends with NUL, and the number is readable.
        let seen = reported(|| unsafe { xerbla_(name.as_ptr(), &4, len); });
        assert_eq!(seen, [(want.to_string(), 4)]);
    }
    #[cfg(all(target_pointer_width = "64", not(feature = "ilp64")))]
    // SAFETY: as above.
    assert_eq!(reported(|| unsafe { xerbla_(name.as_ptr(), &4, 0x7700_0000_0005); }), [("PROBE".to_string(), 4)]);
}
