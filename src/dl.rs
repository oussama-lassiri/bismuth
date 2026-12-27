//! Bench/test-only runtime loader for the OpenBLAS and OpenBLAS+LAPACK references (glibc >= 2.34 dlopen).
use core::ffi::{c_char, c_int, c_void, CStr};
use std::{env::var, ffi::CString, path::Path, ptr::null_mut, sync::OnceLock};
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dladdr(addr: *const c_void, info: *mut [*const c_void; 4]) -> c_int; // Dl_info: 4 pointer-sized fields
}
// The loader's flags differ between systems. Only glibc has RTLD_DEEPBIND; elsewhere it is 0 and `lapack()`'s check of
// the defining file rejects a reference that bound to the linked copy.
const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "linux")]
const RTLD: [c_int; 3] = [0x4, 0x0, 0x8]; // glibc: NOLOAD, LOCAL, DEEPBIND
#[cfg(target_os = "macos")]
const RTLD: [c_int; 3] = [0x10, 0x4, 0x0];
#[cfg(target_os = "freebsd")]
const RTLD: [c_int; 3] = [0x2000, 0x0, 0x0];
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "freebsd")))]
const RTLD: [c_int; 3] = [0x0, 0x0, 0x0]; // unknown system: no optional flag
const RTLD_NOLOAD: c_int = RTLD[0]; const RTLD_LOCAL: c_int = RTLD[1]; const RTLD_DEEPBIND: c_int = RTLD[2];
static BLAS: OnceLock<Lib> = OnceLock::new(); static LAPACK: OnceLock<Lib> = OnceLock::new();
static MKL: OnceLock<Lib> = OnceLock::new();
/// A reference library: the global symbol scope (null handle, `RTLD_DEFAULT`) or a `dlopen` handle never closed.
pub struct Lib { handle: *mut c_void, path: String, is_mkl: bool }
// SAFETY: the handle is RTLD_DEFAULT or never closed (valid on any thread); `&Lib` only passes it to thread-safe dlsym.
unsafe impl Send for Lib {} unsafe impl Sync for Lib {}
fn dl_err() -> String {
    // SAFETY: dlerror returns null or a valid C string, copied here before any further dl* call.
    let msg = unsafe { let p = dlerror(); (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned()) };
    msg.unwrap_or_else(|| "no dlerror".into())
}
fn open(path: &str, flags: c_int) -> *mut c_void {
    let c = CString::new(path).expect("library path contains NUL");
    unsafe { dlopen(c.as_ptr(), flags) } // SAFETY: `c` is a valid NUL-terminated string that outlives the call.
}
fn lapack_sibling() -> String {
    let linked = Path::new(env!("BISMUTH_OPENBLAS_LIB"));
    let sibling_of = linked.parent().and_then(Path::parent)
        .and_then(|dir| dir.file_name().map(|name| (dir, name)));
    let Some((install, name)) = sibling_of else {
        panic!("Cannot infer a LAPACK sibling for {}; set BISMUTH_LAPACK_LIB to a separate OpenBLAS+LAPACK library", linked.display());
    };
    let mut sibling = name.to_os_string();
    sibling.push("-lapack");
    let lib = install.with_file_name(sibling).join("lib/libopenblas.so");
    assert!(lib.is_file(), "LAPACK sibling {} not found; set BISMUTH_LAPACK_LIB to a separate OpenBLAS+LAPACK library", lib.display());
    lib.into_os_string().into_string().expect("LAPACK sibling is not UTF-8")
}
/// The file `dladdr` reports as defining the loaded symbol `name` at address `f`.
fn defining_file(f: *mut c_void, name: &str) -> String {
    let mut info = [core::ptr::null(); 4];
    // SAFETY: `f` is a loaded symbol's address; on success info[0] (dli_fname) is null or a valid C string.
    assert!(unsafe { dladdr(f, &mut info) } != 0 && !info[0].is_null(), "dladdr({name}) failed");
    // SAFETY: checked non-null above; it names an object that is never unloaded.
    unsafe { CStr::from_ptr(info[0].cast()) }.to_string_lossy().into_owned()
}
impl Lib {
    /// BLAS reference: the global symbol scope (OpenBLAS), or Intel oneMKL when `BISMUTH_REF=mkl`.
    pub fn blas() -> &'static Lib {
        if var("BISMUTH_REF").ok().as_deref() == Some("mkl") { return Self::mkl(); }
        BLAS.get_or_init(|| {
            // Keep the linked BLAS even under --as-needed when all callers use dynamic lookup.
            std::hint::black_box(crate::ffi_openblas::cblas_dgemm as *const ());
            let f = Lib { handle: null_mut(), path: "global scope (is OpenBLAS linked?)".into(), is_mkl: false }.find("cblas_dgemm");
            Lib { handle: null_mut(), path: defining_file(f.unwrap_or_else(|e| panic!("{e}")), "cblas_dgemm"), is_mkl: false }
        })
    }
    /// Intel oneMKL 2025.3 reference (`$BISMUTH_MKL_LIB`, else loader search for `libmkl_rt.so.2`).
    pub fn mkl() -> &'static Lib {
        MKL.get_or_init(|| {
            let path = var("BISMUTH_MKL_LIB").unwrap_or_else(|_| "libmkl_rt.so.2".into());
            let lib = Lib { handle: open(&path, RTLD_NOW | RTLD_LOCAL), path, is_mkl: true };
            assert!(!lib.handle.is_null(), "dlopen({}) failed: {}", lib.path, dl_err());
            let _ = lib.find("cblas_dgemm").unwrap_or_else(|e| panic!("{e}: not an MKL runtime"));
            let _ = lib.find("MKL_Set_Num_Threads").unwrap_or_else(|e| panic!("{e}: not an MKL runtime"));
            lib
        })
    }
    /// LAPACK reference: `$BISMUTH_LAPACK_LIB`, else the linked BLAS install's `-lapack` sibling.
    /// Uses Intel oneMKL instead when `BISMUTH_REF=mkl`.
    pub fn lapack() -> &'static Lib {
        if var("BISMUTH_REF").ok().as_deref() == Some("mkl") { return Self::mkl(); }
        LAPACK.get_or_init(|| {
            let path = var("BISMUTH_LAPACK_LIB").unwrap_or_else(|_| lapack_sibling());
            assert!(RTLD_NOLOAD == 0 || open(&path, RTLD_NOW | RTLD_NOLOAD).is_null(), "LAPACK reference {path} is already loaded (the \
                linked BLAS, or bound without RTLD_DEEPBIND); point BISMUTH_LAPACK_LIB at a separate OpenBLAS+LAPACK");
            let lib = Lib { handle: open(&path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND), path, is_mkl: false };
            assert!(!lib.handle.is_null(), "dlopen({}) failed: {}", lib.path, dl_err());
            let getrf = lib.find("dgetrf_").unwrap_or_else(|e| panic!("{e}: not an OpenBLAS build with LAPACK"));
            let own = lib.find("openblas_set_num_threads").unwrap_or_else(|e| panic!("{e}: not an OpenBLAS build"));
            let linked = Lib { handle: null_mut(), path: String::new(), is_mkl: false }.find("openblas_set_num_threads").ok();
            assert_ne!(Some(own), linked, "{}: openblas_set_num_threads is the linked copy's, not its own", lib.path);
            let canon = |p: &str| std::fs::canonicalize(p).unwrap_or_else(|e| panic!("canonicalize({p}) failed: {e}"));
            for (name, f) in [("dgetrf_", getrf), ("openblas_set_num_threads", own)] {
                let file = defining_file(f, name);
                assert_eq!(canon(&file), canon(&lib.path), "LAPACK reference {}: {name} is defined in {file}, \
                    not in the opened file itself; point BISMUTH_LAPACK_LIB at the real library", lib.path);
            }
            lib
        })
    }
    /// The C library of Bismuth that is measured through its own interface: `$BISMUTH_CABI_LIB`.
    pub fn cabi() -> &'static Lib {
        static CABI: OnceLock<Lib> = OnceLock::new();
        CABI.get_or_init(|| {
            let path = var("BISMUTH_CABI_LIB").expect("BISMUTH_CABI_LIB must name a libbismuth.so");
            let lib = Lib { handle: open(&path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND), path, is_mkl: false };
            assert!(!lib.handle.is_null(), "dlopen({}) failed: {}", lib.path, dl_err());
            let _ = lib.find("bismuth_trim_scratch").unwrap_or_else(|e| panic!("{e}: not Bismuth"));
            lib
        })
    }
    /// Clears `dlerror`, then looks up `name`; the error carries the loader's diagnostic.
    fn find(&self, name: &str) -> Result<*mut c_void, String> {
        let (c, _) = (CString::new(name).expect("symbol name contains NUL"), dl_err());
        // SAFETY: the handle is RTLD_DEFAULT or a never-closed dlopen handle, and `c` is NUL-terminated.
        let p = unsafe { dlsym(self.handle, c.as_ptr()) };
        if p.is_null() { Err(format!("symbol {name} not found in {}: {}", self.path, dl_err())) } else { Ok(p) }
    }
    /// Looks up `name` with dlsym; panics with the name and the loader's diagnostic if it is missing.
    /// # Safety
    /// `F` must be the exact `unsafe extern "C" fn` type of the symbol.
    pub unsafe fn sym<F: Copy>(&self, name: &str) -> F {
        assert_eq!(core::mem::size_of::<F>(), core::mem::size_of::<usize>(), "sym: F is not pointer-sized");
        let p = self.find(name).unwrap_or_else(|e| panic!("{e}"));
        // SAFETY: F is pointer-sized (asserted above) and, by the caller's contract, the symbol's fn type.
        unsafe { core::mem::transmute_copy::<*mut c_void, F>(&p) }
    }
    /// Sets this copy's thread count to `n`; panics unless the effective count reads back as `n`.
    /// # Safety
    /// No other thread may use this reference library during the call (the setter mutates unsynchronized globals).
    pub unsafe fn set_threads(&self, n: usize) {
        let n = c_int::try_from(n).expect("thread count overflows c_int");
        let got = if self.is_mkl {
            // SAFETY: MKL exports these three C symbols; exclusivity is the caller's contract.
            unsafe {
                self.sym::<unsafe extern "C" fn(c_int)>("MKL_Set_Dynamic")(0);
                self.sym::<unsafe extern "C" fn(c_int)>("MKL_Set_Num_Threads")(n);
                self.sym::<unsafe extern "C" fn() -> c_int>("MKL_Get_Max_Threads")()
            }
        } else {
            // SAFETY: OpenBLAS exports both symbols with exactly these C signatures; exclusivity is the caller's contract.
            unsafe { self.sym::<unsafe extern "C" fn(c_int)>("openblas_set_num_threads")(n);
                self.sym::<unsafe extern "C" fn() -> c_int>("openblas_get_num_threads")() }
        };
        assert_eq!(got, n, "{}: thread count = {got} after setting {n}", self.path);
    }
    /// The file this library was opened from (for `blas()`, the file providing `cblas_dgemm`).
    pub fn path(&self) -> &str { &self.path }
}
