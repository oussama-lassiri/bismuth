"""Use the Debian x86-64 BLIS pthread LP64 CBLAS and 64-bit dim_t interfaces."""
from pathlib import Path
src=Path('bench_openblas.rs').read_text()
a=src.index('    if kind.starts_with("mkl")')
src=src[:a]+'''    if kind.starts_with("blis-") {
        let path = std::env::var("KB_BLIS").expect("KB_BLIS");
        let h = open_lib(&path, RTLD_NOW);
        // SAFETY: Debian x86-64 BLIS 2.1, pthread, dim_t i64 and LP64 CBLAS.
        unsafe {
            let ver: unsafe extern "C" fn() -> *const c_char = std::mem::transmute(sym(h, "bli_info_get_version_str"));
            let setn: unsafe extern "C" fn(i64) = std::mem::transmute(sym(h, "bli_thread_set_num_threads"));
            let getn: unsafe extern "C" fn() -> i64 = std::mem::transmute(sym(h, "bli_thread_get_num_threads"));
            Vendor { zgemm: std::mem::transmute(sym(h, "cblas_zgemm")), set_threads: Box::new(move |n| setn(n as i64)), get_threads: Box::new(move || getn() as usize),
                     desc: format!("BLIS {} [{}]", CStr::from_ptr(ver()).to_string_lossy(), path) }
        }
    } else '''+src[a:].lstrip()
src=src.replace('e if e.starts_with("mkl") ||','e if e.starts_with("blis-") || e.starts_with("mkl") ||')
p=Path('vendor3')
p.mkdir(exist_ok=True)
(p/'bench_openblas.rs').write_text(src)
