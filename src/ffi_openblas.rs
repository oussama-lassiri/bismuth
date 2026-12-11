//! Bindings to the system OpenBLAS: CBLAS GEMM plus runtime identity and
//! thread control. Compiled only for tests and the `bench` feature; linked by
//! build.rs into test and bin targets only.
//!
//! Self-contained on purpose: `tests/correctness.rs` includes this file with
//! `#[path]`, so it must not refer to `crate::` items.

#![allow(dead_code)]

use core::ffi::{c_char, c_int, CStr};

pub const CBLAS_ROW_MAJOR: c_int = 101;
pub const CBLAS_COL_MAJOR: c_int = 102;
pub const CBLAS_NO_TRANS: c_int = 111;
pub const CBLAS_TRANS: c_int = 112;

extern "C" {
    pub fn cblas_dgemm(
        order: c_int,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );
    pub fn cblas_sgemm(
        order: c_int,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
    pub fn openblas_get_corename() -> *mut c_char;
    pub fn openblas_get_config() -> *mut c_char;
    pub fn openblas_get_num_threads() -> c_int;
    pub fn openblas_set_num_threads(num_threads: c_int);
}

fn cstr(p: *const c_char) -> String {
    assert!(!p.is_null(), "OpenBLAS returned a null string");
    // SAFETY: OpenBLAS returns pointers to static NUL-terminated strings.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// `openblas_get_corename()` verbatim.
pub fn corename() -> String {
    // SAFETY: no arguments; returns a static string.
    cstr(unsafe { openblas_get_corename() })
}

/// `openblas_get_config()` verbatim.
pub fn config() -> String {
    // SAFETY: no arguments; returns a static string.
    cstr(unsafe { openblas_get_config() })
}

pub fn num_threads() -> usize {
    // SAFETY: no arguments.
    unsafe { openblas_get_num_threads() as usize }
}

pub fn set_num_threads(n: usize) {
    // SAFETY: plain integer argument.
    unsafe { openblas_set_num_threads(n as c_int) }
}

/// Minimal BLAS length of a stored `rows x cols` matrix, panicking on a bad ld.
fn min_len(row_major: bool, rows: usize, cols: usize, ld: usize) -> usize {
    let (minor, major) = if row_major { (cols, rows) } else { (rows, cols) };
    assert!(ld >= minor.max(1), "ld {ld} < {minor}");
    if minor == 0 || major == 0 { 0 } else { ld * (major - 1) + minor }
}

#[allow(clippy::too_many_arguments)]
fn checked(row_major: bool, ta: bool, tb: bool, m: usize, n: usize, k: usize, lens: [usize; 3], lds: [usize; 3]) {
    let (ar, ac) = if ta { (k, m) } else { (m, k) };
    let (br, bc) = if tb { (n, k) } else { (k, n) };
    assert!(lens[0] >= min_len(row_major, ar, ac, lds[0]), "A too short");
    assert!(lens[1] >= min_len(row_major, br, bc, lds[1]), "B too short");
    assert!(lens[2] >= min_len(row_major, m, n, lds[2]), "C too short");
    for d in [m, n, k, lds[0], lds[1], lds[2]] {
        assert!(d <= c_int::MAX as usize, "dimension exceeds OpenBLAS int");
    }
}

fn enums(row_major: bool, ta: bool, tb: bool) -> (c_int, c_int, c_int) {
    let t = |x: bool| if x { CBLAS_TRANS } else { CBLAS_NO_TRANS };
    (if row_major { CBLAS_ROW_MAJOR } else { CBLAS_COL_MAJOR }, t(ta), t(tb))
}

/// Bounds-checked `cblas_dgemm`.
#[allow(clippy::too_many_arguments)]
pub fn dgemm(
    row_major: bool, ta: bool, tb: bool, m: usize, n: usize, k: usize,
    alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize,
    beta: f64, c: &mut [f64], ldc: usize,
) {
    checked(row_major, ta, tb, m, n, k, [a.len(), b.len(), c.len()], [lda, ldb, ldc]);
    let (o, x, y) = enums(row_major, ta, tb);
    // SAFETY: lengths and leading dimensions were checked against the BLAS contract above.
    unsafe {
        cblas_dgemm(o, x, y, m as c_int, n as c_int, k as c_int, alpha, a.as_ptr(), lda as c_int,
            b.as_ptr(), ldb as c_int, beta, c.as_mut_ptr(), ldc as c_int)
    }
}

/// Bounds-checked `cblas_sgemm`.
#[allow(clippy::too_many_arguments)]
pub fn sgemm(
    row_major: bool, ta: bool, tb: bool, m: usize, n: usize, k: usize,
    alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize,
    beta: f32, c: &mut [f32], ldc: usize,
) {
    checked(row_major, ta, tb, m, n, k, [a.len(), b.len(), c.len()], [lda, ldb, ldc]);
    let (o, x, y) = enums(row_major, ta, tb);
    // SAFETY: lengths and leading dimensions were checked against the BLAS contract above.
    unsafe {
        cblas_sgemm(o, x, y, m as c_int, n as c_int, k as c_int, alpha, a.as_ptr(), lda as c_int,
            b.as_ptr(), ldb as c_int, beta, c.as_mut_ptr(), ldc as c_int)
    }
}
