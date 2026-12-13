//! Zero-dependency CBLAS and Fortran BLAS/LAPACK C ABI (`--features capi` -> `libbismuth.so`).
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use crate::{cgemm, gemm_f32, gemm_f64, syrk_f32, syrk_f64, trsm_f32, trsm_f64, zgemm, CTranspose, Diag, Layout, Side, Transpose, Uplo};
use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};
fn layout(o: c_int) -> Option<Layout> { match o { 101 => Some(Layout::RowMajor), 102 => Some(Layout::ColMajor), _ => None } }
fn trans(t: c_int) -> Option<Transpose> { match t { 111 => Some(Transpose::NoTrans), 112 | 113 => Some(Transpose::Trans), _ => None } }
fn ctrans(t: c_int) -> Option<CTranspose> { match t { 111 => Some(CTranspose::NoTrans), 112 => Some(CTranspose::Trans), 113 => Some(CTranspose::ConjTrans), _ => None } }
fn uplo(u: c_int) -> Option<Uplo> { match u { 121 => Some(Uplo::Upper), 122 => Some(Uplo::Lower), _ => None } }
fn diag(d: c_int) -> Option<Diag> { match d { 131 => Some(Diag::NonUnit), 132 => Some(Diag::Unit), _ => None } }
fn side(s: c_int) -> Option<Side> { match s { 141 => Some(Side::Left), 142 => Some(Side::Right), _ => None } }
fn dims(l: Layout, r: usize, c: usize, ld: usize) -> usize {
    let (a, b) = match l { Layout::ColMajor => (r, c), Layout::RowMajor => (c, r) };
    if a == 0 || b == 0 { 0 } else { (b - 1).saturating_mul(ld).saturating_add(a) }
}
fn overlaps<T>(p1: *const T, n1: usize, p2: *const T, n2: usize) -> bool {
    if n1 == 0 || n2 == 0 || p1.is_null() || p2.is_null() { return false }
    let (a0, b0) = (p1 as usize, p2 as usize);
    a0 < b0.saturating_add(n2 * std::mem::size_of::<T>()) && b0 < a0.saturating_add(n1 * std::mem::size_of::<T>())
}
unsafe fn safe_in<'a, T: Copy>(src: *const T, len: usize, dst: *const T, dlen: usize, buf: &'a mut Vec<T>) -> &'a [T] {
    if len == 0 || src.is_null() { return &[] }
    // SAFETY: caller guarantees `src` is valid for `len` elements of `T` per CBLAS/LAPACK ABI.
    let s = unsafe { std::slice::from_raw_parts(src, len) };
    if overlaps(src, len, dst, dlen) { buf.clear(); buf.extend_from_slice(s); buf } else { s }
}
unsafe fn safe_mut<'a, T>(dst: *mut T, len: usize) -> &'a mut [T] {
    // SAFETY: caller guarantees `dst` is valid and writable for `len` elements of `T`, and `safe_in` copied any alias.
    if len == 0 || dst.is_null() { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(dst, len) } }
}
fn ffi(f: impl FnOnce()) { let _ = catch_unwind(AssertUnwindSafe(f)); }
// SAFETY: caller passes valid non-null complex scalar pointer per CBLAS ABI.
unsafe fn read_c<T: Copy + Default>(p: *const T) -> T { if p.is_null() { T::default() } else { unsafe { *p } } }
macro_rules! cblas_gemm_impl {
    ($name:ident, $ty:ty, $func:ident, $tr:ident, $zero:expr, $alpha_arg:ty, $beta_arg:ty, $get_a:expr, $get_b:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int,
            alpha: $alpha_arg, a: *const $ty, lda: c_int, b: *const $ty, ldb: c_int, beta: $beta_arg, c: *mut $ty, ldc: c_int,
        ) {
            ffi(|| {
                let (Some(lay), Some(ta), Some(tb)) = (layout(order), $tr(ta), $tr(tb)) else { return };
                if m <= 0 || n <= 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || c.is_null() { return }
                let (m, n, k, lda, ldb, ldc) = (m as usize, n as usize, k as usize, lda as usize, ldb as usize, ldc as usize);
                let (al, be): ($ty, $ty) = (($get_a)(alpha), ($get_b)(beta));
                let (ar, ac) = if ta == $tr(111).unwrap() { (m, k) } else { (k, m) };
                let (br, bc) = if tb == $tr(111).unwrap() { (k, n) } else { (n, k) };
                let clen = dims(lay, m, n, ldc);
                let (alen, blen) = if k == 0 || al == $zero { (0, 0) } else { (dims(lay, ar, ac, lda), dims(lay, br, bc, ldb)) };
                let (mut ba, mut bb) = (Vec::new(), Vec::new());
                // SAFETY: validated non-negative dimensions; `safe_in` resolves any overlap with `c` before `safe_mut`.
                let (sa, sb, sc) = unsafe { (safe_in(a, alen, c, clen, &mut ba), safe_in(b, blen, c, clen, &mut bb), safe_mut(c, clen)) };
                $func(lay, ta, tb, m, n, k, al, sa, lda, sb, ldb, be, sc, ldc);
            });
        }
    };
}
cblas_gemm_impl!(cblas_dgemm, f64, gemm_f64, trans, 0.0, f64, f64, |x| x, |x| x);
cblas_gemm_impl!(cblas_sgemm, f32, gemm_f32, trans, 0.0, f32, f32, |x| x, |x| x);
cblas_gemm_impl!(cblas_zgemm, [f64; 2], zgemm, ctrans, [0.0; 2], *const [f64; 2], *const [f64; 2], |p| unsafe { read_c(p) }, |p| unsafe { read_c(p) });
cblas_gemm_impl!(cblas_cgemm, [f32; 2], cgemm, ctrans, [0.0; 2], *const [f32; 2], *const [f32; 2], |p| unsafe { read_c(p) }, |p| unsafe { read_c(p) });
macro_rules! cblas_trsm_impl {
    ($name:ident, $ty:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            order: c_int, sd: c_int, up: c_int, ta: c_int, dg: c_int,
            m: c_int, n: c_int, alpha: $ty, a: *const $ty, lda: c_int, b: *mut $ty, ldb: c_int,
        ) {
            ffi(|| {
                let (Some(lay), Some(sd), Some(up), Some(ta), Some(dg)) = (layout(order), side(sd), uplo(up), trans(ta), diag(dg)) else { return };
                if m <= 0 || n <= 0 || lda <= 0 || ldb <= 0 || b.is_null() { return }
                let (m, n, lda, ldb) = (m as usize, n as usize, lda as usize, ldb as usize);
                let na = if sd == Side::Left { m } else { n };
                let (alen, blen) = (if alpha == 0.0 { 0 } else { dims(lay, na, na, lda) }, dims(lay, m, n, ldb));
                let mut ba = Vec::new();
                // SAFETY: validated dimensions; `safe_in` copies `a` if it aliases `b`.
                let (sa, sb) = unsafe { (safe_in(a, alen, b, blen, &mut ba), safe_mut(b, blen)) };
                $func(lay, sd, up, ta, dg, m, n, alpha, sa, lda, sb, ldb);
            });
        }
    };
}
cblas_trsm_impl!(cblas_dtrsm, f64, trsm_f64);
cblas_trsm_impl!(cblas_strsm, f32, trsm_f32);
macro_rules! cblas_syrk_impl {
    ($name:ident, $ty:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            order: c_int, up: c_int, tr: c_int, n: c_int, k: c_int,
            alpha: $ty, a: *const $ty, lda: c_int, beta: $ty, c: *mut $ty, ldc: c_int,
        ) {
            ffi(|| {
                let (Some(lay), Some(up), Some(tr)) = (layout(order), uplo(up), trans(tr)) else { return };
                if n <= 0 || k < 0 || lda <= 0 || ldc <= 0 || c.is_null() { return }
                let (n, k, lda, ldc) = (n as usize, k as usize, lda as usize, ldc as usize);
                let (ar, ac) = if tr == Transpose::NoTrans { (n, k) } else { (k, n) };
                let (alen, clen) = (if k == 0 || alpha == 0.0 { 0 } else { dims(lay, ar, ac, lda) }, dims(lay, n, n, ldc));
                let mut ba = Vec::new();
                // SAFETY: validated dimensions; `safe_in` copies `a` if it aliases `c`.
                let (sa, sc) = unsafe { (safe_in(a, alen, c, clen, &mut ba), safe_mut(c, clen)) };
                $func(lay, up, tr, n, k, alpha, sa, lda, beta, sc, ldc);
            });
        }
    };
}
cblas_syrk_impl!(cblas_dsyrk, f64, syrk_f64);
cblas_syrk_impl!(cblas_ssyrk, f32, syrk_f32);
