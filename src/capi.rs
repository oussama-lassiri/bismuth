//! Zero-dependency CBLAS and Fortran BLAS/LAPACK C ABI (`--features capi` -> `libbismuth.so`).
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use crate::{cgemm, gemm_f32, gemm_f64, getrf_f32, getrf_f64, getri_f32, getri_f64, getrs_f32, getrs_f64, potrf_f32, potrf_f64, potri_f32, potri_f64, potrs_f32, potrs_f64, syrk_f32, syrk_f64, trsm_f32, trsm_f64, zgemm, zgetrf, zgetri, zgetrs, CTranspose, Diag, Layout, Side, Transpose, Uplo};
use std::ffi::{c_char, c_int};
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
unsafe fn safe_in<'a, T: Copy + Default>(src: *const T, l: Layout, r: usize, c: usize, ld: usize, dst: *const T, dlen: usize, buf: &'a mut Vec<T>) -> &'a [T] {
    let len = dims(l, r, c, ld);
    if len == 0 || src.is_null() { return &[] }
    if overlaps(src, len, dst, dlen) {
        let (a, b) = match l { Layout::ColMajor => (r, c), Layout::RowMajor => (c, r) };
        buf.clear(); buf.resize(len, T::default());
        // SAFETY: copy only live `a x b` elements so uninitialized stride gaps are never read.
        for j in 0..b { unsafe { std::ptr::copy_nonoverlapping(src.add(j * ld), buf.as_mut_ptr().add(j * ld), a); } }
        return buf;
    }
    // SAFETY: caller guarantees `src` covers live matrix elements per CBLAS/LAPACK ABI; no overlap with `dst`.
    unsafe { std::slice::from_raw_parts(src, len) }
}
unsafe fn scale_rect<T: Copy>(l: Layout, r: usize, c: usize, ld: usize, dst: *mut T, zero: T, is_zero: bool, mul: impl Fn(T) -> T) {
    let (a, b) = match l { Layout::ColMajor => (r, c), Layout::RowMajor => (c, r) };
    // SAFETY: caller guarantees `dst` is writable for `a` elements per each of `b` lines at stride `ld`.
    for j in 0..b { for i in 0..a { unsafe { let p = dst.add(j * ld + i); if is_zero { p.write(zero) } else { *p = mul(*p) } } } }
}
unsafe fn scale_tri<T: Copy>(l: Layout, u: Uplo, n: usize, ld: usize, dst: *mut T, zero: T, is_zero: bool, mul: impl Fn(T) -> T) {
    let upper = matches!((l, u), (Layout::ColMajor, Uplo::Upper) | (Layout::RowMajor, Uplo::Lower));
    // SAFETY: caller guarantees active triangle of `n x n` `dst` at stride `ld` is writable.
    for j in 0..n { let rng = if upper { 0..j + 1 } else { j..n };
        for i in rng { unsafe { let p = dst.add(j * ld + i); if is_zero { p.write(zero) } else { *p = mul(*p) } } } }
}
unsafe fn safe_mut<'a, T>(dst: *mut T, len: usize) -> &'a mut [T] {
    // SAFETY: caller guarantees `dst` is valid and writable for `len` elements of `T`, and `safe_in` copied any alias.
    if len == 0 || dst.is_null() { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(dst, len) } }
}
fn ffi(f: impl FnOnce()) { let _ = catch_unwind(AssertUnwindSafe(f)); }
// SAFETY: caller passes valid non-null complex scalar pointer per CBLAS ABI.
unsafe fn read_c<T: Copy + Default>(p: *const T) -> T { if p.is_null() { T::default() } else { unsafe { *p } } }
macro_rules! cblas_gemm_impl {
    ($name:ident, $ty:ty, $func:ident, $tr:ident, $zero:expr, $alpha_arg:ty, $beta_arg:ty, $get_a:expr, $get_b:expr, $mul:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int,
            alpha: $alpha_arg, a: *const $ty, lda: c_int, b: *const $ty, ldb: c_int, beta: $beta_arg, c: *mut $ty, ldc: c_int,
        ) {
            ffi(|| {
                let (Some(lay), Some(ta), Some(tb)) = (layout(order), $tr(ta), $tr(tb)) else { return };
                if m <= 0 || n <= 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || c.is_null() { return }
                let (m, n, k, lda, ldb, ldc) = (m as usize, n as usize, k as usize, lda as usize, ldb as usize, ldc as usize);
                let (al, be): ($ty, $ty) = (($get_a)(alpha), ($get_b)(beta));
                if k == 0 || al == $zero { unsafe { scale_rect(lay, m, n, ldc, c, $zero, be == $zero, |x| ($mul)(be, x)) }; return }
                let (ar, ac) = if ta == $tr(111).unwrap() { (m, k) } else { (k, m) };
                let (br, bc) = if tb == $tr(111).unwrap() { (k, n) } else { (n, k) };
                let clen = dims(lay, m, n, ldc);
                let (mut ba, mut bb) = (Vec::new(), Vec::new());
                // SAFETY: validated non-negative dimensions; `safe_in` copies any alias of `c` before `beta == 0` zeros `c` or `safe_mut`.
                let (sa, sb) = unsafe { (safe_in(a, lay, ar, ac, lda, c, clen, &mut ba), safe_in(b, lay, br, bc, ldb, c, clen, &mut bb)) };
                if be == $zero { unsafe { scale_rect(lay, m, n, ldc, c, $zero, true, |x| x) } }
                let sc = unsafe { safe_mut(c, clen) };
                $func(lay, ta, tb, m, n, k, al, sa, lda, sb, ldb, be, sc, ldc);
            });
        }
    };
}
cblas_gemm_impl!(cblas_dgemm, f64, gemm_f64, trans, 0.0, f64, f64, |x| x, |x| x, |b, x| b * x);
cblas_gemm_impl!(cblas_sgemm, f32, gemm_f32, trans, 0.0, f32, f32, |x| x, |x| x, |b, x| b * x);
cblas_gemm_impl!(cblas_zgemm, [f64; 2], zgemm, ctrans, [0.0; 2], *const [f64; 2], *const [f64; 2], |p| unsafe { read_c(p) }, |p| unsafe { read_c(p) }, |b: [f64; 2], x: [f64; 2]| [b[0]*x[0] - b[1]*x[1], b[0]*x[1] + b[1]*x[0]]);
cblas_gemm_impl!(cblas_cgemm, [f32; 2], cgemm, ctrans, [0.0; 2], *const [f32; 2], *const [f32; 2], |p| unsafe { read_c(p) }, |p| unsafe { read_c(p) }, |b: [f32; 2], x: [f32; 2]| [b[0]*x[0] - b[1]*x[1], b[0]*x[1] + b[1]*x[0]]);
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
                if alpha == 0.0 { unsafe { scale_rect(lay, m, n, ldb, b, 0.0, true, |x| x) }; return }
                let (na, blen, mut ba) = (if sd == Side::Left { m } else { n }, dims(lay, m, n, ldb), Vec::new());
                // SAFETY: validated dimensions; `safe_in` copies `a` if it aliases `b`.
                let (sa, sb) = unsafe { (safe_in(a, lay, na, na, lda, b, blen, &mut ba), safe_mut(b, blen)) };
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
                if k == 0 || alpha == 0.0 { unsafe { scale_tri(lay, up, n, ldc, c, 0.0, beta == 0.0, |x| beta * x) }; return }
                let (ar, ac) = if tr == Transpose::NoTrans { (n, k) } else { (k, n) };
                let (clen, mut ba) = (dims(lay, n, n, ldc), Vec::new());
                // SAFETY: validated dimensions; `safe_in` copies `a` if it aliases `c` before `beta == 0` zeros `c`.
                let sa = unsafe { safe_in(a, lay, ar, ac, lda, c, clen, &mut ba) };
                if beta == 0.0 { unsafe { scale_tri(lay, up, n, ldc, c, 0.0, true, |x| x) } }
                let sc = unsafe { safe_mut(c, clen) };
                $func(lay, up, tr, n, k, alpha, sa, lda, beta, sc, ldc);
            });
        }
    };
}
cblas_syrk_impl!(cblas_dsyrk, f64, syrk_f64);
cblas_syrk_impl!(cblas_ssyrk, f32, syrk_f32);
unsafe fn rd_ch(p: *const c_char) -> u8 { if p.is_null() { 0 } else { unsafe { *p as u8 }.to_ascii_uppercase() } }
fn f_tr(c: u8) -> Option<c_int> { match c { b'N' => Some(111), b'T' => Some(112), b'C' => Some(113), _ => None } }
fn f_up(c: u8) -> Option<Uplo> { match c { b'U' => Some(Uplo::Upper), b'L' => Some(Uplo::Lower), _ => None } }
// One Fortran option letter to its CBLAS code: `first` gives `code`, `second` gives `code + 1`.
fn f_opt(c: u8, first: u8, second: u8, code: c_int) -> Option<c_int> { if c == first { Some(code) } else if c == second { Some(code + 1) } else { None } }
macro_rules! fortran_trsm { ($name:ident, $cblas:ident, $ty:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $name(sd: *const c_char, up: *const c_char, ta: *const c_char, dg: *const c_char, m: *const c_int, n: *const c_int,
        al: *const $ty, a: *const $ty, la: *const c_int, b: *mut $ty, lb: *const c_int) {
        if [m, n, la, lb].iter().any(|p| p.is_null()) || al.is_null() { return }
        // SAFETY: null-checked Fortran scalar pointers; delegates to the aliasing-safe, unwind-catching CBLAS implementation.
        unsafe { let (Some(sd), Some(up), Some(ta), Some(dg)) = (f_opt(rd_ch(sd), b'L', b'R', 141), f_opt(rd_ch(up), b'U', b'L', 121),
                f_tr(rd_ch(ta)), f_opt(rd_ch(dg), b'N', b'U', 131)) else { return };
            $cblas(102, sd, up, ta, dg, *m, *n, *al, a, *la, b, *lb) }
    }
} }
fortran_trsm!(dtrsm_, cblas_dtrsm, f64); fortran_trsm!(strsm_, cblas_strsm, f32);
macro_rules! fortran_syrk { ($name:ident, $cblas:ident, $ty:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, tr: *const c_char, n: *const c_int, k: *const c_int,
        al: *const $ty, a: *const $ty, la: *const c_int, be: *const $ty, c: *mut $ty, lc: *const c_int) {
        if [n, k, la, lc].iter().any(|p| p.is_null()) || al.is_null() || be.is_null() { return }
        // SAFETY: null-checked Fortran scalar pointers; delegates to the aliasing-safe, unwind-catching CBLAS implementation.
        unsafe { let (Some(up), Some(tr)) = (f_opt(rd_ch(up), b'U', b'L', 121), f_tr(rd_ch(tr))) else { return };
            $cblas(102, up, tr, *n, *k, *al, a, *la, *be, c, *lc) }
    }
} }
fortran_syrk!(dsyrk_, cblas_dsyrk, f64); fortran_syrk!(ssyrk_, cblas_ssyrk, f32);
unsafe fn set_info(p: *mut c_int, v: c_int) { if !p.is_null() { unsafe { *p = v } } } // SAFETY: caller passes valid `info` out-ptr
fn ffi_info(info: *mut c_int, f: impl FnOnce()) { if catch_unwind(AssertUnwindSafe(f)).is_err() { unsafe { set_info(info, -1) } } } // SAFETY: prevents stale `info` on unwind
unsafe fn wr_piv(ipiv: *mut c_int, piv: &[usize]) {
    // SAFETY: caller passes writable `ipiv` for `piv.len()` c_ints (raw write handles uninitialized Fortran storage).
    for (i, &p) in piv.iter().enumerate() { unsafe { ipiv.add(i).write((p + 1) as c_int) } }
}
unsafe fn rd_rect<T: Copy + Default>(p: *const T, m: usize, n: usize, ld: usize) -> Vec<T> {
    let mut v = vec![T::default(); m * n];
    // SAFETY: reads only live m x n column-major cells; skips uninitialized stride padding.
    for j in 0..n { unsafe { std::ptr::copy_nonoverlapping(p.add(j * ld), v.as_mut_ptr().add(j * m), m) } }
    v
}
unsafe fn wr_rect<T: Copy>(p: *mut T, v: &[T], m: usize, n: usize, ld: usize) {
    // SAFETY: writes only live m x n column-major cells via raw pointer (safe for uninit padding).
    for j in 0..n { unsafe { std::ptr::copy_nonoverlapping(v.as_ptr().add(j * m), p.add(j * ld), m) } }
}
unsafe fn rd_tri<T: Copy + Default>(p: *const T, u: Uplo, n: usize, ld: usize) -> Vec<T> {
    let mut v = vec![T::default(); n * n];
    // SAFETY: reads only active uplo triangle; opposite triangle and stride padding may be uninitialized.
    for j in 0..n { let rng = if u == Uplo::Upper { 0..j + 1 } else { j..n }; for i in rng { unsafe { v[j * n + i] = p.add(j * ld + i).read() } } }
    v
}
unsafe fn wr_tri<T: Copy>(p: *mut T, v: &[T], u: Uplo, n: usize, ld: usize) {
    // SAFETY: writes only active uplo triangle via raw pointer; opposite triangle and padding untouched.
    for j in 0..n { let rng = if u == Uplo::Upper { 0..j + 1 } else { j..n }; for i in rng { unsafe { p.add(j * ld + i).write(v[j * n + i]) } } }
}
fn f32_work_ceil(n: usize) -> f32 { let f = n as f32; if (f as usize) < n { f32::from_bits(f.to_bits() + 1) } else { f } }
unsafe fn rd_piv(p: *const c_int, n: usize) -> Option<Vec<usize>> {
    if p.is_null() { return None }
    // SAFETY: caller passes `ipiv` with `n` 1-based Fortran pivot indices (`i+1..=n`).
    let s = unsafe { std::slice::from_raw_parts(p, n) };
    s.iter().enumerate().map(|(i, &v)| (v >= (i as c_int) + 1 && (v as usize) <= n).then(|| (v - 1) as usize)).collect()
}
macro_rules! fortran_gemm { ($name:ident, $cblas:ident, $ty:ty, $d:tt) => {
    #[no_mangle] pub unsafe extern "C" fn $name(ta: *const c_char, tb: *const c_char, m: *const c_int, n: *const c_int, k: *const c_int,
        al: *const $ty, a: *const $ty, la: *const c_int, b: *const $ty, lb: *const c_int, be: *const $ty, c: *mut $ty, lc: *const c_int) {
        if [m, n, k, la, lb, lc].iter().any(|p| p.is_null()) || al.is_null() || be.is_null() { return }
        // SAFETY: null-checked Fortran scalar pointers; delegates to aliasing-safe CBLAS implementation.
        unsafe { let (Some(ta), Some(tb)) = (f_tr(rd_ch(ta)), f_tr(rd_ch(tb))) else { return };
            fortran_gemm!(@c $d $cblas, ta, tb, *m, *n, *k, al, a, *la, b, *lb, be, c, *lc); }
    }
}; (@c val $f:ident, $ta:expr, $tb:expr, $m:expr, $n:expr, $k:expr, $al:expr, $a:expr, $la:expr, $b:expr, $lb:expr, $be:expr, $c:expr, $lc:expr) => { $f(102,$ta,$tb,$m,$n,$k,*$al,$a,$la,$b,$lb,*$be,$c,$lc) };
   (@c ptr $f:ident, $ta:expr, $tb:expr, $m:expr, $n:expr, $k:expr, $al:expr, $a:expr, $la:expr, $b:expr, $lb:expr, $be:expr, $c:expr, $lc:expr) => { $f(102,$ta,$tb,$m,$n,$k,$al,$a,$la,$b,$lb,$be,$c,$lc) }; }
fortran_gemm!(dgemm_, cblas_dgemm, f64, val); fortran_gemm!(sgemm_, cblas_sgemm, f32, val);
fortran_gemm!(zgemm_, cblas_zgemm, [f64; 2], ptr); fortran_gemm!(cgemm_, cblas_cgemm, [f32; 2], ptr);
macro_rules! fortran_getrf { ($name:ident, $ty:ty, $func:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(m: *const c_int, n: *const c_int, a: *mut $ty, lda: *const c_int, ipiv: *mut c_int, info: *mut c_int) {
        ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args; `a` and `ipiv` sized per Fortran ABI.
            if [m, n, lda].iter().any(|p| p.is_null()) { set_info(info, -1); return }
            let (m, n, lda) = (*m, *n, *lda);
            if m < 0 || n < 0 || lda < m.max(1) { set_info(info, if m < 0 { -1 } else if n < 0 { -2 } else { -4 }); return }
            let (m, n, lda) = (m as usize, n as usize, lda as usize);
            if m == 0 || n == 0 { set_info(info, 0); return }
            if a.is_null() || ipiv.is_null() { set_info(info, if a.is_null() { -3 } else { -5 }); return }
            let (mut piv, mut sa) = (vec![0usize; m.min(n)], rd_rect(a, m, n, lda));
            let r = $func(m, n, &mut sa, m, &mut piv);
            wr_rect(a, &sa, m, n, lda);
            wr_piv(ipiv, &piv);
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_getrf!(dgetrf_, f64, getrf_f64); fortran_getrf!(sgetrf_, f32, getrf_f32); fortran_getrf!(zgetrf_, [f64; 2], zgetrf);
macro_rules! fortran_getrs { ($name:ident, $ty:ty, $func:ident, $tr:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(tr: *const c_char, n: *const c_int, nrhs: *const c_int, a: *const $ty, lda: *const c_int, ipiv: *const c_int, b: *mut $ty, ldb: *const c_int, info: *mut c_int) {
        ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args; `safe_in` resolves any `a`/`b` aliasing.
            let Some(tr) = f_tr(rd_ch(tr)).and_then($tr) else { set_info(info, -1); return };
            if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -2); return }
            let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
            if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -8 }); return }
            let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
            if n == 0 || nrhs == 0 { set_info(info, 0); return }
            let Some(piv) = rd_piv(ipiv, n) else { set_info(info, -6); return };
            if a.is_null() || b.is_null() { set_info(info, if a.is_null() { -4 } else { -7 }); return }
            let (sa, mut sb) = (rd_rect(a, n, n, lda), rd_rect(b, n, nrhs, ldb));
            $func(tr, n, nrhs, &sa, n, &piv, &mut sb, n);
            wr_rect(b, &sb, n, nrhs, ldb);
            set_info(info, 0);
        });
    }
}; }
fortran_getrs!(dgetrs_, f64, getrs_f64, trans); fortran_getrs!(sgetrs_, f32, getrs_f32, trans); fortran_getrs!(zgetrs_, [f64; 2], zgetrs, ctrans);
macro_rules! fortran_getri { ($name:ident, $ty:ty, $func:ident, $wset:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $name(n: *const c_int, a: *mut $ty, lda: *const c_int, ipiv: *const c_int, work: *mut $ty, lwork: *const c_int, info: *mut c_int) {
        ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args; supports `lwork == -1` workspace query.
            if [n, lda, lwork].iter().any(|p| p.is_null()) { set_info(info, -1); return }
            let (n, lda, lw) = (*n, *lda, *lwork);
            if n < 0 || lda < n.max(1) || (lw != -1 && lw < n.max(1)) { set_info(info, if n < 0 { -1 } else if lda < n.max(1) { -3 } else { -6 }); return }
            if lw == -1 { if !work.is_null() { work.write(($wset)(n.max(1) as usize)) } set_info(info, 0); return }
            let (n, lda) = (n as usize, lda as usize);
            if n == 0 { if !work.is_null() { work.write(($wset)(1)) } set_info(info, 0); return }
            let Some(piv) = rd_piv(ipiv, n) else { set_info(info, -4); return };
            if a.is_null() { set_info(info, -2); return }
            let mut sa = rd_rect(a, n, n, lda);
            let r = $func(n, &mut sa, n, &piv);
            wr_rect(a, &sa, n, n, lda);
            if r.is_ok() && !work.is_null() { work.write(($wset)(n.max(1))) }
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_getri!(dgetri_, f64, getri_f64, |x| x as f64); fortran_getri!(sgetri_, f32, getri_f32, f32_work_ceil); fortran_getri!(zgetri_, [f64; 2], zgetri, |x| [x as f64, 0.0]);
macro_rules! fortran_gesv { ($name:ident, $ty:ty, $rf:ident, $rs:ident, $nt:expr) => {
#[no_mangle] pub unsafe extern "C" fn $name(n: *const c_int, nrhs: *const c_int, a: *mut $ty, lda: *const c_int, ipiv: *mut c_int, b: *mut $ty, ldb: *const c_int, info: *mut c_int) {
    ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args; factors even at nrhs==0, leaves B untouched on singularity.
        if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -1); return }
        let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
        if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -1 } else if nrhs < 0 { -2 } else if lda < n.max(1) { -4 } else { -7 }); return }
        let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
        if n == 0 { set_info(info, 0); return }
        let (alen, blen) = (dims(Layout::ColMajor, n, n, lda), dims(Layout::ColMajor, n, nrhs, ldb));
        if a.is_null() || ipiv.is_null() || (nrhs > 0 && (b.is_null() || overlaps(a, alen, b, blen))) { set_info(info, if a.is_null() { -3 } else if ipiv.is_null() { -5 } else { -6 }); return }
        let (mut piv, mut sa) = (vec![0usize; n], rd_rect(a, n, n, lda));
        let r = $rf(n, n, &mut sa, n, &mut piv);
        wr_rect(a, &sa, n, n, lda);
        wr_piv(ipiv, &piv);
        if r.is_ok() && nrhs > 0 { let mut sb = rd_rect(b, n, nrhs, ldb); $rs($nt, n, nrhs, &sa, n, &piv, &mut sb, n); wr_rect(b, &sb, n, nrhs, ldb); }
        set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
    });
} }; }
fortran_gesv!(dgesv_, f64, getrf_f64, getrs_f64, Transpose::NoTrans); fortran_gesv!(sgesv_, f32, getrf_f32, getrs_f32, Transpose::NoTrans); fortran_gesv!(zgesv_, [f64; 2], zgetrf, zgetrs, CTranspose::NoTrans);
macro_rules! fortran_pot { ($name:ident, $ty:ty, $func:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, n: *const c_int, a: *mut $ty, lda: *const c_int, info: *mut c_int) {
        ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args.
            let Some(u) = f_up(rd_ch(up)) else { set_info(info, -1); return };
            if n.is_null() || lda.is_null() { set_info(info, -2); return }
            let (n, lda) = (*n, *lda);
            if n < 0 || lda < n.max(1) { set_info(info, if n < 0 { -2 } else { -4 }); return }
            let (n, lda) = (n as usize, lda as usize);
            if n == 0 { set_info(info, 0); return }
            if a.is_null() { set_info(info, -3); return }
            let mut sa = rd_tri(a, u, n, lda);
            let r = $func(u, n, &mut sa, n);
            wr_tri(a, &sa, u, n, lda);
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_pot!(dpotrf_, f64, potrf_f64); fortran_pot!(dpotri_, f64, potri_f64); fortran_pot!(spotrf_, f32, potrf_f32); fortran_pot!(spotri_, f32, potri_f32);
macro_rules! fortran_potrs { ($name:ident, $ty:ty, $func:ident) => {
#[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, n: *const c_int, nrhs: *const c_int, a: *const $ty, lda: *const c_int, b: *mut $ty, ldb: *const c_int, info: *mut c_int) {
    ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args; `safe_in` resolves any `a`/`b` aliasing.
        let Some(u) = f_up(rd_ch(up)) else { set_info(info, -1); return };
        if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -2); return }
        let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
        if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -7 }); return }
        let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
        if n == 0 || nrhs == 0 { set_info(info, 0); return }
        if a.is_null() || b.is_null() { set_info(info, if a.is_null() { -4 } else { -6 }); return }
        let (sa, mut sb) = (rd_tri(a, u, n, lda), rd_rect(b, n, nrhs, ldb));
        $func(u, n, nrhs, &sa, n, &mut sb, n);
        wr_rect(b, &sb, n, nrhs, ldb);
        set_info(info, 0);
    });
} }; }
fortran_potrs!(dpotrs_, f64, potrs_f64); fortran_potrs!(spotrs_, f32, potrs_f32);

// --- Opaque 4D Wilson-Clover Multi-RHS Dirac C ABI (C/MPI drop-in for QCDlib/openQCD) ---
pub struct BismuthDirac(crate::dirac::op::DiracOp);

#[no_mangle]
pub unsafe extern "C" fn bismuth_dirac_setup(
    lt: c_int, lx: c_int, ly: c_int, lz: c_int, m0: f64, c_sw: f64, links18_lex: *const f64,
) -> *mut BismuthDirac {
    let mut out = core::ptr::null_mut();
    ffi(|| unsafe {
        // SAFETY: validated even dims >= 2; if links18_lex is non-null it holds vol*4*18 finite f64s.
        if [lt, lx, ly, lz].iter().any(|&d| d < 2 || d % 2 != 0) || !m0.is_finite() || !c_sw.is_finite() { return; }
        let lat = crate::dirac::Lattice::new([lt as usize, lx as usize, ly as usize, lz as usize]);
        let mut gf = crate::dirac::GaugeField::unit(lat.clone());
        if !links18_lex.is_null() {
            for lex in 0..lat.vol {
                let id = lat.eo_of_lex[lex];
                for mu in 0..4 {
                    let base = (lex * 4 + mu) * 18;
                    let mut u = [[[0.0; 2]; 3]; 3];
                    for r in 0..3 { for c in 0..3 {
                        u[r][c] = [*links18_lex.add(base + (r*3 + c)*2), *links18_lex.add(base + (r*3 + c)*2 + 1)];
                    }}
                    gf.links[id * 4 + mu] = crate::dirac::su3_project(u);
                }
            }
        }
        out = Box::into_raw(Box::new(BismuthDirac(crate::dirac::op::DiracOp::new(&gf, m0, c_sw))));
    });
    out
}

#[no_mangle]
pub unsafe extern "C" fn bismuth_dirac_destroy(op: *mut BismuthDirac) {
    if op.is_null() { return; }
    // SAFETY: pointer was created by Box::into_raw in bismuth_dirac_setup.
    ffi(|| unsafe { drop(Box::from_raw(op)); });
}
#[no_mangle]
pub extern "C" fn bismuth_trim_scratch() -> usize {
    let mut b = 0;
    ffi(|| { b = crate::trim_scratch(); });
    b
}

#[no_mangle]
pub unsafe extern "C" fn bismuth_dirac_solve_mrhs(
    op: *const BismuthDirac, nrhs: c_int, rhs_lex: *const f64, sol_lex: *mut f64,
    tol: f64, max_iters: c_int, out_iters: *mut c_int, out_max_res: *mut f64,
) -> c_int {
    let mut rc: c_int = -1;
    ffi(|| unsafe {
        // SAFETY: validates all pointers/bounds; reads rhs into fresh Rust Vecs and writes sol via raw ptr (uninit/alias safe).
        if op.is_null() || rhs_lex.is_null() || sol_lex.is_null() || nrhs <= 0 || max_iters <= 0 || !(tol > 0.0 && tol.is_finite()) { rc = -2; return; }
        let dop = &(*op).0;
        let (vol, nr) = (dop.lat.vol, nrhs as usize);
        let mut bs = vec![vec![[[[0.0; 2]; 3]; 4]; vol]; nr];
        for r in 0..nr {
            let r_base = r * vol * 24;
            for lex in 0..vol {
                let id = dop.lat.eo_of_lex[lex];
                let p = rhs_lex.add(r_base + lex * 24);
                for sp in 0..4 { for c in 0..3 {
                    let k = (sp*3 + c) * 2;
                    bs[r][id][sp][c] = [*p.add(k), *p.add(k + 1)];
                }}
            }
        }
        let (xs, st) = if nr == 1 {
            let (x, s) = crate::dirac::solver::solve_single_bicgstab(dop, &bs[0], tol, max_iters as usize);
            (vec![x], s)
        } else {
            crate::dirac::solver::solve_mrhs_bicgstab(dop, &bs, tol, max_iters as usize)
        };
        for r in 0..nr {
            let r_base = r * vol * 24;
            for lex in 0..vol {
                let id = dop.lat.eo_of_lex[lex];
                let p = sol_lex.add(r_base + lex * 24);
                for sp in 0..4 { for c in 0..3 {
                    let k = (sp*3 + c) * 2;
                    p.add(k).write(xs[r][id][sp][c][0]);
                    p.add(k + 1).write(xs[r][id][sp][c][1]);
                }}
            }
        }
        if !out_iters.is_null() { out_iters.write(st.inner_matvecs as c_int); }
        if !out_max_res.is_null() { out_max_res.write(st.max_true_rel_res); }
        rc = if st.converged && st.max_true_rel_res.is_finite() && st.max_true_rel_res <= tol { 0 } else { 1 };
    });
    rc
}
