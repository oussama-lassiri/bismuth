//! Zero-dependency CBLAS and Fortran BLAS/LAPACK C ABI (`--features capi` -> `libbismuth.so`).
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use crate::{cgemm, gemm_f32, gemm_f64, gesv_f64, getrf_f64, getri_f64, getrs_f64, potrf_f64, potri_f64, potrs_f64, syrk_f32, syrk_f64, trsm_f32, trsm_f64, zgemm, zgetrf, zgetri, zgetrs, CTranspose, Diag, Layout, Side, Transpose, Uplo};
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
unsafe fn set_info(p: *mut c_int, v: c_int) { if !p.is_null() { unsafe { *p = v } } } // SAFETY: caller passes valid `info` out-ptr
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
        ffi(|| unsafe { // SAFETY: null-checked LAPACK args; `a` and `ipiv` sized per Fortran ABI.
            if [m, n, lda].iter().any(|p| p.is_null()) { set_info(info, -1); return }
            let (m, n, lda) = (*m, *n, *lda);
            if m < 0 || n < 0 || lda < m.max(1) { set_info(info, if m < 0 { -1 } else if n < 0 { -2 } else { -4 }); return }
            let (m, n, lda) = (m as usize, n as usize, lda as usize);
            if m == 0 || n == 0 { set_info(info, 0); return }
            if a.is_null() || ipiv.is_null() { set_info(info, -3); return }
            let mut piv = vec![0usize; m.min(n)];
            let r = $func(m, n, safe_mut(a, dims(Layout::ColMajor, m, n, lda)), lda, &mut piv);
            for (d, p) in safe_mut(ipiv, piv.len()).iter_mut().zip(piv) { *d = (p + 1) as c_int }
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_getrf!(dgetrf_, f64, getrf_f64); fortran_getrf!(zgetrf_, [f64; 2], zgetrf);
macro_rules! fortran_getrs { ($name:ident, $ty:ty, $func:ident, $tr:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(tr: *const c_char, n: *const c_int, nrhs: *const c_int, a: *const $ty, lda: *const c_int, ipiv: *const c_int, b: *mut $ty, ldb: *const c_int, info: *mut c_int) {
        ffi(|| unsafe { // SAFETY: null-checked LAPACK args; `safe_in` resolves any `a`/`b` aliasing.
            let Some(tr) = f_tr(rd_ch(tr)).and_then($tr) else { set_info(info, -1); return };
            if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -2); return }
            let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
            if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -8 }); return }
            let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
            if n == 0 || nrhs == 0 { set_info(info, 0); return }
            let Some(piv) = rd_piv(ipiv, n) else { set_info(info, -6); return };
            if a.is_null() || b.is_null() { set_info(info, -4); return }
            let (blen, mut ba) = (dims(Layout::ColMajor, n, nrhs, ldb), Vec::new());
            $func(tr, n, nrhs, safe_in(a, Layout::ColMajor, n, n, lda, b, blen, &mut ba), lda, &piv, safe_mut(b, blen), ldb);
            set_info(info, 0);
        });
    }
}; }
fortran_getrs!(dgetrs_, f64, getrs_f64, trans); fortran_getrs!(zgetrs_, [f64; 2], zgetrs, ctrans);
macro_rules! fortran_getri { ($name:ident, $ty:ty, $func:ident, $wset:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $name(n: *const c_int, a: *mut $ty, lda: *const c_int, ipiv: *const c_int, work: *mut $ty, lwork: *const c_int, info: *mut c_int) {
        ffi(|| unsafe { // SAFETY: null-checked LAPACK args; supports `lwork == -1` workspace query.
            if [n, lda, lwork].iter().any(|p| p.is_null()) { set_info(info, -1); return }
            let (n, lda, lw) = (*n, *lda, *lwork);
            if n < 0 || lda < n.max(1) || (lw != -1 && lw < n.max(1)) { set_info(info, if n < 0 { -1 } else if lda < n.max(1) { -3 } else { -6 }); return }
            if lw == -1 { if !work.is_null() { *work = ($wset)(n.max(1) as f64) } set_info(info, 0); return }
            let (n, lda) = (n as usize, lda as usize);
            if n == 0 { set_info(info, 0); return }
            let Some(piv) = rd_piv(ipiv, n) else { set_info(info, -4); return };
            if a.is_null() { set_info(info, -2); return }
            let r = $func(n, safe_mut(a, dims(Layout::ColMajor, n, n, lda)), lda, &piv);
            if r.is_ok() && !work.is_null() { *work = ($wset)(n.max(1) as f64) }
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_getri!(dgetri_, f64, getri_f64, |x| x); fortran_getri!(zgetri_, [f64; 2], zgetri, |x| [x, 0.0]);
#[no_mangle] pub unsafe extern "C" fn dgesv_(n: *const c_int, nrhs: *const c_int, a: *mut f64, lda: *const c_int, ipiv: *mut c_int, b: *mut f64, ldb: *const c_int, info: *mut c_int) {
    ffi(|| unsafe { // SAFETY: null-checked LAPACK args; rejects overlapping `a` and `b`.
        if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -1); return }
        let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
        if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -1 } else if nrhs < 0 { -2 } else if lda < n.max(1) { -4 } else { -7 }); return }
        let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
        if n == 0 { set_info(info, 0); return }
        let (alen, blen) = (dims(Layout::ColMajor, n, n, lda), dims(Layout::ColMajor, n, nrhs, ldb));
        if a.is_null() || ipiv.is_null() || (nrhs > 0 && (b.is_null() || overlaps(a, alen, b, blen))) { set_info(info, -6); return }
        let mut piv = vec![0usize; n];
        let r = gesv_f64(n, nrhs, safe_mut(a, alen), lda, &mut piv, safe_mut(b, blen), ldb);
        for (d, p) in safe_mut(ipiv, n).iter_mut().zip(piv) { *d = (p + 1) as c_int }
        set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
    });
}
macro_rules! fortran_pot { ($name:ident, $func:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, n: *const c_int, a: *mut f64, lda: *const c_int, info: *mut c_int) {
        ffi(|| unsafe { // SAFETY: null-checked LAPACK args.
            let Some(u) = f_up(rd_ch(up)) else { set_info(info, -1); return };
            if n.is_null() || lda.is_null() { set_info(info, -2); return }
            let (n, lda) = (*n, *lda);
            if n < 0 || lda < n.max(1) { set_info(info, if n < 0 { -2 } else { -4 }); return }
            let (n, lda) = (n as usize, lda as usize);
            if n == 0 { set_info(info, 0); return }
            if a.is_null() { set_info(info, -3); return }
            set_info(info, match $func(u, n, safe_mut(a, dims(Layout::ColMajor, n, n, lda)), lda) { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_pot!(dpotrf_, potrf_f64); fortran_pot!(dpotri_, potri_f64);
#[no_mangle] pub unsafe extern "C" fn dpotrs_(up: *const c_char, n: *const c_int, nrhs: *const c_int, a: *const f64, lda: *const c_int, b: *mut f64, ldb: *const c_int, info: *mut c_int) {
    ffi(|| unsafe { // SAFETY: null-checked LAPACK args; `safe_in` resolves any `a`/`b` aliasing.
        let Some(u) = f_up(rd_ch(up)) else { set_info(info, -1); return };
        if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -2); return }
        let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
        if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -7 }); return }
        let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
        if n == 0 || nrhs == 0 { set_info(info, 0); return }
        if a.is_null() || b.is_null() { set_info(info, if a.is_null() { -4 } else { -6 }); return }
        let (blen, mut ba) = (dims(Layout::ColMajor, n, nrhs, ldb), Vec::new());
        potrs_f64(u, n, nrhs, safe_in(a, Layout::ColMajor, n, n, lda, b, blen, &mut ba), lda, safe_mut(b, blen), ldb);
        set_info(info, 0);
    });
}
