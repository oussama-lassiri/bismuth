//! Zero-dependency CBLAS and Fortran BLAS/LAPACK C ABI (`--features capi` -> `libbismuth.so`).
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use crate::{cgemm, gemm_f32, gemm_f64, getrf_f32, getrf_f64, getri_f32, getri_f64, getrs_f32, getrs_f64, potrf_f32, potrf_f64, potri_f32, potri_f64, syrk_f32, syrk_f64, trsm_f32, trsm_f64, zgemm, zgetrf, zgetri, zgetrs, CTranspose, Diag, Layout, Side, Transpose, Uplo};
use std::borrow::Cow;
use std::ffi::{c_char, c_int};
use std::ops::{Range, Sub};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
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
fn ffi_info(info: *mut c_int, f: impl FnOnce()) { if catch_unwind(AssertUnwindSafe(f)).is_err() { unsafe { set_info(info, -1) } } } // SAFETY: prevents stale `info` on unwind
unsafe fn wr_piv(ipiv: *mut c_int, piv: &[usize]) {
    // SAFETY: caller passes writable `ipiv` for `piv.len()` c_ints (raw write handles uninitialized Fortran storage).
    for (i, &p) in piv.iter().enumerate() { unsafe { ipiv.add(i).write((p + 1) as c_int) } }
}
/// Rows of column `j` that a LAPACK operand defines: all `m`, or just one triangle.
fn live_rows(part: Option<Uplo>, m: usize, j: usize) -> Range<usize> {
    match part {
        None => 0..m,
        Some(Uplo::Upper) => 0..j + 1,
        Some(Uplo::Lower) => j..m,
    }
}

/// Copies the live cells of an `m x n` column-major operand, in parallel once it outgrows the caches.
///
/// # Safety
/// The live cells are readable at `src` and writable at `dst` for their strides, and the two do not overlap.
unsafe fn copy_cols<T: Copy>(
    src: *const T,
    lds: usize,
    dst: *mut T,
    ldd: usize,
    part: Option<Uplo>,
    m: usize,
    n: usize,
) {
    const CHUNK: usize = 16;
    // `AtomicPtr` only makes the two base addresses shareable between workers.
    let (src, dst) = (AtomicPtr::new(src.cast_mut()), AtomicPtr::new(dst));
    let next = AtomicUsize::new(0);
    let work = || loop {
        let first = next.fetch_add(CHUNK, Relaxed);
        if first >= n {
            break;
        }
        for j in first..n.min(first + CHUNK) {
            let rows = live_rows(part, m, j);
            // SAFETY: live cells only, per the caller; each column is claimed once, so writes are disjoint.
            // A byte copy needs no alignment.
            unsafe {
                let from = src.load(Relaxed).add(j * lds + rows.start).cast::<u8>();
                let to = dst.load(Relaxed).add(j * ldd + rows.start).cast::<u8>();
                std::ptr::copy_nonoverlapping(from, to, rows.len() * size_of::<T>());
            }
        }
    };
    let threads = if m * n >= 1 << 18 {
        crate::pool::threads().min(n.div_ceil(CHUNK))
    } else {
        1
    };
    if threads > 1 {
        crate::pool::run(threads, &work);
    } else {
        work();
    }
}

/// Whether `m x n` cells at `p` form one gap-free, aligned block that a slice may cover.
fn is_packed<T>(p: *const T, m: usize, n: usize, ld: usize) -> bool {
    let bytes = m
        .checked_mul(n)
        .and_then(|len| len.checked_mul(size_of::<T>()));
    (ld == m || n == 1) && p.is_aligned() && bytes.is_some_and(|b| b <= isize::MAX as usize)
}

/// Read-only `m x n` operand with leading dimension `m`: borrowed if packed, else a compact copy.
///
/// # Safety
/// All `m x n` cells are initialized and nothing writes to them while the result is in use.
unsafe fn col_ref<'a, T: Copy + Default>(
    p: *const T,
    m: usize,
    n: usize,
    ld: usize,
) -> Cow<'a, [T]> {
    if is_packed(p, m, n, ld) {
        // SAFETY: packed, aligned and initialized per the caller; there is no padding to expose.
        return Cow::Borrowed(unsafe { std::slice::from_raw_parts(p, m * n) });
    }
    let mut copy = vec![T::default(); m * n];
    // SAFETY: the caller's live cells go into a fresh buffer of exactly m * n elements.
    unsafe { copy_cols(p, ld, copy.as_mut_ptr(), m, None, m, n) };
    Cow::Owned(copy)
}

/// Mutable `m x n` operand with leading dimension `m`. Packed storage is used in place. Strided, triangular or
/// aliased storage goes through a compact copy whose live cells are written back on drop, but not on unwind.
struct ColMut<T: Copy> {
    ptr: *mut T,
    ld: usize,
    part: Option<Uplo>,
    m: usize,
    n: usize,
    copy: Option<Vec<T>>,
}

impl<T: Copy + Default> ColMut<T> {
    /// # Safety
    /// The live cells are initialized, writable and not accessed elsewhere while the guard lives. If another
    /// operand may overlap them, `aliased` is set and that operand is no longer used when the guard drops.
    unsafe fn new(
        ptr: *mut T,
        part: Option<Uplo>,
        m: usize,
        n: usize,
        ld: usize,
        aliased: bool,
    ) -> Self {
        let copy = (part.is_some() || aliased || !is_packed(ptr, m, n, ld)).then(|| {
            let mut copy = vec![T::default(); m * n];
            // SAFETY: the caller's live cells go into a fresh buffer of exactly m * n elements.
            unsafe { copy_cols(ptr, ld, copy.as_mut_ptr(), m, part, m, n) };
            copy
        });
        ColMut {
            ptr,
            ld,
            part,
            m,
            n,
            copy,
        }
    }

    fn slice(&mut self) -> &mut [T] {
        match &mut self.copy {
            Some(copy) => copy,
            // SAFETY: `new` found the block packed and aligned; the caller promised exclusive, initialized cells.
            None => unsafe { std::slice::from_raw_parts_mut(self.ptr, self.m * self.n) },
        }
    }
}

impl<T: Copy> Drop for ColMut<T> {
    fn drop(&mut self) {
        if let Some(copy) = self.copy.as_ref().filter(|_| !std::thread::panicking()) {
            // SAFETY: writes back exactly the live cells that `new` read; opposite triangle and padding stay untouched.
            unsafe {
                copy_cols(
                    copy.as_ptr(),
                    self.m,
                    self.ptr,
                    self.ld,
                    self.part,
                    self.m,
                    self.n,
                )
            };
        }
    }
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
            let mut piv = vec![0usize; m.min(n)];
            let r = $func(m, n, ColMut::new(a, None, m, n, lda, false).slice(), m, &mut piv);
            wr_piv(ipiv, &piv);
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_getrf!(dgetrf_, f64, getrf_f64); fortran_getrf!(sgetrf_, f32, getrf_f32); fortran_getrf!(zgetrf_, [f64; 2], zgetrf);
macro_rules! fortran_getrs { ($name:ident, $ty:ty, $func:ident, $tr:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(tr: *const c_char, n: *const c_int, nrhs: *const c_int, a: *const $ty, lda: *const c_int, ipiv: *const c_int, b: *mut $ty, ldb: *const c_int, info: *mut c_int) {
        ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args; a `b` that overlaps `a` is solved in a copy, written back after the last use of `a`.
            let Some(tr) = f_tr(rd_ch(tr)).and_then($tr) else { set_info(info, -1); return };
            if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -2); return }
            let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
            if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -8 }); return }
            let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
            if n == 0 || nrhs == 0 { set_info(info, 0); return }
            let Some(piv) = rd_piv(ipiv, n) else { set_info(info, -6); return };
            if a.is_null() || b.is_null() { set_info(info, if a.is_null() { -4 } else { -7 }); return }
            let aliased = overlaps(a, dims(Layout::ColMajor, n, n, lda), b, dims(Layout::ColMajor, n, nrhs, ldb));
            let mut sb = ColMut::new(b, None, n, nrhs, ldb, aliased);
            $func(tr, n, nrhs, &col_ref(a, n, n, lda), n, &piv, sb.slice(), n);
            drop(sb);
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
            let r = $func(n, ColMut::new(a, None, n, n, lda, false).slice(), n, &piv);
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
        let (mut piv, mut sa) = (vec![0usize; n], ColMut::new(a, None, n, n, lda, false));
        let r = $rf(n, n, sa.slice(), n, &mut piv);
        wr_piv(ipiv, &piv);
        if r.is_ok() && nrhs > 0 { $rs($nt, n, nrhs, sa.slice(), n, &piv, ColMut::new(b, None, n, nrhs, ldb, false).slice(), n); }
        drop(sa);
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
            let r = $func(u, n, ColMut::new(a, Some(u), n, n, lda, false).slice(), n);
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as c_int });
        });
    }
}; }
fortran_pot!(dpotrf_, f64, potrf_f64); fortran_pot!(dpotri_, f64, potri_f64); fortran_pot!(spotrf_, f32, potrf_f32); fortran_pot!(spotri_, f32, potri_f32);
type Trsm<T> = fn(Layout, Side, Uplo, Transpose, Diag, usize, usize, T, &[T], usize, &mut [T], usize);
type Gemm<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);

/// Solves `A X = B` from a Cholesky factor whose opposite triangle and padding may be uninitialized, so only live
/// cells are read. Many right-hand sides: copy the triangle once and run two full TRSMs. Few: go through bounded
/// private tiles, solving one diagonal block, then subtracting its product from the rows still to be solved.
/// `b` is packed `n x nrhs`.
///
/// # Safety
/// The `uplo` triangle at `a` is initialized for stride `lda`, and nothing writes to it during the call.
unsafe fn potrs_tiled<T>(
    trsm: Trsm<T>,
    gemm: Gemm<T>,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: *const T,
    lda: usize,
    b: &mut [T],
) where
    T: Copy + Default + From<i8> + Send + Sync + Sub<Output = T>,
{
    const NB: usize = 256;
    let (one, zero, col) = (T::from(1), T::default(), Layout::ColMajor);
    let passes = match uplo {
        Uplo::Lower => [Transpose::NoTrans, Transpose::Trans],
        Uplo::Upper => [Transpose::Trans, Transpose::NoTrans],
    };
    if nrhs >= NB {
        let mut tri = vec![zero; n * n];
        // SAFETY: the stored triangle is live, and `tri` is a fresh, initialized buffer of n * n elements.
        unsafe { copy_cols(a, lda, tri.as_mut_ptr(), n, Some(uplo), n, n) };
        for trans in passes {
            trsm(
                col,
                Side::Left,
                uplo,
                trans,
                Diag::NonUnit,
                n,
                nrhs,
                one,
                &tri,
                n,
                b,
                n,
            );
        }
        return;
    }
    let (mut tri, mut x) = (Vec::new(), Vec::new());
    let spare = Mutex::new(Vec::<(Vec<T>, Vec<T>)>::new()); // tile and product buffers, reused by later blocks
    let a = AtomicPtr::new(a.cast_mut()); // shared base address, only read
    for (pass, trans) in passes.into_iter().enumerate() {
        let blocks = n.div_ceil(NB);
        for k in 0..blocks {
            let start = NB * if pass == 0 { k } else { blocks - 1 - k };
            let end = n.min(start + NB);
            let w = end - start;
            tri.resize(w * w, zero);
            // SAFETY: the stored triangle of this diagonal block is live, and `tri` holds w * w elements.
            unsafe {
                copy_cols(
                    a.load(Relaxed).add(start * lda + start),
                    lda,
                    tri.as_mut_ptr(),
                    w,
                    Some(uplo),
                    w,
                    w,
                )
            };
            trsm(
                col,
                Side::Left,
                uplo,
                trans,
                Diag::NonUnit,
                w,
                nrhs,
                one,
                &tri,
                w,
                &mut b[start..],
                n,
            );

            let rest = if pass == 0 { end..n } else { 0..start };
            if rest.is_empty() {
                continue;
            }
            x.clear();
            for solved in b.chunks(n) {
                x.extend_from_slice(&solved[start..end]);
            }
            let (next, out) = (AtomicUsize::new(rest.start), Mutex::new(&mut *b));
            let work = || {
                let (mut tile, mut prod) = spare.lock().unwrap().pop().unwrap_or_default();
                loop {
                    let row = next.fetch_add(NB, Relaxed);
                    if row >= rest.end {
                        break;
                    }
                    let h = NB.min(rest.end - row);
                    // Stored position and shape of the h x w block of op(A).
                    let (i, j, r, c) = if trans == Transpose::NoTrans {
                        (row, start, h, w)
                    } else {
                        (start, row, w, h)
                    };
                    if tile.len() < h * w {
                        tile.resize(h * w, zero);
                    }
                    if prod.len() < h * nrhs {
                        prod.resize(h * nrhs, zero);
                    }
                    // SAFETY: rows i..i + r of columns j..j + c lie strictly inside the stored triangle.
                    unsafe {
                        copy_cols(
                            a.load(Relaxed).add(j * lda + i),
                            lda,
                            tile.as_mut_ptr(),
                            r,
                            None,
                            r,
                            c,
                        )
                    };
                    gemm(
                        col,
                        trans,
                        Transpose::NoTrans,
                        h,
                        nrhs,
                        w,
                        one,
                        &tile,
                        r,
                        &x,
                        w,
                        zero,
                        &mut prod,
                        h,
                    );
                    let mut out = out.lock().unwrap();
                    for (y, p) in out.chunks_mut(n).zip(prod.chunks(h)) {
                        for (y, &p) in y[row..row + h].iter_mut().zip(p) {
                            *y = *y - p;
                        }
                    }
                }
                spare.lock().unwrap().push((tile, prod));
            };
            let threads = crate::pool::threads().min(rest.len().div_ceil(NB));
            if threads > 1 && rest.len() * w >= 1 << 18 {
                crate::pool::run(threads, &work);
            } else {
                work();
            }
        }
    }
}

macro_rules! fortran_potrs { ($name:ident, $ty:ty, $trsm:ident, $gemm:ident) => {
#[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, n: *const c_int, nrhs: *const c_int, a: *const $ty, lda: *const c_int, b: *mut $ty, ldb: *const c_int, info: *mut c_int) {
    ffi_info(info, || unsafe { // SAFETY: null-checked LAPACK args; a `b` that overlaps `a` is solved in a copy, written back after the last use of `a`.
        let Some(u) = f_up(rd_ch(up)) else { set_info(info, -1); return };
        if [n, nrhs, lda, ldb].iter().any(|p| p.is_null()) { set_info(info, -2); return }
        let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
        if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -7 }); return }
        let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
        if n == 0 || nrhs == 0 { set_info(info, 0); return }
        if a.is_null() || b.is_null() { set_info(info, if a.is_null() { -4 } else { -6 }); return }
        let aliased = overlaps(a, dims(Layout::ColMajor, n, n, lda), b, dims(Layout::ColMajor, n, nrhs, ldb));
        let mut sb = ColMut::new(b, None, n, nrhs, ldb, aliased);
        potrs_tiled($trsm, $gemm, u, n, nrhs, a, lda, sb.slice());
        drop(sb);
        set_info(info, 0);
    });
} }; }
fortran_potrs!(dpotrs_, f64, trsm_f64, gemm_f64);
fortran_potrs!(spotrs_, f32, trsm_f32, gemm_f32);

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
