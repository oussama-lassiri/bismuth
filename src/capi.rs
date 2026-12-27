//! Zero-dependency CBLAS and Fortran BLAS/LAPACK C ABI (`--features capi` -> `libbismuth.so`).
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
use crate::{cgemm, gemm_f32, gemm_f64, getrf_f32, getrf_f64, getri_f32, getri_f64, getrs_f32, getrs_f64, potrf_f32, potrf_f64, potri_f32, potri_f64, syrk_f32, syrk_f64, trsm_f32, trsm_f64, zgemm, zgetrf, zgetri, zgetrs, CTranspose, Diag, Layout, Side, Transpose, Uplo};
use std::borrow::Cow;
use std::ffi::{c_char, c_int};
/// BLAS and LAPACK dimensions use one integer ABI per library build.
#[cfg(feature = "ilp64")]
pub type BlasInt = i64;
#[cfg(not(feature = "ilp64"))]
pub type BlasInt = c_int;
use std::ops::{Range, Sub};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use diagnostic::{routine, Routine};
use diagnostic::level3::{bad_gemm, bad_rankk, bad_triangular_mm};
fn layout(o: c_int) -> Option<Layout> { match o { 101 => Some(Layout::RowMajor), 102 => Some(Layout::ColMajor), _ => None } }
fn trans(t: c_int) -> Option<Transpose> { match t { 111 | 114 => Some(Transpose::NoTrans), 112 | 113 => Some(Transpose::Trans), _ => None } }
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
    a0 < b0.saturating_add(n2.saturating_mul(size_of::<T>())) && b0 < a0.saturating_add(n1.saturating_mul(size_of::<T>()))
}
unsafe fn scale_rect<T: Copy>(l: Layout, r: usize, c: usize, ld: usize, dst: *mut T, zero: T, is_zero: bool, mul: impl Fn(T) -> T) {
    let (a, b) = match l { Layout::ColMajor => (r, c), Layout::RowMajor => (c, r) };
    // SAFETY: caller guarantees `dst` is writable for `a` elements per each of `b` lines at stride `ld`.
    for j in 0..b { for i in 0..a { unsafe { let p = dst.add(j * ld + i); p.write_unaligned(if is_zero { zero } else { mul(p.read_unaligned()) }) } } }
}
unsafe fn scale_tri<T: Copy>(l: Layout, u: Uplo, n: usize, ld: usize, dst: *mut T, zero: T, is_zero: bool, mul: impl Fn(T) -> T) {
    let upper = matches!((l, u), (Layout::ColMajor, Uplo::Upper) | (Layout::RowMajor, Uplo::Lower));
    // SAFETY: caller guarantees active triangle of `n x n` `dst` at stride `ld` is writable.
    for j in 0..n { let rng = if upper { 0..j + 1 } else { j..n };
        for i in rng { unsafe { let p = dst.add(j * ld + i); p.write_unaligned(if is_zero { zero } else { mul(p.read_unaligned()) }) } } }
}
/// For routines without a status: their unfinished output must not pass for a result.
fn ffi(f: impl FnOnce()) {
    if !attempt(f) {
        eprintln!("bismuth: a call failed inside and cannot report it, so the program stops");
        std::process::abort();
    }
}
/// Whether a by-reference scalar was passed. Arrays may lie at any address, scalars may not: skipping the call would
/// look like a result.
fn given<T>(p: *const T) -> bool { if !p.is_aligned() { ffi(|| panic!("misaligned scalar argument")) } !p.is_null() }
/// For routines that report a failure themselves.
fn attempt(f: impl FnOnce()) -> bool { catch_unwind(AssertUnwindSafe(f)).is_ok() }
#[test]
fn failed_call_without_status_stops() {
    if std::env::var_os("BISMUTH_FFI_TEST_CHILD").is_some() { ffi(|| panic!("inside")); return }
    let run = std::process::Command::new(std::env::current_exe().unwrap()).arg("failed_call_without_status_stops")
        .env("BISMUTH_FFI_TEST_CHILD", "1").output().unwrap();
    assert!(!run.status.success());
    assert!(!attempt(|| panic!("inside")) && attempt(|| ()));
}
unsafe fn read_c<T: Copy + Default>(p: *const T) -> T {
    // SAFETY: caller provides any non-null scalar; packed or unaligned, it is initialized.
    if p.is_null() { T::default() } else { unsafe { p.read_unaligned() } }
}
macro_rules! cblas_gemm_impl {
    ($name:ident, $ty:ty, $func:ident, $tr:ident, $ops:ident, $zero:expr, $one:expr, $alpha_arg:ty, $beta_arg:ty, $get_a:expr, $get_b:expr, $missing:expr, $mul:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            order: c_int, ta: c_int, tb: c_int, m: BlasInt, n: BlasInt, k: BlasInt,
            alpha: $alpha_arg, a: *const $ty, lda: BlasInt, b: *const $ty, ldb: BlasInt, beta: $beta_arg, c: *mut $ty, ldc: BlasInt,
        ) {
            ffi(|| {
                if bad_gemm(const { routine(stringify!($name)) }, order, ta, tb, m, n, k, lda, ldb, ldc) { return }
                if ($missing)(alpha) || ($missing)(beta) { return }
                if ta == 114 || tb == 114 {
                    let shape = gemm_extensions::Shape { order, trans: [ta, tb], size: [m, n, k], ld: [lda, ldb, ldc] };
                    let alpha = || ($get_a)(alpha);
                    let beta = || ($get_b)(beta);
                    // SAFETY: the adapter validates the shape and normalizes conjugation before calling standard GEMM.
                    unsafe { gemm_extensions::conj_no_trans(shape, alpha, a, b, beta, c, gemm_extensions::$ops) };
                    return
                }
                let (Some(lay), Some(ta), Some(tb)) = (layout(order), $tr(ta), $tr(tb)) else { return };
                if m <= 0 || n <= 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || c.is_null() { return }
                let (m, n, k, lda, ldb, ldc) = (m as usize, n as usize, k as usize, lda as usize, ldb as usize, ldc as usize);
                let (ar, ac) = if ta == $tr(111).unwrap() { (m, k) } else { (k, m) };
                let (br, bc) = if tb == $tr(111).unwrap() { (k, n) } else { (n, k) };
                let ((ar, ac), (br, bc), (cr, cc)) = (storage(lay, ar, ac), storage(lay, br, bc), storage(lay, m, n));
                if !valid_extent::<$ty>(ar, ac, lda) || !valid_extent::<$ty>(br, bc, ldb) || !valid_extent::<$ty>(cr, cc, ldc) { return }
                use crate::pool::cancel;
                let operation = cancel::begin();
                let (al, be): ($ty, $ty) = (if k == 0 { $zero } else { ($get_a)(alpha) }, ($get_b)(beta));
                if al == $zero {
                    if be == $one { return }
                    // SAFETY: validated extent and caller-provided live C; beta zero does not read it.
                    unsafe { scale_rect(lay, m, n, ldc, c, $zero, be == $zero, |x| ($mul)(be, x)) };
                    return
                }
                if a.is_null() || b.is_null() { return }
                let span = |r, s, ld| dims(Layout::ColMajor, r, s, ld);
                let clen = span(cr, cc, ldc);
                let aliased = overlaps(a, span(ar, ac, lda), c, clen) || overlaps(b, span(br, bc, ldb), c, clen);
                let mut sc = if be == $zero && (aliased || !is_packed(c, cr, cc, ldc)) {
                    // SAFETY: validated extent; caller supplies writable C for deferred writeback.
                    unsafe { ColMut::zeroed(c, None, cr, cc, ldc) }
                } else {
                    // SAFETY: when zeroing in place, C is packed and disjoint from A and B. Otherwise it is
                    // initialized per the ABI; any overlap is isolated by the compact buffer.
                    unsafe {
                        if be == $zero { scale_rect(lay, m, n, ldc, c, $zero, true, |x| x) }
                        ColMut::new(c, None, cr, cc, ldc, aliased)
                    }
                };
                // SAFETY: A and B's live cells are initialized; C writes are isolated or disjoint.
                let (sa, sb) = unsafe { (col_ref(a, ar, ac, lda), col_ref(b, br, bc, ldb)) };
                let Some(operation) = operation else {
                    return $func(lay, ta, tb, m, n, k, al, &sa, ar, &sb, br, be, sc.slice(), cr);
                };
                let (ta_swapped, tb_swapped) = (ta != $tr(111).unwrap(), tb != $tr(111).unwrap());
                let sc = sc.slice();
                operation.tiles([m, n, k], |[i, j], [mc, nc]| {
                    let a = cancel::offset(lay, ta_swapped, i, 0, ar);
                    let b = cancel::offset(lay, tb_swapped, 0, j, br);
                    let c = cancel::offset(lay, false, i, j, cr);
                    $func(lay, ta, tb, mc, nc, k, al, &sa[a..], ar, &sb[b..], br, be, &mut sc[c..], cr);
                });
            });
        }
    };
}
cblas_gemm_impl!(cblas_dgemm, f64, gemm_f64, trans, D, 0.0, 1.0, f64, f64, |x| x, |x| x, |_| false, |b, x| b * x);
cblas_gemm_impl!(cblas_sgemm, f32, gemm_f32, trans, S, 0.0, 1.0, f32, f32, |x| x, |x| x, |_| false, |b, x| b * x);
cblas_gemm_impl!(cblas_zgemm, [f64; 2], zgemm, ctrans, Z, [0.0; 2], [1.0, 0.0], *const [f64; 2], *const [f64; 2], |p| unsafe { read_c(p) }, |p| unsafe { read_c(p) }, |p: *const [f64; 2]| p.is_null(), |b: [f64; 2], x: [f64; 2]| [b[0]*x[0] - b[1]*x[1], b[0]*x[1] + b[1]*x[0]]); // SAFETY: read_c takes null or an initialized scalar.
cblas_gemm_impl!(cblas_cgemm, [f32; 2], cgemm, ctrans, C, [0.0; 2], [1.0, 0.0], *const [f32; 2], *const [f32; 2], |p| unsafe { read_c(p) }, |p| unsafe { read_c(p) }, |p: *const [f32; 2]| p.is_null(), |b: [f32; 2], x: [f32; 2]| [b[0]*x[0] - b[1]*x[1], b[0]*x[1] + b[1]*x[0]]); // SAFETY: read_c takes null or an initialized scalar.
fn storage(lay: Layout, m: usize, n: usize) -> (usize, usize) {
    if lay == Layout::ColMajor { (m, n) } else { (n, m) }
}
fn stored_uplo(lay: Layout, up: Uplo) -> Uplo {
    if matches!((lay, up), (Layout::ColMajor, Uplo::Upper) | (Layout::RowMajor, Uplo::Lower)) { Uplo::Upper } else { Uplo::Lower }
}
fn valid_extent<T>(rows: usize, cols: usize, ld: usize) -> bool {
    ld >= rows.max(1) && dims(Layout::ColMajor, rows, cols, ld) <= isize::MAX as usize / size_of::<T>()
}
unsafe fn tri_ref<T: Copy + Default>(a: *const T, n: usize, ld: usize, up: Uplo, unit: bool) -> Vec<T> {
    // SAFETY: caller provides the initialized triangle at the validated stride.
    if !unit { return unsafe { compact(a, ld, Some(up), n, n) } }
    let mut copy = vec![T::default(); n * n];
    for j in 0..n {
        let rows = if up == Uplo::Upper { 0..j } else { j + 1..n };
        if rows.is_empty() { continue }
        // SAFETY: caller provides the initialized strict triangle; byte copying does not require alignment.
        unsafe { std::ptr::copy_nonoverlapping(a.add(j * ld + rows.start).cast::<u8>(),
            copy.as_mut_ptr().add(j * n + rows.start).cast::<u8>(), rows.len() * size_of::<T>()) };
    }
    copy
}
macro_rules! cblas_trsm_impl {
    ($name:ident, $ty:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            order: c_int, sd: c_int, up: c_int, ta: c_int, dg: c_int,
            m: BlasInt, n: BlasInt, alpha: $ty, a: *const $ty, lda: BlasInt, b: *mut $ty, ldb: BlasInt,
        ) {
            ffi(|| {
                if bad_triangular_mm(const { routine(stringify!($name)) }, order, sd, up, ta, dg, m, n, lda, ldb) { return }
                let (Some(lay), Some(sd), Some(up), Some(ta), Some(dg)) = (layout(order), side(sd), uplo(up), trans(ta), diag(dg)) else { return };
                if m <= 0 || n <= 0 || lda <= 0 || ldb <= 0 || b.is_null() { return }
                let (m, n, lda, ldb) = (m as usize, n as usize, lda as usize, ldb as usize);
                let na = if sd == Side::Left { m } else { n };
                let (br, bc) = storage(lay, m, n);
                if !valid_extent::<$ty>(na, na, lda) || !valid_extent::<$ty>(br, bc, ldb) { return }
                // SAFETY: the caller provides writable live B cells; zero alpha need not read either operand.
                if alpha == 0.0 { unsafe { scale_rect(lay, m, n, ldb, b, 0.0, true, |x| x) }; return }
                if a.is_null() && (dg != Diag::Unit || na > 1) { return }
                // SAFETY: copy the initialized part of A before taking any mutable access to aliasing B.
                let sa = unsafe { tri_ref(a, na, lda, stored_uplo(lay, up), dg == Diag::Unit) };
                // SAFETY: live B cells are initialized for nonzero alpha and A is now private.
                let mut sb = unsafe { ColMut::new(b, None, br, bc, ldb, false) };
                $func(lay, sd, up, ta, dg, m, n, alpha, &sa, na, sb.slice(), br);
            });
        }
    };
}
cblas_trsm_impl!(cblas_dtrsm, f64, trsm_f64);
cblas_trsm_impl!(cblas_strsm, f32, trsm_f32);
macro_rules! cblas_syrk_impl {
    ($name:ident, $ty:ty, $func:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $name(
            order: c_int, up: c_int, tr: c_int, n: BlasInt, k: BlasInt,
            alpha: $ty, a: *const $ty, lda: BlasInt, beta: $ty, c: *mut $ty, ldc: BlasInt,
        ) {
            ffi(|| {
                if bad_rankk(const { routine(stringify!($name)) }, order, up, tr, trans(tr).is_some(), n, k, lda, None, ldc) { return }
                let (Some(lay), Some(up), Some(tr)) = (layout(order), uplo(up), trans(tr)) else { return };
                if n <= 0 || k < 0 || lda <= 0 || ldc <= 0 || c.is_null() { return }
                let (n, k, lda, ldc) = (n as usize, k as usize, lda as usize, ldc as usize);
                let (ar, ac) = if tr == Transpose::NoTrans { (n, k) } else { (k, n) };
                let (ar, ac) = storage(lay, ar, ac);
                if !valid_extent::<$ty>(ar, ac, lda) || !valid_extent::<$ty>(n, n, ldc) { return }
                if k == 0 || alpha == 0.0 {
                    // SAFETY: only the live triangle of C is accessed, and only read if beta requires it.
                    if beta != 1.0 { unsafe { scale_tri(lay, up, n, ldc, c, 0.0, beta == 0.0, |x| beta * x) } }
                    return
                }
                if a.is_null() { return }
                let part = Some(stored_uplo(lay, up));
                let mut sc = if beta == 0.0 {
                    // SAFETY: validated extent; caller supplies writable C for deferred writeback.
                    unsafe { ColMut::zeroed(c, part, n, n, ldc) }
                } else {
                    // SAFETY: C's live triangle is initialized; the compact copy delays writes past A's lifetime.
                    unsafe { ColMut::new(c, part, n, n, ldc, true) }
                };
                // SAFETY: A's live cells are initialized and C's writeback is after this borrow ends.
                let sa = unsafe { col_ref(a, ar, ac, lda) };
                $func(lay, up, tr, n, k, alpha, &sa, ar, beta, sc.slice(), n);
            });
        }
    };
}
cblas_syrk_impl!(cblas_dsyrk, f64, syrk_f64);
cblas_syrk_impl!(cblas_ssyrk, f32, syrk_f32);
unsafe fn rd_ch(p: *const c_char) -> u8 { if p.is_null() { 0 } else { unsafe { *p as u8 }.to_ascii_uppercase() } } // SAFETY: not null, and the caller passes a character.
fn f_tr(c: u8) -> Option<c_int> { match c { b'N' => Some(111), b'T' => Some(112), b'C' => Some(113), _ => None } }
/// BLAS can additionally request conjugation without transposition; LAPACK cannot.
fn f_blas_tr(c: u8) -> Option<c_int> { if c == b'R' { Some(114) } else { f_tr(c) } }
fn f_up(c: u8) -> Option<Uplo> { match c { b'U' => Some(Uplo::Upper), b'L' => Some(Uplo::Lower), _ => None } }
unsafe fn set_info(p: *mut BlasInt, v: BlasInt) { if given(p) { unsafe { *p = v } } } // SAFETY: caller passes valid `info` out-ptr
fn ffi_info(name: Routine, info: *mut BlasInt, f: impl FnOnce(*mut BlasInt)) {
    let mut status = 0;
    let ok = catch_unwind(AssertUnwindSafe(|| f(&mut status))).is_ok();
    // SAFETY: ABI caller provides a writable info scalar or null. A failure inside is not an illegal argument, and
    // almost always missing memory: LAPACK_WORK_MEMORY_ERROR, which LAPACKE turns into LAPACK_TRANSPOSE_MEMORY_ERROR.
    unsafe { set_info(info, if ok { status } else { -1010 }) };
    // A driver passes this status on from the routine that it calls.
    if ok && status < 0 && status != -1010 { diagnostic::report(name, -status); }
}
unsafe fn wr_piv(ipiv: *mut BlasInt, piv: &[usize]) {
    // SAFETY: caller passes writable `ipiv` for `piv.len()` BlasInts (raw write handles uninitialized Fortran storage).
    for (i, &p) in piv.iter().enumerate() { unsafe { ipiv.add(i).write_unaligned((p + 1) as BlasInt) } }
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
unsafe fn copy_cols<T: Copy>(src: *const T, lds: usize, dst: *mut T, ldd: usize, part: Option<Uplo>, m: usize, n: usize) {
    // SAFETY: the caller's.
    unsafe { copy_fill(src, lds, dst, ldd, part, m, n, false) }
}

/// A compact copy of the live cells of an `m x n` column-major operand, zero elsewhere. `T` is a number, so that
/// zero bytes are its default.
///
/// # Safety
/// The live cells are readable at `src` for its stride.
unsafe fn compact<T: Copy + Default>(src: *const T, ld: usize, part: Option<Uplo>, m: usize, n: usize) -> Vec<T> {
    let len = m * n;
    // Small copies are cleared first, all at once. From 32 MiB on the system hands out zeroed pages. In between the
    // memory is mostly reused, and clearing it on one thread takes about as long as copying on many.
    let fill = (64 << 10..32 << 20).contains(&len.saturating_mul(size_of::<T>()));
    let mut copy = if fill { crate::gather(len, []) } else { vec![T::default(); len] };
    // SAFETY: there is room for m * n elements, and each is written here or already zero.
    unsafe {
        copy_fill(src, ld, copy.as_mut_ptr(), m, part, m, n, fill);
        copy.set_len(len);
    }
    copy
}

/// `copy_cols`, which with `fill` also writes zeros to the other rows of each column.
///
/// # Safety
/// As `copy_cols`; with `fill`, all `m` rows of every column are writable at `dst`.
unsafe fn copy_fill<T: Copy>(
    src: *const T,
    lds: usize,
    dst: *mut T,
    ldd: usize,
    part: Option<Uplo>,
    m: usize,
    n: usize,
    fill: bool,
) {
    if m == 0 || n == 0 { return } // the pointers may be null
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
                if fill {
                    let column = dst.load(Relaxed).add(j * ldd);
                    column.cast::<u8>().write_bytes(0, rows.start * size_of::<T>());
                    column.add(rows.end).cast::<u8>().write_bytes(0, (m - rows.end) * size_of::<T>());
                }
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

/// Whether `m x n` cells at `p` form one gap-free, aligned block that a slice may cover. A null pointer never does.
fn is_packed<T>(p: *const T, m: usize, n: usize, ld: usize) -> bool {
    let bytes = m
        .checked_mul(n)
        .and_then(|len| len.checked_mul(size_of::<T>()));
    (ld == m || n == 1) && !p.is_null() && p.is_aligned() && bytes.is_some_and(|b| b <= isize::MAX as usize)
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
    // SAFETY: the caller's.
    Cow::Owned(unsafe { compact(p, ld, None, m, n) })
}

#[test]
fn compact_copy_is_zero_outside_the_live_cells() {
    for n in [0, 1, 80, 100, 600, 2048] { // cleared at once up to 80, parallel from 600, zeroed by the system at 2048
        for part in [None, Some(Uplo::Upper), Some(Uplo::Lower)] {
            let (ld, src) = (n + 3, vec![2.0f64; (n + 3) * n]);
            drop(std::hint::black_box(vec![f64::NAN; n * n])); // leaves used memory for the copy
            // SAFETY: `src` holds n columns of stride ld.
            let copy = unsafe { compact(src.as_ptr(), ld, part, n, n) };
            assert_eq!(copy.len(), n * n);
            for (k, &x) in copy.iter().enumerate() {
                assert_eq!(x, if live_rows(part, n, k / n).contains(&(k % n)) { 2.0 } else { 0.0 }, "n {n} cell {k}");
            }
        }
    }
}

#[test]
fn a_null_operand_without_cells_is_an_empty_slice() {
    let none = std::ptr::null_mut::<f64>();
    assert!(!is_packed(none, 0, 1, 0) && !is_packed(none, 0, 0, 0) && is_packed(&1.0, 1, 1, 1));
    for (m, n, ld) in [(0, 1, 0), (0, 5, 3), (4, 0, 4), (0, 0, 0)] {
        // SAFETY: no cell is read or written.
        unsafe {
            assert!(col_ref(none, m, n, ld).is_empty());
            for part in [None, Some(Uplo::Upper)] {
                if part.is_none() || m == n { assert!(ColMut::new(none, part, m, n, ld, false).slice().is_empty()) }
            }
            assert!(ColMut::zeroed(none, None, m, n, ld).slice().is_empty());
        }
    }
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
    /// The caller provides writable live destination cells for the lifetime of the guard.
    unsafe fn zeroed(ptr: *mut T, part: Option<Uplo>, m: usize, n: usize, ld: usize) -> Self {
        Self { ptr, ld, part, m, n, copy: Some(vec![T::default(); m * n]) }
    }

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
        // SAFETY: the caller's.
        let copy = (part.is_some() || aliased || !is_packed(ptr, m, n, ld)).then(|| unsafe { compact(ptr, ld, part, m, n) });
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
fn f64_work_ceil(n: usize) -> f64 {
    let f = n as f64;
    if (f as usize) < n { f.next_up() } else { f }
}
fn f32_work_ceil(n: usize) -> f32 { let f = n as f32; if (f as usize) < n { f32::from_bits(f.to_bits() + 1) } else { f } }
unsafe fn rd_piv(p: *const BlasInt, n: usize) -> Option<Vec<usize>> {
    if p.is_null() || n > isize::MAX as usize / size_of::<BlasInt>() { return None }
    // SAFETY: caller passes `ipiv` with `n` 1-based Fortran pivot indices (`i+1..=n`).
    (0..n).map(|i| (i, unsafe { p.add(i).read_unaligned() })).map(|(i, v)| {
        let v = usize::try_from(v).ok()?;
        (v > i && v <= n).then(|| v - 1)
    }).collect()
}
macro_rules! fortran_gemm { ($name:ident, $cblas:ident, $ty:ty, $d:tt) => {
    #[no_mangle] pub unsafe extern "C" fn $name(ta: *const c_char, tb: *const c_char, m: *const BlasInt, n: *const BlasInt, k: *const BlasInt,
        al: *const $ty, a: *const $ty, la: *const BlasInt, b: *const $ty, lb: *const BlasInt, be: *const $ty, c: *mut $ty, lc: *const BlasInt) {
        if [m, n, k, la, lb, lc].iter().any(|&p| !given(p)) { return }
        // SAFETY: null-checked Fortran scalar pointers; delegates to aliasing-safe CBLAS implementation.
        unsafe {
            let (ta, tb) = (f_blas_tr(rd_ch(ta)).unwrap_or(0), f_blas_tr(rd_ch(tb)).unwrap_or(0));
            if bad_gemm(const { routine(stringify!($name)) }, 102, ta, tb, *m, *n, *k, *la, *lb, *lc)
                || *m == 0 || *n == 0 || !given(al) || !given(be) { return }
            fortran_gemm!(@c $d $cblas, ta, tb, *m, *n, *k, al, a, *la, b, *lb, be, c, *lc); }
    }
}; (@c val $f:ident, $ta:expr, $tb:expr, $m:expr, $n:expr, $k:expr, $al:expr, $a:expr, $la:expr, $b:expr, $lb:expr, $be:expr, $c:expr, $lc:expr) => { $f(102,$ta,$tb,$m,$n,$k,*$al,$a,$la,$b,$lb,*$be,$c,$lc) };
   (@c ptr $f:ident, $ta:expr, $tb:expr, $m:expr, $n:expr, $k:expr, $al:expr, $a:expr, $la:expr, $b:expr, $lb:expr, $be:expr, $c:expr, $lc:expr) => { $f(102,$ta,$tb,$m,$n,$k,$al,$a,$la,$b,$lb,$be,$c,$lc) }; }
fortran_gemm!(dgemm_, cblas_dgemm, f64, val); fortran_gemm!(sgemm_, cblas_sgemm, f32, val);
fortran_gemm!(zgemm_, cblas_zgemm, [f64; 2], ptr); fortran_gemm!(cgemm_, cblas_cgemm, [f32; 2], ptr);
/// Maps an upper-cased Fortran flag to a CBLAS enum code: `first` -> `codes.0`, `second` -> `codes.1`, else invalid.
fn f_flag(c: u8, first: u8, second: u8, codes: (c_int, c_int)) -> Option<c_int> {
    if c == first { Some(codes.0) } else if c == second { Some(codes.1) } else { None }
}
macro_rules! fortran_trsm { ($name:ident, $cblas:ident, $ty:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $name(sd: *const c_char, up: *const c_char, ta: *const c_char, dg: *const c_char,
        m: *const BlasInt, n: *const BlasInt, al: *const $ty, a: *const $ty, la: *const BlasInt, b: *mut $ty, lb: *const BlasInt) {
        if [m, n, la, lb].iter().any(|&p| !given(p)) { return }
        // SAFETY: null-checked Fortran scalar pointers; flags and leading dimensions are validated before `alpha`
        // is read, and the aliasing-safe CBLAS implementation reads `a` only when `alpha != 0`.
        unsafe {
            let s = f_flag(rd_ch(sd), b'L', b'R', (141, 142)).unwrap_or(0);
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_blas_tr(rd_ch(ta)).unwrap_or(0);
            let d = f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0);
            let (m, n, la, lb) = (*m, *n, *la, *lb);
            if bad_triangular_mm(const { routine(stringify!($name)) }, 102, s, u, t, d, m, n, la, lb)
                || m == 0 || n == 0 || !given(al) { return }
            $cblas(102, s, u, t, d, m, n, *al, a, la, b, lb);
        }
    }
}; }
fortran_trsm!(dtrsm_, cblas_dtrsm, f64); fortran_trsm!(strsm_, cblas_strsm, f32);
macro_rules! fortran_syrk { ($name:ident, $cblas:ident, $ty:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, tr: *const c_char, n: *const BlasInt, k: *const BlasInt,
        al: *const $ty, a: *const $ty, la: *const BlasInt, be: *const $ty, c: *mut $ty, lc: *const BlasInt) {
        if [n, k, la, lc].iter().any(|&p| !given(p)) { return }
        // SAFETY: null-checked Fortran scalar pointers; flags and leading dimensions are validated before `alpha`
        // and `beta` are read, and the aliasing-safe CBLAS implementation reads `a` only when `k > 0` and `alpha != 0`.
        unsafe {
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_tr(rd_ch(tr)).unwrap_or(0);
            let (n, k, la, lc) = (*n, *k, *la, *lc);
            if bad_rankk(const { routine(stringify!($name)) }, 102, u, t, trans(t).is_some(), n, k, la, None, lc)
                || n == 0 || !given(al) || !given(be) { return }
            $cblas(102, u, t, n, k, *al, a, la, *be, c, lc);
        }
    }
}; }
fortran_syrk!(dsyrk_, cblas_dsyrk, f64); fortran_syrk!(ssyrk_, cblas_ssyrk, f32);
macro_rules! fortran_getrf { ($name:ident, $ty:ty, $func:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(m: *const BlasInt, n: *const BlasInt, a: *mut $ty, lda: *const BlasInt, ipiv: *mut BlasInt, info: *mut BlasInt) {
        ffi_info(const { routine(stringify!($name)) }, info, |info| unsafe { // SAFETY: null-checked LAPACK args; `a` and `ipiv` sized per Fortran ABI.
            if [m, n, lda].iter().any(|&p| !given(p)) { set_info(info, -1); return }
            let (m, n, lda) = (*m, *n, *lda);
            if m < 0 || n < 0 || lda < m.max(1) { set_info(info, if m < 0 { -1 } else if n < 0 { -2 } else { -4 }); return }
            let (m, n, lda) = (m as usize, n as usize, lda as usize);
            if m == 0 || n == 0 { set_info(info, 0); return }
            if !valid_extent::<$ty>(m, n, lda) { set_info(info, -4); return }
            if a.is_null() || ipiv.is_null() { set_info(info, if a.is_null() { -3 } else { -5 }); return }
            let mut piv = vec![0usize; m.min(n)];
            let r = $func(m, n, ColMut::new(a, None, m, n, lda, false).slice(), m, &mut piv);
            wr_piv(ipiv, &piv);
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as BlasInt });
        });
    }
}; }
fortran_getrf!(dgetrf_, f64, getrf_f64); fortran_getrf!(sgetrf_, f32, getrf_f32); fortran_getrf!(zgetrf_, [f64; 2], zgetrf);
macro_rules! fortran_getrs { ($name:ident, $ty:ty, $func:ident, $tr:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(tr: *const c_char, n: *const BlasInt, nrhs: *const BlasInt, a: *const $ty, lda: *const BlasInt, ipiv: *const BlasInt, b: *mut $ty, ldb: *const BlasInt, info: *mut BlasInt) {
        ffi_info(const { routine(stringify!($name)) }, info, |info| unsafe { // SAFETY: null-checked LAPACK args; a `b` that overlaps `a` is solved in a copy, written back after the last use of `a`.
            let Some(tr) = f_tr(rd_ch(tr)).and_then($tr) else { set_info(info, -1); return };
            if [n, nrhs, lda, ldb].iter().any(|&p| !given(p)) { set_info(info, -2); return }
            let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
            if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -8 }); return }
            let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
            if n == 0 || nrhs == 0 { set_info(info, 0); return }
            if !valid_extent::<$ty>(n, n, lda) || !valid_extent::<$ty>(n, nrhs, ldb) {
                set_info(info, if !valid_extent::<$ty>(n, n, lda) { -5 } else { -8 }); return
            }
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
    #[no_mangle] pub unsafe extern "C" fn $name(n: *const BlasInt, a: *mut $ty, lda: *const BlasInt, ipiv: *const BlasInt, work: *mut $ty, lwork: *const BlasInt, info: *mut BlasInt) {
        ffi_info(const { routine(stringify!($name)) }, info, |info| unsafe { // SAFETY: null-checked LAPACK args; supports `lwork == -1` workspace query.
            if [n, lda, lwork].iter().any(|&p| !given(p)) { set_info(info, -1); return }
            let (n, lda, lw) = (*n, *lda, *lwork);
            if n < 0 || lda < n.max(1) || (lw != -1 && lw < n.max(1)) { set_info(info, if n < 0 { -1 } else if lda < n.max(1) { -3 } else { -6 }); return }
            if lw == -1 { if !work.is_null() { work.write_unaligned(($wset)(n.max(1) as usize)) } set_info(info, 0); return }
            let (n, lda) = (n as usize, lda as usize);
            if n == 0 { if !work.is_null() { work.write_unaligned(($wset)(1)) } set_info(info, 0); return }
            if !valid_extent::<$ty>(n, n, lda) { set_info(info, -3); return }
            let Some(piv) = rd_piv(ipiv, n) else { set_info(info, -4); return };
            if a.is_null() { set_info(info, -2); return }
            let r = $func(n, ColMut::new(a, None, n, n, lda, false).slice(), n, &piv);
            if r.is_ok() && !work.is_null() { work.write_unaligned(($wset)(n.max(1))) }
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as BlasInt });
        });
    }
}; }
fortran_getri!(dgetri_, f64, getri_f64, f64_work_ceil); fortran_getri!(sgetri_, f32, getri_f32, f32_work_ceil); fortran_getri!(zgetri_, [f64; 2], zgetri, |x| [f64_work_ceil(x), 0.0]);
macro_rules! fortran_gesv { ($name:ident, $ty:ty, $rf:ident, $rs:ident, $nt:expr) => {
#[no_mangle] pub unsafe extern "C" fn $name(n: *const BlasInt, nrhs: *const BlasInt, a: *mut $ty, lda: *const BlasInt, ipiv: *mut BlasInt, b: *mut $ty, ldb: *const BlasInt, info: *mut BlasInt) {
    ffi_info(const { routine(stringify!($name)) }, info, |info| unsafe { // SAFETY: null-checked LAPACK args; factors even at nrhs==0, leaves B untouched on singularity.
        if [n, nrhs, lda, ldb].iter().any(|&p| !given(p)) { set_info(info, -1); return }
        let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
        if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -1 } else if nrhs < 0 { -2 } else if lda < n.max(1) { -4 } else { -7 }); return }
        let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
        if n == 0 { set_info(info, 0); return }
        if !valid_extent::<$ty>(n, n, lda) || !valid_extent::<$ty>(n, nrhs, ldb) {
            set_info(info, if !valid_extent::<$ty>(n, n, lda) { -4 } else { -7 }); return
        }
        let (alen, blen) = (dims(Layout::ColMajor, n, n, lda), dims(Layout::ColMajor, n, nrhs, ldb));
        if a.is_null() || ipiv.is_null() || (nrhs > 0 && (b.is_null() || overlaps(a, alen, b, blen))) { set_info(info, if a.is_null() { -3 } else if ipiv.is_null() { -5 } else { -6 }); return }
        let (mut piv, mut sa) = (vec![0usize; n], ColMut::new(a, None, n, n, lda, false));
        let r = $rf(n, n, sa.slice(), n, &mut piv);
        wr_piv(ipiv, &piv);
        if r.is_ok() && nrhs > 0 { $rs($nt, n, nrhs, sa.slice(), n, &piv, ColMut::new(b, None, n, nrhs, ldb, false).slice(), n); }
        drop(sa);
        set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as BlasInt });
    });
} }; }
fortran_gesv!(dgesv_, f64, getrf_f64, getrs_f64, Transpose::NoTrans); fortran_gesv!(sgesv_, f32, getrf_f32, getrs_f32, Transpose::NoTrans); fortran_gesv!(zgesv_, [f64; 2], zgetrf, zgetrs, CTranspose::NoTrans);
macro_rules! fortran_pot { ($name:ident, $ty:ty, $func:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, n: *const BlasInt, a: *mut $ty, lda: *const BlasInt, info: *mut BlasInt) {
        ffi_info(const { routine(stringify!($name)) }, info, |info| unsafe { // SAFETY: null-checked LAPACK args.
            let Some(u) = f_up(rd_ch(up)) else { set_info(info, -1); return };
            if !given(n) || !given(lda) { set_info(info, -2); return }
            let (n, lda) = (*n, *lda);
            if n < 0 || lda < n.max(1) { set_info(info, if n < 0 { -2 } else { -4 }); return }
            let (n, lda) = (n as usize, lda as usize);
            if n == 0 { set_info(info, 0); return }
            if !valid_extent::<$ty>(n, n, lda) { set_info(info, -4); return }
            if a.is_null() { set_info(info, -3); return }
            let r = $func(u, n, ColMut::new(a, Some(u), n, n, lda, false).slice(), n);
            set_info(info, match r { Ok(()) => 0, Err(j) => (j + 1) as BlasInt });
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
#[no_mangle] pub unsafe extern "C" fn $name(up: *const c_char, n: *const BlasInt, nrhs: *const BlasInt, a: *const $ty, lda: *const BlasInt, b: *mut $ty, ldb: *const BlasInt, info: *mut BlasInt) {
    ffi_info(const { routine(stringify!($name)) }, info, |info| unsafe { // SAFETY: null-checked LAPACK args; a `b` that overlaps `a` is solved in a copy, written back after the last use of `a`.
        let Some(u) = f_up(rd_ch(up)) else { set_info(info, -1); return };
        if [n, nrhs, lda, ldb].iter().any(|&p| !given(p)) { set_info(info, -2); return }
        let (n, nrhs, lda, ldb) = (*n, *nrhs, *lda, *ldb);
        if n < 0 || nrhs < 0 || lda < n.max(1) || ldb < n.max(1) { set_info(info, if n < 0 { -2 } else if nrhs < 0 { -3 } else if lda < n.max(1) { -5 } else { -7 }); return }
        let (n, nrhs, lda, ldb) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
        if n == 0 || nrhs == 0 { set_info(info, 0); return }
        if !valid_extent::<$ty>(n, n, lda) || !valid_extent::<$ty>(n, nrhs, ldb) {
            set_info(info, if !valid_extent::<$ty>(n, n, lda) { -5 } else { -7 }); return
        }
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

/// Whether `bytes` can be allocated now. Refuses a lattice or batch that cannot fit before an infallible
/// allocation would end the process.
fn dirac_fits(bytes: Option<usize>) -> bool {
    let mut probe = Vec::<u8>::new();
    let fits = bytes.is_some_and(|n| probe.try_reserve_exact(n).is_ok());
    std::hint::black_box(&probe); // keeps the probe allocation from being optimized away
    fits
}

#[no_mangle]
pub unsafe extern "C" fn bismuth_dirac_setup(
    lt: c_int, lx: c_int, ly: c_int, lz: c_int, m0: f64, c_sw: f64, links18_lex: *const f64,
) -> *mut BismuthDirac {
    let mut out = core::ptr::null_mut();
    attempt(|| unsafe {
        // SAFETY: validated even dims >= 2; if links18_lex is non-null it holds vol*4*18 f64s.
        if [lt, lx, ly, lz].iter().any(|&d| d < 2 || d % 2 != 0) || !m0.is_finite() || !c_sw.is_finite() { return; }
        let dims = [lt as usize, lx as usize, ly as usize, lz as usize];
        if !dirac_fits(dims.iter().try_fold(3300usize, |a, &d| a.checked_mul(d))) { return; } // bytes per site
        let lat = crate::dirac::Lattice::new(dims);
        let mut gf = crate::dirac::GaugeField::unit(lat.clone());
        if !links18_lex.is_null() {
            for lex in 0..lat.vol {
                let id = lat.eo_of_lex[lex];
                for mu in 0..4 {
                    let base = (lex * 4 + mu) * 18;
                    let mut u = [[[0.0; 2]; 3]; 3];
                    for r in 0..3 { for c in 0..3 {
                        u[r][c] = [0, 1].map(|i| links18_lex.add(base + (r*3 + c)*2 + i).read_unaligned());
                    }}
                    let v = crate::dirac::su3_project(u);
                    // Refuse instead of replacing: only rounding noise (f32 or 6-digit storage, below 1e-5) is projected away.
                    let mut diff = u.iter().flatten().flatten().zip(v.iter().flatten().flatten());
                    if !diff.all(|(a, b)| (a - b).abs() <= 1e-5) { return; }
                    gf.links[id * 4 + mu] = v;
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
    attempt(|| unsafe { drop(Box::from_raw(op)); });
}
#[no_mangle]
pub extern "C" fn bismuth_trim_scratch() -> usize {
    let mut b = 0;
    attempt(|| { b = crate::trim_scratch(); });
    b
}

#[no_mangle]
pub unsafe extern "C" fn bismuth_dirac_solve_mrhs(
    op: *const BismuthDirac, nrhs: c_int, rhs_lex: *const f64, sol_lex: *mut f64,
    tol: f64, max_iters: c_int, out_iters: *mut c_int, out_max_res: *mut f64,
) -> c_int {
    // SAFETY: the caller keeps the contract of the header, which is that of `dirac_solve`.
    unsafe { dirac_solve(false, op, nrhs, rhs_lex, sol_lex, tol, max_iters, out_iters, out_max_res) }
}

#[no_mangle]
pub unsafe extern "C" fn bismuth_dirac_solve_mrhs_fast(
    op: *const BismuthDirac, nrhs: c_int, rhs_lex: *const f64, sol_lex: *mut f64,
    tol: f64, max_iters: c_int, out_iters: *mut c_int, out_max_res: *mut f64,
) -> c_int {
    // SAFETY: as above.
    unsafe { dirac_solve(true, op, nrhs, rhs_lex, sol_lex, tol, max_iters, out_iters, out_max_res) }
}

/// # Safety
/// `op` is null or from `bismuth_dirac_setup`; the arrays are null or hold what `include/bismuth.h` says.
#[allow(clippy::too_many_arguments)]
unsafe fn dirac_solve(
    fast: bool, op: *const BismuthDirac, nrhs: c_int, rhs_lex: *const f64, sol_lex: *mut f64,
    tol: f64, max_iters: c_int, out_iters: *mut c_int, out_max_res: *mut f64,
) -> c_int {
    let mut rc: c_int = -1;
    attempt(|| unsafe {
        // SAFETY: validates all pointers/bounds; reads rhs into fresh Rust Vecs and writes sol via raw ptr (uninit/alias safe).
        if op.is_null() || rhs_lex.is_null() || sol_lex.is_null() || nrhs <= 0 || max_iters <= 0 || !(tol > 0.0 && tol.is_finite()) { rc = -2; return; }
        let dop = &(*op).0;
        let (vol, nr) = (dop.lat.vol, nrhs as usize);
        // Above the measured peaks: 1300 bytes per site and column, more while two solvers hold an answer, 700 per site,
        // and 64 KB. The work of the fast call takes no less for one or two columns than for three; rc stays -1.
        let columns = if fast { nr.max(3).checked_mul(1700) } else { nr.checked_mul(1300) };
        if !dirac_fits(columns.and_then(|b| (b + 700).checked_mul(vol)?.checked_add(1 << 16))) { return; }
        let mut bs = vec![vec![[[[0.0; 2]; 3]; 4]; vol]; nr];
        for r in 0..nr {
            let r_base = r * vol * 24;
            for lex in 0..vol {
                let id = dop.lat.eo_of_lex[lex];
                let p = rhs_lex.add(r_base + lex * 24);
                for sp in 0..4 { for c in 0..3 {
                    let k = (sp*3 + c) * 2;
                    bs[r][id][sp][c] = [p.add(k).read_unaligned(), p.add(k + 1).read_unaligned()];
                }}
            }
        }
        let (xs, st) = if fast {
            let (x, info) = crate::dirac::solver::solve_mrhs_fast(dop, &bs, tol, max_iters as usize);
            (x, info.stats)
        } else if nr == 1 {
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
                    p.add(k).write_unaligned(xs[r][id][sp][c][0]);
                    p.add(k + 1).write_unaligned(xs[r][id][sp][c][1]);
                }}
            }
        }
        if !out_iters.is_null() { out_iters.write_unaligned(st.inner_matvecs as c_int); }
        if !out_max_res.is_null() { out_max_res.write_unaligned(st.max_true_rel_res); }
        rc = if st.converged && st.max_true_rel_res.is_finite() && st.max_true_rel_res <= tol { 0 } else { 1 };
    });
    rc
}

mod complex_level3;
mod complex_lapack;
mod level1;
mod level3;
mod level2;
mod lapacke;
mod orthogonal;
mod gemm_extensions;
mod extensions;
mod tridiagonal;
mod svd;
mod geev;
mod eigen;
mod indefinite;
mod condition;
mod generalized_eigen;
mod diagnostic;
mod band_lu;
mod sparse;
