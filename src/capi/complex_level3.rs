//! Complex level-3 ABI. Stage live cells without borrowing foreign padding.
use super::*;
use crate::{cherk, ctrsm, zherk, ztrsm};

fn matrix_ok<T>(ptr: *const T, rows: usize, cols: usize, ld: usize) -> bool {
    !ptr.is_null() && ptr.is_aligned() && valid_extent::<T>(rows, cols, ld)
}

macro_rules! complex_trsm { ($cblas:ident, $fortran:ident, $func:ident, $real:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, sd: c_int, up: c_int, ta: c_int, dg: c_int, m: BlasInt, n: BlasInt,
        alpha: *const [$real; 2], a: *const [$real; 2], lda: BlasInt, b: *mut [$real; 2], ldb: BlasInt,
    ) {
        ffi(|| {
            if bad_triangular_mm(const { routine(stringify!($cblas)) }, order, sd, up, ta, dg, m, n, lda, ldb) { return }
            let conjugate = ta == 114;
            let (Some(lay), Some(sd), Some(up), Some(ta), Some(dg)) =
                (layout(order), side(sd), uplo(up), ctrans(if conjugate { 111 } else { ta }), diag(dg)) else { return };
            if m <= 0 || n <= 0 { return }
            let (Ok(m), Ok(n), Ok(lda), Ok(ldb)) =
                (usize::try_from(m), usize::try_from(n), usize::try_from(lda), usize::try_from(ldb)) else { return };
            let (minor, major) = storage(lay, m, n);
            let d = if sd == Side::Left { m } else { n };
            if lda < d || ldb < minor || alpha.is_null() || !alpha.is_aligned() { return }
            if !matrix_ok(b, minor, major, ldb) { return }
            // SAFETY: ABI caller provides aligned alpha and writable live B cells; A is read only
            // after its extent is checked, and only from its selected, non-implicit entries.
            unsafe {
                let al = alpha.read();
                if al == [0.0; 2] { scale_rect(lay, m, n, ldb, b, [0.0; 2], true, |x| x); return }
                let unit = dg == Diag::Unit;
                let use_a = !unit || d > 1;
                if use_a && !matrix_ok(a, d, d, lda) { return }
                let mut sa = tri_ref(a, d, lda, stored_uplo(lay, up), unit);
                // This copy has initialized zeros in the ignored triangle and unit diagonal.
                if conjugate { for entry in &mut sa { entry[1] = -entry[1]; } }
                let mut sb = vec![[0.0; 2]; minor * major];
                copy_cols(b, ldb, sb.as_mut_ptr(), minor, None, minor, major);
                $func(lay, sd, up, ta, dg, m, n, al, &sa, d, &mut sb, minor);
                copy_cols(sb.as_ptr(), minor, b, ldb, None, minor, major);
            }
        });
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        sd: *const c_char, up: *const c_char, ta: *const c_char, dg: *const c_char, m: *const BlasInt, n: *const BlasInt,
        al: *const [$real; 2], a: *const [$real; 2], lda: *const BlasInt, b: *mut [$real; 2], ldb: *const BlasInt,
    ) {
        if [m, n, lda, ldb].iter().any(|p| p.is_null() || !p.is_aligned()) { return }
        // SAFETY: ABI caller supplies the non-null scalar arguments; CBLAS applies the same checks to matrices.
        unsafe {
            let s = f_flag(rd_ch(sd), b'L', b'R', (141, 142)).unwrap_or(0);
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_blas_tr(rd_ch(ta)).unwrap_or(0);
            let d = f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0);
            $cblas(102, s, u, t, d, *m, *n, al, a, *lda, b, *ldb);
        }
    }
}; }

macro_rules! complex_herk { ($cblas:ident, $fortran:ident, $func:ident, $real:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, up: c_int, tr: c_int, n: BlasInt, k: BlasInt,
        alpha: $real, a: *const [$real; 2], lda: BlasInt, beta: $real, c: *mut [$real; 2], ldc: BlasInt,
    ) {
        ffi(|| {
            if bad_rankk(const { routine(stringify!($cblas)) }, order, up, tr, matches!(tr, 111 | 113),
                n, k, lda, None, ldc) { return }
            let (Some(lay), Some(up), Some(tr)) = (layout(order), uplo(up), ctrans(tr)) else { return };
            if tr == CTranspose::Trans || n <= 0 || k < 0 { return }
            let (Ok(n), Ok(k), Ok(lda), Ok(ldc)) =
                (usize::try_from(n), usize::try_from(k), usize::try_from(lda), usize::try_from(ldc)) else { return };
            let (ar, ac) = if tr == CTranspose::NoTrans { (n, k) } else { (k, n) };
            let (minor, major) = storage(lay, ar, ac);
            if lda < minor.max(1) || ldc < n { return }
            let product = alpha != 0.0 && k != 0;
            if (!product && beta == 1.0) || !matrix_ok(c, n, n, ldc) || (product && !matrix_ok(a, minor, major, lda)) { return }
            let mut sa = if product { vec![[0.0; 2]; minor * major] } else { Vec::new() };
            let mut sc = vec![[0.0; 2]; n * n];
            let part = stored_uplo(lay, up);
            // SAFETY: ABI caller supplies live A cells and the selected C triangle. C is read
            // only when beta is nonzero, and on its diagonal only the initialized real component.
            unsafe {
                if product { copy_cols(a, lda, sa.as_mut_ptr(), minor, None, minor, major); }
                if beta != 0.0 {
                    for j in 0..n { for i in live_rows(Some(part), n, j) {
                        let src = c.add(j * ldc + i);
                        sc[j * n + i] = if i == j { [src.cast::<$real>().read(), 0.0] } else { src.read() };
                    } }
                }
                $func(lay, up, tr, n, k, alpha, &sa, minor.max(1), beta, &mut sc, n);
                copy_cols(sc.as_ptr(), n, c, ldc, Some(part), n, n);
            }
        });
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        up: *const c_char, tr: *const c_char, n: *const BlasInt, k: *const BlasInt, al: *const $real,
        a: *const [$real; 2], lda: *const BlasInt, be: *const $real, c: *mut [$real; 2], ldc: *const BlasInt,
    ) {
        if [n, k, lda, ldc].iter().any(|p| p.is_null() || !p.is_aligned()) { return }
        // SAFETY: ABI caller supplies the non-null scalar arguments; CBLAS validates live matrix storage.
        unsafe {
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_flag(rd_ch(tr), b'N', b'C', (111, 113)).unwrap_or(0);
            let (n, k, lda, ldc) = (*n, *k, *lda, *ldc);
            if bad_rankk(const { routine(stringify!($fortran)) }, 102, u, t, matches!(t, 111 | 113),
                n, k, lda, None, ldc) || n == 0
                || be.is_null() || !be.is_aligned() || (k != 0 && (al.is_null() || !al.is_aligned())) { return }
            $cblas(102, u, t, n, k, if k == 0 { 0.0 } else { al.read() }, a, lda, be.read(), c, ldc);
        }
    }
}; }
complex_trsm!(cblas_ctrsm, ctrsm_, ctrsm, f32);
complex_trsm!(cblas_ztrsm, ztrsm_, ztrsm, f64);
complex_herk!(cblas_cherk, cherk_, cherk, f32);
complex_herk!(cblas_zherk, zherk_, zherk, f64);
