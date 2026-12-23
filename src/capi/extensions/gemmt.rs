use super::*;
use crate::capi::diagnostic::{invalid, routine_with_space};

type Gemm<T> = fn(usize, usize, T, &[T], &[T], &mut [T]);

fn bad_gemmt(name: Routine, order: c_int, up: c_int, ta: c_int, tb: c_int, n: BlasInt, k: BlasInt,
    lda: BlasInt, ldb: BlasInt, ldc: BlasInt) -> bool {
    let a_trans = matches!(ta, 112 | 113);
    let b_trans = matches!(tb, 112 | 113);
    let ar = if a_trans == (order == 101) { n } else { k };
    let br = if b_trans == (order == 101) { k } else { n };
    // OpenBLAS swaps the operands of a row-major call and therefore looks at B first.
    let (mut first, mut second) = ((8, lda < ar.max(1)), (10, ldb < br.max(1)));
    if order == 101 { std::mem::swap(&mut first, &mut second); }
    invalid(name, &[(0, layout(order).is_none()), (1, uplo(up).is_none()),
        (2, transpose_flags(ta).is_none()), (3, transpose_flags(tb).is_none()), (4, n < 0), (5, k < 0),
        first, second, (13, ldc < n.max(1))])
}

unsafe fn gemmt<T: Copy + Default + PartialEq>(
    layout: Layout, uplo: Uplo, ta: (bool, bool), tb: (bool, bool), n: usize, k: usize, alpha: T,
    a: *const T, lda: BlasInt, b: *const T, ldb: BlasInt, beta: T, c: *mut T, ldc: BlasInt,
    ops: Ops<T>, gemm: Gemm<T>,
) {
    let (am, an) = if ta.0 { (k, n) } else { (n, k) };
    let (bm, bn) = if tb.0 { (n, k) } else { (k, n) };
    let (Some(ar), Some(br), Some(cr)) = (Rect::new::<T>(layout, am, an, lda), Rect::new::<T>(layout, bm, bn, ldb),
                                        Rect::new::<T>(layout, n, n, ldc)) else { return };
    let zero = T::default();
    let product = alpha != zero && k != 0;
    if n == 0 || (!product && beta == ops.one) || c.is_null() || (product && (a.is_null() || b.is_null())) { return }
    // SAFETY: active input cells are initialized. Snapshot before writing C, and never read
    // its opposite triangle or any of C when beta is zero.
    unsafe {
        let p = product.then(|| {
            let a = ar.pack(a, ta.0, |v| if ta.1 { (ops.conj)(v) } else { v });
            let b = br.pack(b, tb.0, |v| if tb.1 { (ops.conj)(v) } else { v });
            let mut out = vec![zero; n * n];
            gemm(n, k, alpha, &a, &b, &mut out);
            out
        });
        for j in 0..n {
            for i in live_rows(Some(uplo), n, j) {
                let dst = c.add(cr.offset(i, j));
                let old = if beta == zero { zero } else { ops.scale(beta, dst.read_unaligned()) };
                let value = match &p {
                    None => old,
                    Some(p) if beta == zero => p[j * n + i],
                    Some(p) => (ops.add)(p[j * n + i], old),
                };
                dst.write_unaligned(value);
            }
        }
    }
}

macro_rules! gemmt_abi {
    ($cblas:ident, $cblas_alias:ident, $fortran:ident, $fortran_alias:ident, $t:ty, $scalar:ty, $get:expr,
     $ops:expr, $gemm:ident, $trans:expr, $zero:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $cblas(order: c_int, up: c_int, ta: c_int, tb: c_int, n: BlasInt, k: BlasInt,
            alpha: $scalar, a: *const $t, lda: BlasInt, b: *const $t, ldb: BlasInt, beta: $scalar, c: *mut $t, ldc: BlasInt) {
            ffi(|| {
                if bad_gemmt(const { routine_with_space(stringify!($cblas)) }, order, up, ta, tb, n, k, lda, ldb, ldc) { return }
                let (Some(layout), Some(up), Some(ta), Some(tb), Some((n, k))) =
                    (layout(order), uplo(up), transpose_flags(ta), transpose_flags(tb), shape(n, k)) else { return };
                if n == 0 { return }
                // SAFETY: caller provides live C and, when alpha and k are nonzero, initialized live A and B.
                unsafe {
                    let alpha = if k == 0 { $zero } else { ($get)(alpha) };
                    gemmt(layout, up, ta, tb, n, k, alpha, a, lda, b, ldb, ($get)(beta), c, ldc, $ops,
                          |n, k, alpha, a, b, c| $gemm(Layout::ColMajor, $trans, $trans, n, n, k, alpha, a, n, b, k, $zero, c, n));
                }
            });
        }

        #[no_mangle]
        pub unsafe extern "C" fn $cblas_alias(order: c_int, up: c_int, ta: c_int, tb: c_int, n: BlasInt, k: BlasInt,
            alpha: $scalar, a: *const $t, lda: BlasInt, b: *const $t, ldb: BlasInt, beta: $scalar, c: *mut $t, ldc: BlasInt) {
            if bad_gemmt(const { routine(stringify!($cblas_alias)) }, order, up, ta, tb, n, k, lda, ldb, ldc) { return }
            // SAFETY: legacy GEMMTR has the identical ABI and extent requirements.
            unsafe { $cblas(order, up, ta, tb, n, k, alpha, a, lda, b, ldb, beta, c, ldc); }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fortran(up: *const c_char, ta: *const c_char, tb: *const c_char, n: *const BlasInt,
            k: *const BlasInt, alpha: *const $t, a: *const $t, lda: *const BlasInt, b: *const $t, ldb: *const BlasInt,
            beta: *const $t, c: *mut $t, ldc: *const BlasInt) {
            if [n, k, lda, ldb, ldc].iter().any(|&p| !given(p)) { return }
            // SAFETY: Fortran supplies readable non-null scalars and live matrices.
            ffi(|| unsafe {
                let up = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
                let (ta, tb) = (ext_trans(rd_ch(ta)).unwrap_or(0), ext_trans(rd_ch(tb)).unwrap_or(0));
                if bad_gemmt(const { routine_with_space(stringify!($fortran)) }, 102, up, ta, tb, *n, *k, *lda, *ldb, *ldc) { return }
                let (Some(up), Some(ta), Some(tb), Some((n, k))) = (uplo(up), transpose_flags(ta), transpose_flags(tb), shape(*n, *k))
                    else { return };
                if n == 0 { return }
                let alpha = if k == 0 { $zero } else { read_c(alpha) };
                gemmt(Layout::ColMajor, up, ta, tb, n, k, alpha, a, *lda, b, *ldb, read_c(beta), c, *ldc, $ops,
                      |n, k, alpha, a, b, c| $gemm(Layout::ColMajor, $trans, $trans, n, n, k, alpha, a, n, b, k, $zero, c, n));
            });
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fortran_alias(up: *const c_char, ta: *const c_char, tb: *const c_char, n: *const BlasInt,
            k: *const BlasInt, alpha: *const $t, a: *const $t, lda: *const BlasInt, b: *const $t, ldb: *const BlasInt,
            beta: *const $t, c: *mut $t, ldc: *const BlasInt) {
            if [n, k, lda, ldb, ldc].iter().any(|&p| !given(p)) { return }
            // SAFETY: the scalar pointers are checked and GEMMTR has the same extent requirements.
            unsafe {
                let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
                let (t, r) = (ext_trans(rd_ch(ta)).unwrap_or(0), ext_trans(rd_ch(tb)).unwrap_or(0));
                if bad_gemmt(const { routine(stringify!($fortran_alias)) }, 102, u, t, r, *n, *k, *lda, *ldb, *ldc) { return }
                $fortran(up, ta, tb, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            }
        }
    };
}

gemmt_abi!(cblas_sgemmt, cblas_sgemmtr, sgemmt_, sgemmtr_, f32, f32, |x| x, SINGLE, gemm_f32, Transpose::NoTrans, 0.0);
gemmt_abi!(cblas_dgemmt, cblas_dgemmtr, dgemmt_, dgemmtr_, f64, f64, |x| x, DOUBLE, gemm_f64, Transpose::NoTrans, 0.0);
gemmt_abi!(cblas_cgemmt, cblas_cgemmtr, cgemmt_, cgemmtr_, [f32; 2], *const [f32; 2], read_c, CSINGLE, cgemm, CTranspose::NoTrans, [0.0; 2]);
gemmt_abi!(cblas_zgemmt, cblas_zgemmtr, zgemmt_, zgemmtr_, [f64; 2], *const [f64; 2], read_c, CDOUBLE, zgemm, CTranspose::NoTrans, [0.0; 2]);
