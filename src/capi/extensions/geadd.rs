use super::*;

unsafe fn add_matrix<T: Copy + Default + PartialEq>(
    layout: Layout, ta: bool, tc: bool, m: usize, n: usize, alpha: T, a: *const T, lda: BlasInt,
    beta: T, c: *mut T, ldc: BlasInt, ops: Ops<T>,
) {
    if m == 0 || n == 0 { return }
    let ((am, an), (cm, cn)) = (if ta { (n, m) } else { (m, n) }, if tc { (n, m) } else { (m, n) });
    let (Some(ar), Some(cr)) = (Rect::new::<T>(layout, am, an, lda), Rect::new::<T>(layout, cm, cn, ldc)) else { return };
    let zero = T::default();
    if c.is_null() || (alpha != zero && a.is_null()) { return }
    if alpha == zero && beta == ops.one { return }
    // SAFETY: caller provides live C and initialized live A when alpha is nonzero.
    // The snapshot protects overlap, including different transpositions of the same storage.
    unsafe {
        let copy = (alpha != zero && overlaps(a, ar.extent(), c, cr.extent())).then(|| ar.pack(a, ta, |x| x));
        for j in 0..n {
            for i in 0..m {
                let (ai, aj) = if ta { (j, i) } else { (i, j) };
                let (ci, cj) = if tc { (j, i) } else { (i, j) };
                let dst = c.add(cr.offset(ci, cj));
                let ax = if alpha == zero { zero } else {
                    ops.scale(alpha, copy.as_ref().map_or_else(|| a.add(ar.offset(ai, aj)).read_unaligned(), |v| v[j * m + i]))
                };
                let bx = if beta == zero { zero } else { ops.scale(beta, dst.read_unaligned()) };
                dst.write_unaligned(if alpha == zero { bx } else if beta == zero { ax } else { (ops.add)(ax, bx) });
            }
        }
    }
}

macro_rules! geadd_abi {
    ($cblas:ident, $fortran:ident, $t:ty, $scalar:ty, $get:expr, $ops:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $cblas(order: c_int, ta: c_int, tc: c_int, m: BlasInt, n: BlasInt, alpha: $scalar,
                                        a: *const $t, lda: BlasInt, beta: $scalar, c: *mut $t, ldc: BlasInt) {
            ffi(|| {
                let (Some(layout), Some((ta, _)), Some((tc, _)), Some((m, n))) =
                    (layout(order), transpose_flags(ta), transpose_flags(tc), shape(m, n)) else { return };
                if m == 0 || n == 0 { return }
                // SAFETY: CBLAS supplies coefficients and live operands; GEADD flags select storage, not conjugation.
                unsafe { add_matrix(layout, ta, tc, m, n, ($get)(alpha), a, lda, ($get)(beta), c, ldc, $ops); }
            });
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fortran(m: *const BlasInt, n: *const BlasInt, alpha: *const $t,
            a: *const $t, lda: *const BlasInt, beta: *const $t, c: *mut $t, ldc: *const BlasInt,
            ta: *const c_char, tc: *const c_char) {
            if [m, n, lda, ldc].iter().any(|p| p.is_null() || !p.is_aligned()) { return }
            // SAFETY: Fortran supplies readable non-null scalars and live operands at their specified strides.
            ffi(|| unsafe {
                let Some((m, n)) = shape(*m, *n) else { return };
                if m == 0 || n == 0 { return }
                let t = |p| matches!(rd_ch(p), b'T' | b'C');
                add_matrix(Layout::ColMajor, t(ta), t(tc), m, n, read_c(alpha), a, *lda, read_c(beta), c, *ldc, $ops);
            });
        }
    };
}

geadd_abi!(cblas_sgeadd, sgeadd_, f32, f32, |x| x, SINGLE);
geadd_abi!(cblas_dgeadd, dgeadd_, f64, f64, |x| x, DOUBLE);
geadd_abi!(cblas_cgeadd, cgeadd_, [f32; 2], *const [f32; 2], read_c, CSINGLE);
geadd_abi!(cblas_zgeadd, zgeadd_, [f64; 2], *const [f64; 2], read_c, CDOUBLE);
