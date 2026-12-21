use super::*;
use crate::capi::diagnostic::{invalid, routine_with_space};

fn bad_geadd(name: Routine, order: c_int, ta: bool, tc: bool, m: BlasInt, n: BlasInt,
    lda: BlasInt, ldc: BlasInt, fortran: bool) -> bool {
    let (rows, cols) = if order == 101 { (n, m) } else { (m, n) };
    let minor = |t| if t { cols.max(1) } else { rows.max(1) };
    let a = (5, lda < minor(ta));
    let c = (8, ldc < minor(tc));
    let (first, second) = if fortran { (c, a) } else { (a, c) };
    let (m_arg, n_arg) = if order == 101 { (2, 1) } else { (1, 2) };
    invalid(name, &[(0, layout(order).is_none()), (m_arg, rows < 0), (n_arg, cols < 0), first, second])
}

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
                if bad_geadd(const { routine_with_space(stringify!($cblas)) }, order, !matches!(ta, 111 | 114),
                    !matches!(tc, 111 | 114), m, n, lda, ldc, false) { return }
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
                let t = |p| matches!(rd_ch(p), b'T' | b'C');
                let (ta, tc) = (t(ta), t(tc));
                if bad_geadd(const { routine_with_space(stringify!($fortran)) }, 102, ta, tc, *m, *n, *lda, *ldc, true) { return }
                let Some((m, n)) = shape(*m, *n) else { return };
                if m == 0 || n == 0 { return }
                add_matrix(Layout::ColMajor, ta, tc, m, n, read_c(alpha), a, *lda, read_c(beta), c, *ldc, $ops);
            });
        }
    };
}

geadd_abi!(cblas_sgeadd, sgeadd_, f32, f32, |x| x, SINGLE);
geadd_abi!(cblas_dgeadd, dgeadd_, f64, f64, |x| x, DOUBLE);
geadd_abi!(cblas_cgeadd, cgeadd_, [f32; 2], *const [f32; 2], read_c, CSINGLE);
geadd_abi!(cblas_zgeadd, zgeadd_, [f64; 2], *const [f64; 2], read_c, CDOUBLE);
