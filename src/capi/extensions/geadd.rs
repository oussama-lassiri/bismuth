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

/// Calls `cell(source, target)` once for every element of a column-major m x n target, along its columns in memory.
/// A transposed source is walked in small square tiles, so that neither side jumps far through memory.
/// # Safety
/// The target holds its columns `ldd` apart, the source its columns (rows, if `transposed`) `lds` apart.
#[inline(always)]
pub(super) unsafe fn each_cell<T>(m: usize, n: usize, src: *const T, lds: usize, transposed: bool,
    dst: *mut T, ldd: usize, cell: impl Fn(*const T, *mut T)) {
    // Eight values of 8 bytes fill one cache line, and eight lines stay in the cache even a power of two apart.
    const TILE: usize = 8;
    // SAFETY: every index is below m or n.
    let turned = |i: usize, j: usize| unsafe { cell(src.add(i * lds + j), dst.add(j * ldd + i)) };
    if !transposed {
        for j in 0..n {
            // SAFETY: column j starts inside both matrices.
            let (s, d) = unsafe { (src.add(j * lds), dst.add(j * ldd)) };
            // SAFETY: i is below m.
            for i in 0..m { unsafe { cell(s.add(i), d.add(i)) } }
        }
        return;
    }
    let (full_m, full_n) = (m - m % TILE, n - n % TILE);
    for bj in (0..full_n).step_by(TILE) {
        // Tiles of a fixed size let the compiler unroll them.
        for bi in (0..full_m).step_by(TILE) { for j in 0..TILE { for i in 0..TILE { turned(bi + i, bj + j) } } }
        for j in bj..bj + TILE { for i in full_m..m { turned(i, j) } }
    }
    for j in full_n..n { for i in 0..m { turned(i, j) } }
}

// Inlined into each exported function, inside `fastest!`, where the operations are constants: called through pointers,
// they would keep the compiler from using vector instructions.
#[inline(always)]
unsafe fn add_matrix<T: Copy + Default + PartialEq>(
    layout: Layout, ta: bool, tc: bool, m: usize, n: usize, alpha: T, a: *const T, lda: BlasInt,
    beta: T, c: *mut T, ldc: BlasInt, ops: Ops<T>,
) {
    if m == 0 || n == 0 { return }
    // A row-major matrix is the column-major matrix of its transpose.
    let (m, n) = if layout == Layout::RowMajor { (n, m) } else { (m, n) };
    // Turning the whole sum over makes C the side that is not transposed, so that its columns lie together in memory.
    let (m, n, ta, tc) = if tc { (n, m, !ta, false) } else { (m, n, ta, tc) };
    let layout = Layout::ColMajor;
    let ((am, an), (cm, cn)) = (if ta { (n, m) } else { (m, n) }, if tc { (n, m) } else { (m, n) });
    let (Some(ar), Some(cr)) = (Rect::new::<T>(layout, am, an, lda), Rect::new::<T>(layout, cm, cn, ldc)) else { return };
    let zero = T::default();
    if c.is_null() || (alpha != zero && a.is_null()) { return }
    if alpha == zero && beta == ops.one { return }
    // SAFETY: caller provides live C and initialized live A when alpha is nonzero.
    // The snapshot protects overlap, including different transpositions of the same storage.
    unsafe {
        let copy = (alpha != zero && overlaps(a, ar.extent(), c, cr.extent())).then(|| ar.pack(a, ta, |x| x));
        if alpha == zero {
            // A is not read: the source that each_cell passes on is C itself, and it is ignored.
            if beta == zero { each_cell(m, n, c, cr.ld, false, c, cr.ld, |_, d| d.write_unaligned(zero)) }
            else { each_cell(m, n, c, cr.ld, false, c, cr.ld, |_, d| d.write_unaligned(ops.scale(beta, d.read_unaligned()))) }
            return;
        }
        // The snapshot is already turned the way of C.
        let (a, lda, ta) = copy.as_ref().map_or((a, ar.ld, ta), |v| (v.as_ptr(), m, false));
        if beta == zero {
            each_cell(m, n, a, lda, ta, c, cr.ld, |s, d| d.write_unaligned(ops.scale(alpha, s.read_unaligned())))
        } else {
            each_cell(m, n, a, lda, ta, c, cr.ld, |s, d| {
                let (ax, bx) = (ops.scale(alpha, s.read_unaligned()), ops.scale(beta, d.read_unaligned()));
                d.write_unaligned((ops.add)(ax, bx));
            })
        }
    }
}

macro_rules! geadd_abi {
    ($cblas:ident, $fortran:ident, $t:ty, $scalar:ty, $get:expr, $ops:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $cblas(order: c_int, ta: c_int, tc: c_int, m: BlasInt, n: BlasInt, alpha: $scalar,
                                        a: *const $t, lda: BlasInt, beta: $scalar, c: *mut $t, ldc: BlasInt) {
            ffi(|| {
                let (name, sides) = (const { routine_with_space(stringify!($cblas)) }, (transpose_flags(ta), transpose_flags(tc)));
                // The transpositions come last in the Fortran routine, whose numbers count.
                if bad_geadd(name, order, !matches!(ta, 111 | 114), !matches!(tc, 111 | 114), m, n, lda, ldc, false)
                    || invalid(name, &[(9, sides.0.is_none()), (10, sides.1.is_none())]) { return }
                let (Some(layout), (Some((ta, _)), Some((tc, _))), Some((m, n))) = (layout(order), sides, shape(m, n)) else { return };
                if m == 0 || n == 0 { return }
                // SAFETY: CBLAS supplies coefficients and live operands; GEADD flags select storage, not conjugation.
                unsafe { fastest!(add_matrix(layout, ta, tc, m, n, ($get)(alpha), a, lda, ($get)(beta), c, ldc, $ops)) }
            });
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fortran(m: *const BlasInt, n: *const BlasInt, alpha: *const $t,
            a: *const $t, lda: *const BlasInt, beta: *const $t, c: *mut $t, ldc: *const BlasInt,
            ta: *const c_char, tc: *const c_char) {
            if [m, n, lda, ldc].iter().any(|&p| !given(p)) { return }
            // SAFETY: Fortran supplies readable non-null scalars and live operands at their specified strides.
            ffi(|| unsafe {
                let (name, sides) = (const { routine_with_space(stringify!($fortran)) }, [ta, tc].map(|p| ext_trans(rd_ch(p)).and_then(transpose_flags)));
                let [ta, tc] = sides.map(|side| side.is_some_and(|(turned, _)| turned));
                if bad_geadd(name, 102, ta, tc, *m, *n, *lda, *ldc, true)
                    || invalid(name, &[(9, sides[0].is_none()), (10, sides[1].is_none())]) { return }
                let Some((m, n)) = shape(*m, *n) else { return };
                if m == 0 || n == 0 { return }
                fastest!(add_matrix(Layout::ColMajor, ta, tc, m, n, read_c(alpha), a, *lda, read_c(beta), c, *ldc, $ops));
            });
        }
    };
}

geadd_abi!(cblas_sgeadd, sgeadd_, f32, f32, |x| x, SINGLE);
geadd_abi!(cblas_dgeadd, dgeadd_, f64, f64, |x| x, DOUBLE);
geadd_abi!(cblas_cgeadd, cgeadd_, [f32; 2], *const [f32; 2], read_c, CSINGLE);
geadd_abi!(cblas_zgeadd, zgeadd_, [f64; 2], *const [f64; 2], read_c, CDOUBLE);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_transposition_is_reported() {
        let call = |ta: &std::ffi::CStr, tc: &std::ffi::CStr| {
            let mut c = 5.0f64;
            // SAFETY: 1 x 1 matrices and scalars by reference.
            let seen = crate::capi::diagnostic::reported(|| unsafe { dgeadd_(&1, &1, &2.0, &3.0, &1, &1.0, &mut c, &1, ta.as_ptr(), tc.as_ptr()) });
            (seen, c)
        };
        let named = |number| vec![("DGEADD".to_string(), number)];
        assert_eq!(call(c"X", c"N"), (named(9), 5.0));
        assert_eq!(call(c"N", c"?"), (named(10), 5.0));
        for flag in [c"N", c"T", c"C", c"R", c"n", c"t"] { assert_eq!(call(flag, flag), (vec![], 11.0)) }
    }

    #[test]
    fn every_layout_and_transposition_matches_the_definition() {
        // Padding holds a marker: it must not change.
        for (m, n) in [(1usize, 1usize), (7, 19), (19, 7), (24, 16), (41, 33)] {
            for flags in 0..8 {
                let (row, ta, tc) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                let layout = if row { Layout::RowMajor } else { Layout::ColMajor };
                let ld = m.max(n) + 3;
                let at = |t: bool, i: usize, j: usize| { let (r, c) = if t { (j, i) } else { (i, j) }; if row { r * ld + c } else { c * ld + r } };
                let a: Vec<f64> = (0..ld * ld).map(|k| (k % 251) as f64).collect();
                for (alpha, beta) in [(1.0, 1.0), (0.5, 0.0), (0.0, 2.0), (-1.0, 3.0)] {
                    let mut c = vec![-7.0; ld * ld];
                    for i in 0..m { for j in 0..n { c[at(tc, i, j)] = (i * 31 + j) as f64; } }
                    let mut want = c.clone();
                    for i in 0..m { for j in 0..n { want[at(tc, i, j)] = alpha * a[at(ta, i, j)] + beta * c[at(tc, i, j)]; } }
                    // SAFETY: both matrices lie in ld x ld arrays.
                    unsafe { add_matrix(layout, ta, tc, m, n, alpha, a.as_ptr(), ld as BlasInt, beta, c.as_mut_ptr(), ld as BlasInt, DOUBLE) }
                    assert_eq!(c, want, "{m} x {n}, flags {flags}, alpha {alpha}, beta {beta}");
                }
            }
        }
    }
}
