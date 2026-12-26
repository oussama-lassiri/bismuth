use super::geadd::each_cell;
use super::*;
use crate::capi::diagnostic::invalid;

fn bad_matcopy(name: Routine, order: c_int, trans: c_int, m: BlasInt, n: BlasInt,
    lda: BlasInt, ldb: BlasInt, out_of_place: bool) -> bool {
    let (a, b) = if order == 101 { (n, m) } else { (m, n) };
    let target = if matches!(trans, 112 | 113) { b } else { a };
    // The complex IMATCOPY implementations retain OMATCOPY's LDB index.
    let ldb_arg = if out_of_place || matches!(name.0[0], b'C' | b'Z') { 9 } else { 8 };
    invalid(name, &[(1, layout(order).is_none()), (2, transpose_flags(trans).is_none()),
        (3, m < 0), (4, n < 0), (7, lda < a.max(1)), (ldb_arg, ldb < target.max(1))])
}

// Inlined into each exported function, inside `fastest!`, where the operations are constants: called through pointers,
// they would keep the compiler from using vector instructions.
#[inline(always)]
unsafe fn matcopy<T: Copy + Default + PartialEq>(
    layout: Layout, t: bool, conjugate: bool, m: usize, n: usize, alpha: T, a: *const T, lda: BlasInt,
    b: *mut T, ldb: BlasInt, ops: Ops<T>,
) {
    // A row-major matrix is the column-major matrix of its transpose.
    let (m, n) = if layout == Layout::RowMajor { (n, m) } else { (m, n) };
    let layout = Layout::ColMajor;
    let (rows, cols) = if t { (n, m) } else { (m, n) };
    let (Some(ar), Some(br)) = (Rect::new::<T>(layout, m, n, lda), Rect::new::<T>(layout, rows, cols, ldb)) else { return };
    if m == 0 || n == 0 || b.is_null() { return }
    let zero = T::default();
    if alpha != zero && a.is_null() { return }
    let map = |x| ops.scale(alpha, if conjugate { (ops.conj)(x) } else { x });
    let same = a == b.cast_const() && lda == ldb && !t;
    // SAFETY: output live cells are writable. For nonzero alpha the input live cells are initialized;
    // stage overlap unless input and output map every cell to itself.
    unsafe {
        let copy = (alpha != zero && !same && overlaps(a, ar.extent(), b, br.extent())).then(|| ar.pack(a, t, |x| x));
        // Where A is not read, or B is A, the source that each_cell passes on is B itself, and it is ignored.
        if alpha == zero {
            each_cell(rows, cols, b, br.ld, false, b, br.ld, |_, d| d.write_unaligned(zero))
        } else if same {
            each_cell(rows, cols, b, br.ld, false, b, br.ld, |_, d| d.write_unaligned(map(d.read_unaligned())))
        } else {
            // The snapshot is already turned the way of B.
            let (a, lda, t) = copy.as_ref().map_or((a, ar.ld, t), |v| (v.as_ptr(), rows, false));
            each_cell(rows, cols, a, lda, t, b, br.ld, |s, d| d.write_unaligned(map(s.read_unaligned())))
        }
    }
}

macro_rules! matcopy_abi {
    ($out:ident, $in:ident, $fout:ident, $fin:ident, $t:ty, $scalar:ty, $get:expr, $ops:expr) => {
        #[no_mangle]
        pub unsafe extern "C" fn $out(order: c_int, trans: c_int, m: BlasInt, n: BlasInt, alpha: $scalar,
                                      a: *const $t, lda: BlasInt, b: *mut $t, ldb: BlasInt) {
            ffi(|| {
                if bad_matcopy(const { routine(stringify!($out)) }, order, trans, m, n, lda, ldb, true) { return }
                let (Some(layout), Some((t, c)), Some((m, n))) =
                    (layout(order), transpose_flags(trans), shape(m, n)) else { return };
                if m == 0 || n == 0 { return }
                // SAFETY: CBLAS supplies the coefficient and live matrix cells at their validated strides.
                unsafe { fastest!(matcopy(layout, t, c, m, n, ($get)(alpha), a, lda, b, ldb, $ops)) }
            });
        }

        #[no_mangle]
        pub unsafe extern "C" fn $in(order: c_int, trans: c_int, m: BlasInt, n: BlasInt, alpha: $scalar,
                                     a: *mut $t, lda: BlasInt, ldb: BlasInt) {
            if bad_matcopy(const { routine(stringify!($in)) }, order, trans, m, n, lda, ldb, false) { return }
            // SAFETY: IMATCOPY uses the same backing allocation for the two validated shapes.
            unsafe { $out(order, trans, m, n, alpha, a, lda, a, ldb) };
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fout(order: *const c_char, trans: *const c_char, m: *const BlasInt, n: *const BlasInt,
                                       alpha: *const $t, a: *const $t, lda: *const BlasInt, b: *mut $t, ldb: *const BlasInt) {
            if [m, n, lda, ldb].iter().any(|&p| !given(p)) { return }
            // SAFETY: Fortran supplies readable non-null ABI scalars and live matrix cells.
            ffi(|| unsafe {
                let order = f_flag(rd_ch(order), b'R', b'C', (101, 102)).unwrap_or(0);
                let trans = ext_trans(rd_ch(trans)).unwrap_or(0);
                if bad_matcopy(const { routine(stringify!($fout)) }, order, trans, *m, *n, *lda, *ldb, true) { return }
                let (Some(layout), Some((t, c)), Some((m, n))) = (layout(order), transpose_flags(trans), shape(*m, *n)) else { return };
                if m == 0 || n == 0 { return }
                fastest!(matcopy(layout, t, c, m, n, read_c(alpha), a, *lda, b, *ldb, $ops));
            });
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fin(order: *const c_char, trans: *const c_char, m: *const BlasInt, n: *const BlasInt,
                                      alpha: *const $t, a: *mut $t, lda: *const BlasInt, ldb: *const BlasInt) {
            if [m, n, lda, ldb].iter().any(|&p| !given(p)) { return }
            // SAFETY: Fortran provides the flags and dimensions by reference, and one live backing allocation.
            unsafe {
                let ord = f_flag(rd_ch(order), b'R', b'C', (101, 102)).unwrap_or(0);
                let op = ext_trans(rd_ch(trans)).unwrap_or(0);
                if bad_matcopy(const { routine(stringify!($fin)) }, ord, op, *m, *n, *lda, *ldb, false) { return }
                $fout(order, trans, m, n, alpha, a, lda, a, ldb);
            }
        }
    };
}

matcopy_abi!(cblas_somatcopy, cblas_simatcopy, somatcopy_, simatcopy_, f32, f32, |x| x, SINGLE);
matcopy_abi!(cblas_domatcopy, cblas_dimatcopy, domatcopy_, dimatcopy_, f64, f64, |x| x, DOUBLE);
matcopy_abi!(cblas_comatcopy, cblas_cimatcopy, comatcopy_, cimatcopy_, [f32; 2], *const [f32; 2], read_c, CSINGLE);
matcopy_abi!(cblas_zomatcopy, cblas_zimatcopy, zomatcopy_, zimatcopy_, [f64; 2], *const [f64; 2], read_c, CDOUBLE);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_match_the_definition_apart_and_in_place() {
        // Cells outside B keep what they held.
        for (m, n) in [(1usize, 1usize), (7, 19), (19, 7), (24, 16), (41, 33)] {
            for flags in 0..8 {
                let (row, t, in_place) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
                let layout = if row { Layout::RowMajor } else { Layout::ColMajor };
                let ld = m.max(n) + 3;
                let at = |i: usize, j: usize| if row { i * ld + j } else { j * ld + i };
                for alpha in [0.0, 1.0, -0.5] {
                    let a: Vec<f64> = (0..ld * ld).map(|k| (k % 251) as f64).collect();
                    let mut b = if in_place { a.clone() } else { vec![-7.0; ld * ld] };
                    let mut want = b.clone();
                    for i in 0..m { for j in 0..n { let k = if t { at(j, i) } else { at(i, j) }; want[k] = alpha * a[at(i, j)]; } }
                    let from = if in_place { b.as_ptr() } else { a.as_ptr() };
                    // SAFETY: both matrices lie in ld x ld arrays.
                    unsafe { matcopy(layout, t, false, m, n, alpha, from, ld as BlasInt, b.as_mut_ptr(), ld as BlasInt, DOUBLE) }
                    assert_eq!(b, want, "{m} x {n}, flags {flags}, alpha {alpha}");
                }
            }
        }
    }
}
