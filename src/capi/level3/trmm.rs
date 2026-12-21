use super::*;

/// Multiply the compact RHS by the live triangle only. Evaluating structural
/// zeros through GEMM would make an unrelated infinity contaminate the result.
fn multiply<T: Copy + Default + PartialEq>(
    lay: Layout, sd: Side, up: Uplo, transposed: bool, conjugate: bool, m: usize, n: usize, alpha: T,
    a: &[T], b: &[T], unit: bool, one: T, add: fn(T, T) -> T, mul: fn(T, T) -> T, conj: fn(T) -> T,
) -> Vec<T> {
    let d = if sd == Side::Left { m } else { n };
    let (minor, _) = storage(lay, m, n);
    let idx = |i, j, ld| if lay == Layout::RowMajor { i * ld + j } else { j * ld + i };
    let upper = (up == Uplo::Upper) != transposed;
    let at = |i, j| {
        let x = a[if transposed { idx(j, i, d) } else { idx(i, j, d) }];
        if conjugate { conj(x) } else { x }
    };
    let mut out = vec![T::default(); m * n];
    for j in 0..n {
        for i in 0..m {
            let left = sd == Side::Left;
            let pivot = if left { i } else { j };
            let ks = if left == upper { pivot..d } else { 0..pivot + 1 };
            let mut sum = T::default();
            for k in ks {
                let rhs = if left { b[idx(k, j, minor)] } else { b[idx(i, k, minor)] };
                let product = if unit && k == pivot { rhs } else if left { mul(at(i, k), rhs) } else { mul(rhs, at(k, j)) };
                sum = add(sum, product);
            }
            out[idx(i, j, minor)] = if alpha == one { sum } else { mul(alpha, sum) };
        }
    }
    out
}

macro_rules! trmm { ($cblas:ident, $fortran:ident, $ty:ty, $mode:ident, $one:expr, $add:expr, $mul:expr, $conj:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, sd: c_int, up: c_int, ta: c_int, dg: c_int, m: BlasInt, n: BlasInt,
        al: scalar_type!($mode, $ty), a: *const $ty, lda: BlasInt, b: *mut $ty, ldb: BlasInt,
    ) {
        ffi(|| {
            if bad_triangular_mm(const { routine(stringify!($cblas)) }, order, sd, up, ta, dg, m, n, lda, ldb) { return }
            let conj_only = ta == 114;
            let (Some(lay), Some(sd), Some(up), Some(ta), Some(dg)) =
                (layout(order), side(sd), uplo(up), ctrans(if conj_only { 111 } else { ta }), diag(dg)) else { return };
            if m <= 0 || n <= 0 { return }
            let (Ok(m), Ok(n), Ok(lda), Ok(ldb)) =
                (usize::try_from(m), usize::try_from(n), usize::try_from(lda), usize::try_from(ldb)) else { return };
            let d = if sd == Side::Left { m } else { n };
            let (minor, major) = storage(lay, m, n);
            if lda < d || ldb < minor { return }
            if !valid(b, minor, major, ldb) { return }
            let zero = <$ty>::default();
            // SAFETY: ABI caller provides scalar alpha and live B cells. A is read only after
            // validation and implicit diagonal entries are reconstructed in a private buffer.
            unsafe {
                let alpha = value!($mode, al);
                if alpha == zero { scale_rect(lay, m, n, ldb, b, zero, true, |x| x); return }
                let unit = dg == Diag::Unit;
                if (!unit || d > 1) && !valid(a, d, d, lda) { return }
                let sa = tri_ref(a, d, lda, stored_uplo(lay, up), unit);
                let sb = rect_ref(b, minor, major, ldb);
                let transposed = ta != CTranspose::NoTrans;
                let conjugate = conj_only || ta == CTranspose::ConjTrans;
                let out = multiply(lay, sd, up, transposed, conjugate, m, n, alpha, &sa, &sb, unit, $one, $add, $mul, $conj);
                copy_cols(out.as_ptr(), minor, b, ldb, None, minor, major);
            }
        });
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        sd: *const c_char, up: *const c_char, ta: *const c_char, dg: *const c_char, m: *const BlasInt, n: *const BlasInt,
        al: *const $ty, a: *const $ty, lda: *const BlasInt, b: *mut $ty, ldb: *const BlasInt,
    ) {
        if [m, n, lda, ldb].iter().any(|p| p.is_null() || !p.is_aligned()) { return }
        // SAFETY: ABI caller supplies the non-null scalar arguments; CBLAS validates matrix storage.
        unsafe {
            let s = f_flag(rd_ch(sd), b'L', b'R', (141, 142)).unwrap_or(0);
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_blas_tr(rd_ch(ta)).unwrap_or(0);
            let d = f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0);
            let (m, n, lda, ldb) = (*m, *n, *lda, *ldb);
            if bad_triangular_mm(const { routine(stringify!($fortran)) }, 102, s, u, t, d, m, n, lda, ldb)
                || m == 0 || n == 0 { return }
            $cblas(102, s, u, t, d, m, n, forwarded!($mode, al), a, lda, b, ldb);
        }
    }
}; }

trmm!(cblas_strmm, strmm_, f32, val, 1.0, |a, b| a + b, |a, b| a * b, |a| a);
trmm!(cblas_dtrmm, dtrmm_, f64, val, 1.0, |a, b| a + b, |a, b| a * b, |a| a);
macro_rules! complex { ($c:ident, $f:ident, $ty:ty) => {
    trmm!($c, $f, [$ty; 2], ptr, [1.0, 0.0], |a, b| [a[0] + b[0], a[1] + b[1]],
        |a, b| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]], |a| [a[0], -a[1]]);
}; }
complex!(cblas_ctrmm, ctrmm_, f32);
complex!(cblas_ztrmm, ztrmm_, f64);
