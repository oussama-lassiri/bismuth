use super::*;

fn symmetric_trans(t: c_int) -> Option<CTranspose> {
    if matches!(t, 111 | 112) { ctrans(t) } else { None }
}

macro_rules! symmetric {
    ($cblas:ident, $fortran:ident, $ty:ty, $mode:ident, $gemm:ident, $enum:ident, $tr:ident,
     $one:expr, $add:expr, $mul:expr $(, $b:ident, $ldb:ident)?) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, up: c_int, tr: c_int, n: BlasInt, k: BlasInt, al: scalar_type!($mode, $ty),
        a: *const $ty, lda: BlasInt, $($b: *const $ty, $ldb: BlasInt,)? be: scalar_type!($mode, $ty), c: *mut $ty, ldc: BlasInt,
    ) {
        ffi(|| {
            if bad_rankk(const { routine(stringify!($cblas)) }, order, up, tr, $tr(tr).is_some(),
                n, k, lda, None $(.or(Some($ldb)))?, ldc) { return }
            let (Some(lay), Some(up), Some(ta)) = (layout(order), uplo(up), $tr(tr)) else { return };
            if n <= 0 || k < 0 { return }
            let no_trans = ta == $enum::NoTrans;
            let minor = if no_trans == (lay == Layout::ColMajor) { n } else { k };
            if lda < minor.max(1) $(|| $ldb < minor.max(1))? || ldc < n { return }
            let (Ok(n), Ok(k), Ok(lda), Ok(ldc) $(, Ok($ldb))?) =
                (usize::try_from(n), usize::try_from(k), usize::try_from(lda), usize::try_from(ldc) $(, usize::try_from($ldb))?) else { return };
            let tb = if no_trans { $enum::Trans } else { $enum::NoTrans };
            // SAFETY: ABI caller supplies used scalars and matrix cells. Rank-k validates
            // each live extent and stages inputs before writing any selected output.
            unsafe {
                let alpha = if k == 0 { <$ty>::default() } else { value!($mode, al) };
                let beta = value!($mode, be);
                let b = None $(.or(Some(($b, $ldb, alpha))))?;
                rankk(lay, up, ta, tb, no_trans, n, k, alpha, a, lda, b, beta,
                    c, ldc, $gemm, $add, $mul, $one, std::ptr::read, |x| x);
            }
        });
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        up: *const c_char, tr: *const c_char, n: *const BlasInt, k: *const BlasInt, al: *const $ty,
        a: *const $ty, lda: *const BlasInt, $($b: *const $ty, $ldb: *const BlasInt,)? be: *const $ty, c: *mut $ty, ldc: *const BlasInt,
    ) {
        if [n, k, lda, ldc $(, $ldb)?].iter().any(|p| p.is_null() || !p.is_aligned()) { return }
        // SAFETY: ABI caller supplies the non-null scalar arguments; CBLAS validates live matrix storage.
        unsafe {
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_tr(rd_ch(tr)).unwrap_or(0);
            let (n, k, lda, ldc $(, $ldb)?) = (*n, *k, *lda, *ldc $(, *$ldb)?);
            if bad_rankk(const { routine(stringify!($fortran)) }, 102, u, t, $tr(t).is_some(),
                n, k, lda, None $(.or(Some($ldb)))?, ldc) || n == 0 { return }
            let alpha = if k == 0 { unused!($mode, $ty) } else { forwarded!($mode, al) };
            $cblas(102, u, t, n, k, alpha, a, lda, $($b, $ldb,)? forwarded!($mode, be), c, ldc);
        }
    }
}; }

macro_rules! unused {
    (val, $ty:ty) => { <$ty>::default() };
    (ptr, $ty:ty) => { std::ptr::null::<$ty>() };
}

symmetric!(cblas_ssyr2k, ssyr2k_, f32, val, gemm_f32, Transpose, trans, 1.0, |a, b| a + b, |a, b| a * b, b, ldb);
symmetric!(cblas_dsyr2k, dsyr2k_, f64, val, gemm_f64, Transpose, trans, 1.0, |a, b| a + b, |a, b| a * b, b, ldb);
macro_rules! complex { ($cb:ident, $f:ident, $ty:ty, $gemm:ident $(, $b:ident, $ldb:ident)?) => {
    symmetric!($cb, $f, [$ty; 2], ptr, $gemm, CTranspose, symmetric_trans, [1.0, 0.0],
        |a, b| [a[0] + b[0], a[1] + b[1]], |a, b| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] $(, $b, $ldb)?);
}; }
complex!(cblas_csyrk, csyrk_, f32, cgemm);
complex!(cblas_zsyrk, zsyrk_, f64, zgemm);
complex!(cblas_csyr2k, csyr2k_, f32, cgemm, b, ldb);
complex!(cblas_zsyr2k, zsyr2k_, f64, zgemm, b, ldb);
