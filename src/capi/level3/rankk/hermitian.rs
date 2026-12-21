use super::*;

unsafe fn read_real<R: Copy + Default>(p: *const [R; 2]) -> [R; 2] {
    // SAFETY: the initialized real component is first; the imaginary component is not accessed.
    unsafe { [p.cast::<R>().read(), R::default()] }
}

macro_rules! her2k { ($cblas:ident, $fortran:ident, $real:ty, $gemm:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, up: c_int, tr: c_int, n: BlasInt, k: BlasInt, al: *const [$real; 2],
        a: *const [$real; 2], lda: BlasInt, b: *const [$real; 2], ldb: BlasInt, be: $real, c: *mut [$real; 2], ldc: BlasInt,
    ) {
        ffi(|| {
            if bad_rankk(const { routine(stringify!($cblas)) }, order, up, tr, matches!(tr, 111 | 113),
                n, k, lda, Some(ldb), ldc) { return }
            let (Some(lay), Some(up), Some(ta)) = (layout(order), uplo(up), ctrans(tr)) else { return };
            if ta == CTranspose::Trans || n <= 0 || k < 0 { return }
            let no_trans = ta == CTranspose::NoTrans;
            let minor = if no_trans == (lay == Layout::ColMajor) { n } else { k };
            if lda < minor.max(1) || ldb < minor.max(1) || ldc < n { return }
            let (Ok(n), Ok(k), Ok(lda), Ok(ldb), Ok(ldc)) =
                (usize::try_from(n), usize::try_from(k), usize::try_from(lda), usize::try_from(ldb), usize::try_from(ldc)) else { return };
            let tb = if no_trans { CTranspose::ConjTrans } else { CTranspose::NoTrans };
            // SAFETY: ABI caller supplies used scalars and matrix cells. Rank-k validates
            // each live extent and stages inputs before writing the selected triangle.
            unsafe {
                let alpha = if k == 0 { [0.0; 2] } else { value!(ptr, al) };
                let b = Some((b, ldb, [alpha[0], -alpha[1]]));
                rankk(lay, up, ta, tb, no_trans, n, k, alpha, a, lda, b, [be, 0.0],
                    c, ldc, $gemm, |a, b| [a[0] + b[0], a[1] + b[1]], |b, x| [b[0] * x[0], b[0] * x[1]],
                    [1.0, 0.0], read_real, |x| [x[0], 0.0]);
            }
        });
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        up: *const c_char, tr: *const c_char, n: *const BlasInt, k: *const BlasInt, al: *const [$real; 2],
        a: *const [$real; 2], lda: *const BlasInt, b: *const [$real; 2], ldb: *const BlasInt,
        be: *const $real, c: *mut [$real; 2], ldc: *const BlasInt,
    ) {
        if [n, k, lda, ldb, ldc].iter().any(|p| p.is_null() || !p.is_aligned()) { return }
        // SAFETY: ABI caller supplies the non-null scalar arguments; CBLAS validates live matrix storage.
        unsafe {
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_flag(rd_ch(tr), b'N', b'C', (111, 113)).unwrap_or(0);
            let (n, k, lda, ldb, ldc) = (*n, *k, *lda, *ldb, *ldc);
            if bad_rankk(const { routine(stringify!($fortran)) }, 102, u, t, matches!(t, 111 | 113),
                n, k, lda, Some(ldb), ldc) || n == 0 { return }
            $cblas(102, u, t, n, k, al, a, lda, b, ldb, value!(ptr, be), c, ldc);
        }
    }
}; }
her2k!(cblas_cher2k, cher2k_, f32, cgemm);
her2k!(cblas_zher2k, zher2k_, f64, zgemm);
