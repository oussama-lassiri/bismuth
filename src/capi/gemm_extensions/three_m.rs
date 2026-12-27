use super::*;
use super::grouped::batch_trans;
use crate::capi::diagnostic::routine_with_space;

macro_rules! three_m {
    ($cblas:ident, $fortran:ident, $t:ty, $ops:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, ta: c_int, tb: c_int, m: BlasInt, n: BlasInt, k: BlasInt,
            alpha: *const $t, a: *const $t, lda: BlasInt, b: *const $t, ldb: BlasInt,
            beta: *const $t, c: *mut $t, ldc: BlasInt,
        ) {
            ffi(|| {
                let shape = Shape { order, trans: [ta, tb], size: [m, n, k], ld: [lda, ldb, ldc] };
                if shape.invalid(const { routine_with_space(stringify!($cblas)) }) { return }
                let Some(stored) = shape.storage::<$t>() else { return };
                if alpha.is_null() || beta.is_null() { return } // as in GEMM
                // SAFETY: ABI caller provides readable scalar pointers and live matrices of the validated shape.
                unsafe { gemm(shape, stored, if k == 0 { <$t>::default() } else { read_c(alpha) }, a, b, read_c(beta), c, $ops) };
            });
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            ta: *const c_char, tb: *const c_char, m: *const BlasInt, n: *const BlasInt, k: *const BlasInt,
            alpha: *const $t, a: *const $t, lda: *const BlasInt, b: *const $t, ldb: *const BlasInt,
            beta: *const $t, c: *mut $t, ldc: *const BlasInt,
        ) {
            ffi(|| {
                if ![m, n, k, lda, ldb, ldc].into_iter().all(given) { return }
                // SAFETY: ABI caller provides the flag and dimension scalars by reference.
                unsafe { $cblas(102, batch_trans(rd_ch(ta)), batch_trans(rd_ch(tb)), *m, *n, *k, alpha, a, *lda, b, *ldb, beta, c, *ldc) };
            });
        }
    };
}

three_m!(cblas_cgemm3m, cgemm3m_, [f32; 2], C);
three_m!(cblas_zgemm3m, zgemm3m_, [f64; 2], Z);
