//! Simple, obviously-correct scalar GEMM. Never deleted: it is the naive
//! baseline (BENCHLOG Row 1) and the fallback every faster path is judged by.
//!
//! Column-major only; `lib.rs` maps row-major calls onto it. Arguments are
//! assumed validated by the caller (out-of-range slices still panic, since
//! this is safe indexing).

use core::ops::{Add, Mul};

/// `C <- alpha * op(A) * op(B) + beta * C`, column-major.
/// `ta`/`tb`: whether A / B are transposed.
#[allow(clippy::too_many_arguments)]
pub fn gemm<T>(
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: &[T],
    lda: usize,
    b: &[T],
    ldb: usize,
    beta: T,
    c: &mut [T],
    ldc: usize,
) where
    T: Copy + PartialEq + From<i8> + Add<Output = T> + Mul<Output = T>,
{
    let (zero, one) = (T::from(0), T::from(1));
    if m == 0 || n == 0 {
        return;
    }
    for j in 0..n {
        let col = &mut c[j * ldc..j * ldc + m];
        // beta == 0 overwrites C without reading it (BLAS semantics).
        if beta == zero {
            col.fill(zero);
        } else if beta != one {
            for x in col.iter_mut() {
                *x = beta * *x;
            }
        }
        // alpha == 0 never reads A or B.
        if alpha == zero {
            continue;
        }
        for p in 0..k {
            let bpj = if tb { b[j + p * ldb] } else { b[p + j * ldb] };
            let t = alpha * bpj;
            if ta {
                for (i, ci) in col.iter_mut().enumerate() {
                    *ci = *ci + t * a[p + i * lda];
                }
            } else {
                for (ci, &aip) in col.iter_mut().zip(&a[p * lda..p * lda + m]) {
                    *ci = *ci + t * aip;
                }
            }
        }
    }
}
