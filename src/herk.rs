//! Complex Hermitian rank-k updates, accumulating each selected entry in f64.
#![allow(clippy::too_many_arguments)]

use crate::{CTranspose, Layout, Uplo};

/// Double-complex HERK: update the selected triangle of `C` with
/// `alpha * op(A) * op(A)^H + beta * C` on interleaved `[re, im]` pairs.
/// `op(A)` is `n x k`; leading dimensions count complex elements.
/// The old diagonal imaginary part is ignored and the new one is zero,
/// except on a quick return, which leaves all of `C` untouched.
/// `A` is unused when `alpha == 0` or `k == 0`; `C` is not read when `beta == 0`.
///
/// # Panics
/// On plain transpose, invalid leading dimensions, or insufficient storage for a used matrix.
pub fn zherk(layout: Layout, uplo: Uplo, trans: CTranspose, n: usize, k: usize, alpha: f64,
             a: &[[f64; 2]], lda: usize, beta: f64, c: &mut [[f64; 2]], ldc: usize) {
    herk(layout, uplo, trans, n, k, alpha, a, lda, beta, c, ldc, |x| x);
}

/// Single-complex HERK. Same contract as [`zherk`], rounding once after accumulation in f64.
pub fn cherk(layout: Layout, uplo: Uplo, trans: CTranspose, n: usize, k: usize, alpha: f32,
             a: &[[f32; 2]], lda: usize, beta: f32, c: &mut [[f32; 2]], ldc: usize) {
    herk(layout, uplo, trans, n, k, alpha.into(), a, lda, beta.into(), c, ldc, |x| x as f32);
}

fn herk<F: Copy + Into<f64>>(layout: Layout, uplo: Uplo, trans: CTranspose, n: usize, k: usize,
                             alpha: f64, a: &[[F; 2]], lda: usize, beta: f64,
                             c: &mut [[F; 2]], ldc: usize, back: fn(f64) -> F) {
    assert!(trans != CTranspose::Trans, "bismuth::herk: expected NoTrans or ConjTrans");
    let row = layout == Layout::RowMajor;
    let conjugate = trans == CTranspose::ConjTrans;
    let (minor, major) = if row != conjugate { (k, n) } else { (n, k) };
    assert!(lda >= minor.max(1), "bismuth::herk: invalid lda");
    assert!(ldc >= n.max(1), "bismuth::herk: invalid ldc");
    let product = alpha != 0.0 && k != 0;
    if n == 0 || (!product && beta == 1.0) {
        return;
    }
    let len = |minor, major: usize, ld: usize| {
        ld.checked_mul(major - 1).and_then(|v| v.checked_add(minor))
            .expect("bismuth::herk: matrix extent overflows usize")
    };
    assert!(c.len() >= len(n, n, ldc), "bismuth::herk: short C");
    if product {
        assert!(a.len() >= len(minor, major, lda), "bismuth::herk: short A");
    }

    // Iterate in storage order. In row-major storage the minor index is the
    // logical column; reversing the two factors reverses the imaginary sign.
    let lower = (uplo == Uplo::Lower) != row;
    let (is, ps) = if row != conjugate { (lda, 1) } else { (1, lda) };
    for j in 0..n {
        for i in if lower { j..n } else { 0..j + 1 } {
            let pos = j * ldc + i;
            let diagonal = i == j;
            let mut real = 0.0;
            let mut imag = 0.0;
            if product {
                for p in 0..k {
                    let [xr, xi] = a[i * is + p * ps].map(Into::into);
                    let [yr, yi] = a[j * is + p * ps].map(Into::into);
                    real += xr * yr + xi * yi;
                    if !diagonal {
                        imag += xi * yr - xr * yi;
                    }
                }
                real *= alpha;
                imag *= if row != conjugate { -alpha } else { alpha };
            }
            if beta != 0.0 {
                let old_real = beta * c[pos][0].into();
                real = if product { real + old_real } else { old_real };
                if !diagonal {
                    let old_imag = beta * c[pos][1].into();
                    imag = if product { imag + old_imag } else { old_imag };
                }
            }
            c[pos] = [back(real), back(if diagonal { 0.0 } else { imag })];
        }
    }
}
