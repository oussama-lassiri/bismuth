//! Complex Hermitian rank-k updates: products of blocks, of which only the selected triangle is used.
#![allow(clippy::too_many_arguments)]

use crate::{CTranspose, CTranspose::{ConjTrans, NoTrans}, Layout, Layout::ColMajor, Uplo};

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
    herk(layout, uplo, trans, n, k, alpha, a, lda, beta, c, ldc, crate::zgemm, |x| x);
}

/// Single-complex HERK, computed in single precision. Same contract as [`zherk`].
pub fn cherk(layout: Layout, uplo: Uplo, trans: CTranspose, n: usize, k: usize, alpha: f32,
             a: &[[f32; 2]], lda: usize, beta: f32, c: &mut [[f32; 2]], ldc: usize) {
    herk(layout, uplo, trans, n, k, alpha.into(), a, lda, beta.into(), c, ldc, crate::cgemm, |x| x as f32);
}

type Gemm<Z> = fn(Layout, CTranspose, CTranspose, usize, usize, usize, Z, &[Z], usize, &[Z], usize, Z, &mut [Z], usize);
/// Rows of the triangles that are cut out of a full product.
const BLOCK: usize = 48;

fn herk<F: Copy + Into<f64>>(layout: Layout, uplo: Uplo, trans: CTranspose, n: usize, k: usize,
                             alpha: f64, a: &[[F; 2]], lda: usize, beta: f64,
                             c: &mut [[F; 2]], ldc: usize, gemm: Gemm<[F; 2]>, back: fn(f64) -> F) {
    assert!(trans != CTranspose::Trans, "bismuth::herk: expected NoTrans or ConjTrans");
    // Rows of a row-major matrix are columns of its transpose, and that of C is its conjugate: with B for the transpose
    // of A, A Aᴴ becomes Bᴴ B.
    let row = layout == Layout::RowMajor;
    let conjugate = (trans == ConjTrans) != row;
    let lower = (uplo == Uplo::Lower) != row;
    let (minor, major) = if conjugate { (k, n) } else { (n, k) };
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

    let real = |x: f64| [back(x), back(0.0)];
    let (first, second) = if conjugate { (ConjTrans, NoTrans) } else { (NoTrans, ConjTrans) };
    let part = |i: usize| &a[if conjugate { i * lda } else { i }..];
    let mut block = vec![real(0.0); if product { n.min(BLOCK).pow(2) } else { 0 }];
    // The rows `at..at + n` and the columns of the same numbers: two triangles and the rectangle between them.
    let mut todo = vec![(0, n)];
    while let Some((at, n)) = todo.pop() {
        if product && n > BLOCK {
            let half = (n / 2).next_multiple_of(BLOCK);
            let (i, j, rows, cols) = if lower { (at + half, at, n - half, half) } else { (at, at + half, half, n - half) };
            gemm(ColMajor, first, second, rows, cols, k, real(alpha), part(i), lda, part(j), lda, real(beta), &mut c[i + j * ldc..], ldc);
            todo.extend([(at + half, n - half), (at, half)]);
            continue;
        }
        if product { gemm(ColMajor, first, second, n, n, k, real(alpha), part(at), lda, part(at), lda, real(0.0), &mut block, n); }
        for j in 0..n {
            for i in if lower { j..n } else { 0..j + 1 } {
                let old = &mut c[at + i + (at + j) * ldc];
                let mut new = if beta == 0.0 { [0.0; 2] } else if i == j { [beta * old[0].into(), 0.0] } else { old.map(|x| beta * x.into()) };
                if product { for (new, x) in new.iter_mut().zip(block[i + j * n]) { *new += x.into() } }
                *old = if i == j { real(new[0]) } else { new.map(back) };
            }
        }
    }
}
