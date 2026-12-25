//! Symmetric and Hermitian eigensolvers. Jacobi accumulates in f64 for
//! both precisions and touches only the selected triangle on input.
use crate::number::{Number, Z};
use crate::{Layout, Uplo};

mod accuracy;
mod jacobi;
mod tridiagonal;
pub(crate) use self::tridiagonal::decompose;
pub(crate) mod generalized;
pub use self::generalized::{chegv, dsygv, ssygv, zhegv};

fn eigen<T: Copy, W: Number, R: Copy>(
    layout: Layout, uplo: Uplo, vectors: bool, n: usize, a: &mut [T], lda: usize, w: &mut [R],
    input: impl Fn(&T, bool) -> W, output: fn(W) -> T, real: fn(f64) -> R,
) -> Result<(), usize> {
    assert!(lda >= n.max(1), "bismuth eigenvalue solve: invalid leading dimension");
    if n == 0 { return Ok(()) }
    let len = (n - 1).checked_mul(lda).and_then(|v| v.checked_add(n));
    assert!(len.is_some_and(|len| a.len() >= len) && w.len() >= n, "bismuth eigenvalue solve: short matrix or output");
    let offset = |i, j| if layout == Layout::RowMajor { i * lda + j } else { j * lda + i };
    let (values, basis) = decompose(n, uplo, vectors, |i, j| input(&a[offset(i, j)], i == j))?;
    for (dst, src) in w.iter_mut().zip(values) { *dst = real(src); }
    if let Some(basis) = basis {
        for j in 0..n { for i in 0..n { a[offset(i, j)] = output(basis[i + j*n]); } }
    }
    Ok(())
}

macro_rules! symmetric {
    ($name:ident, $t:ty) => {
        /// Find the ascending eigenvalues of a symmetric matrix. When `vectors`
        /// is true, replace `a` with the orthonormal eigenvectors in columns;
        /// otherwise leave it unchanged. Only the selected triangle is read.
        /// Returns a positive status for nonfinite input or failure to converge.
        ///
        /// # Panics
        /// On an invalid leading dimension or short matrix or output slice.
        pub fn $name(layout: Layout, uplo: Uplo, vectors: bool, n: usize, a: &mut [$t], lda: usize, w: &mut [$t]) -> Result<(), usize> {
            eigen(layout, uplo, vectors, n, a, lda, w, |x, _| f64::from(*x), |x| x as $t, |x| x as $t)
        }
    };
}
macro_rules! hermitian {
    ($name:ident, $t:ty) => {
        /// Find the ascending eigenvalues of a Hermitian matrix of `[re, im]`
        /// pairs. When `vectors` is true, replace `a` with the orthonormal
        /// eigenvectors in columns; otherwise leave it unchanged. Only the
        /// selected triangle and the real parts of its diagonal are read.
        /// Returns a positive status for nonfinite input or failure to converge.
        ///
        /// # Panics
        /// On an invalid leading dimension or short matrix or output slice.
        pub fn $name(layout: Layout, uplo: Uplo, vectors: bool, n: usize, a: &mut [[$t; 2]], lda: usize, w: &mut [$t]) -> Result<(), usize> {
            eigen(layout, uplo, vectors, n, a, lda, w,
                |x, diag| [f64::from(x[0]), if diag { 0.0 } else { f64::from(x[1]) }], |x: Z| x.map(|v| v as $t), |x| x as $t)
        }
    };
}
symmetric!(ssyev, f32);
symmetric!(dsyev, f64);
hermitian!(cheev, f32);
hermitian!(zheev, f64);
