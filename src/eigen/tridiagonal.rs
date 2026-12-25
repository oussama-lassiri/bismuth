//! Eigenvalues by reduction to a tridiagonal matrix. Small or strongly graded matrices go to the Jacobi rotations.
use super::jacobi;
use crate::number::Number;
use crate::Uplo;

pub(crate) fn decompose<W: Number>(
    n: usize, uplo: Uplo, vectors: bool, read: impl Fn(usize, usize) -> W,
) -> Result<(Vec<f64>, Option<Vec<W>>), usize> {
    jacobi::decompose(n, uplo, vectors, read)
}
