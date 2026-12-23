//! What the factorizations in double precision compute with: `f64`, or pairs for complex matrices.
use crate::loops::Scalar;
use crate::{CTranspose, Diag, Layout::ColMajor, Side::Left, Transpose, Uplo};

pub(crate) type Z = [f64; 2];

pub(crate) trait Number: Scalar {
    /// A real matrix drops the imaginary part.
    fn new(pair: Z) -> Self;
    fn pair(self) -> Z;
    fn map(self, f: impl Fn(f64) -> f64) -> Self;
    fn size(self) -> f64 { let [a, b] = self.pair(); if b == 0.0 { a.abs() } else { a.hypot(b) } }
    /// Solves for columns with a triangle of `a`, or with its adjoint.
    #[allow(clippy::too_many_arguments)]
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[Self], lda: usize, b: &mut [Self], ldb: usize, columns: usize);
    /// `c = f op(a) b + g c`, where `op(a)`, `a` or its adjoint, is `m x k`.
    #[allow(clippy::too_many_arguments)]
    fn product(adjoint: bool, m: usize, n: usize, k: usize, f: f64, a: &[Self], lda: usize, b: &[Self], ldb: usize, g: f64, c: &mut [Self], ldc: usize);
}

impl Number for f64 {
    fn new(pair: Z) -> f64 { pair[0] }
    fn pair(self) -> Z { [self, 0.0] }
    fn map(self, f: impl Fn(f64) -> f64) -> f64 { f(self) }
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[f64], lda: usize, b: &mut [f64], ldb: usize, columns: usize) {
        let trans = if adjoint { Transpose::Trans } else { Transpose::NoTrans };
        crate::trsm_f64(ColMajor, Left, uplo, trans, diag, n, columns, 1.0, a, lda, b, ldb);
    }
    fn product(adjoint: bool, m: usize, n: usize, k: usize, f: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, g: f64, c: &mut [f64], ldc: usize) {
        let trans = if adjoint { Transpose::Trans } else { Transpose::NoTrans };
        crate::gemm_f64(ColMajor, trans, Transpose::NoTrans, m, n, k, f, a, lda, b, ldb, g, c, ldc);
    }
}
impl Number for Z {
    fn new(pair: Z) -> Z { pair }
    fn pair(self) -> Z { self }
    fn map(self, f: impl Fn(f64) -> f64) -> Z { [f(self[0]), f(self[1])] }
    fn solve(uplo: Uplo, adjoint: bool, diag: Diag, n: usize, a: &[Z], lda: usize, b: &mut [Z], ldb: usize, columns: usize) {
        let trans = if adjoint { CTranspose::ConjTrans } else { CTranspose::NoTrans };
        crate::ztrsm(ColMajor, Left, uplo, trans, diag, n, columns, [1.0, 0.0], a, lda, b, ldb);
    }
    fn product(adjoint: bool, m: usize, n: usize, k: usize, f: f64, a: &[Z], lda: usize, b: &[Z], ldb: usize, g: f64, c: &mut [Z], ldc: usize) {
        let trans = if adjoint { CTranspose::ConjTrans } else { CTranspose::NoTrans };
        crate::zgemm(ColMajor, trans, CTranspose::NoTrans, m, n, k, [f, 0.0], a, lda, b, ldb, [g, 0.0], c, ldc);
    }
}
