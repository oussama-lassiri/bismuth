use super::{compute, Z};

/// Real nonsymmetric eigendecomposition. For each conjugate pair, the
/// positive imaginary eigenvalue comes first. The corresponding adjacent
/// vector columns contain the real and imaginary parts of its eigenvector.
pub struct RealEigen<T> {
    pub wr: Vec<T>,
    pub wi: Vec<T>,
    pub left: Vec<T>,
    pub right: Vec<T>,
}

/// The Schur form leaves pairs side by side as exact conjugates and real values without an imaginary part.
fn pack<T>(n: usize, values: &[Z], src: &[Z], put: fn(f64) -> T) -> Vec<T> {
    let mut out = crate::gather(src.len(), None);
    for (j, z) in values.iter().enumerate().take(src.len()) {
        let (col, part) = if z[1] < 0.0 { (j - 1, 1) } else { (j, 0) };
        let col = &src[n * col..][..n];
        let norm = if z[1] == 0.0 { col.iter().map(|z| z[0] * z[0]).sum::<f64>().sqrt() } else { 1.0 };
        out.extend(col.iter().map(|z| put(z[part] / norm)));
    }
    out
}

fn real_eigen<T: Copy>(n: usize, a: &[T], lda: usize, left: bool, right: bool,
                      get: fn(T) -> Z, put: fn(f64) -> T) -> Result<RealEigen<T>, usize> {
    let (result, info) = compute(n, a, lda, left, right, true, get, |z| z);
    if info != 0 { return Err(info) }
    let part = |k: usize| result.values.iter().map(|z| put(z[k] + 0.0)).collect();
    let vectors = |src: &[Z]| pack(n, &result.values, src, put);
    Ok(RealEigen { wr: part(0), wi: part(1), left: vectors(&result.left), right: vectors(&result.right) })
}

/// Real single-precision nonsymmetric eigenproblem with LAPACK pair packing.
pub fn sgeev(n: usize, a: &[f32], lda: usize, left: bool, right: bool) -> Result<RealEigen<f32>, usize> {
    real_eigen(n, a, lda, left, right, |x| [x as f64, 0.0], |x| x as f32)
}

/// Real double-precision nonsymmetric eigenproblem with LAPACK pair packing.
pub fn dgeev(n: usize, a: &[f64], lda: usize, left: bool, right: bool) -> Result<RealEigen<f64>, usize> {
    real_eigen(n, a, lda, left, right, |x| [x, 0.0], |x| x)
}
