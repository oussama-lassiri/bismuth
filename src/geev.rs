//! Dense nonsymmetric complex eigenproblems: Hessenberg reduction, implicit
//! shifted QR to Schur form, then left/right triangular eigenvector solves.

mod schur;
mod vectors;
mod real;
pub use self::real::{dgeev, sgeev, RealEigen};

type Z = [f64; 2];
const ZERO: Z = [0.0, 0.0];
const ONE: Z = [1.0, 0.0];

pub struct ComplexEigen<T> {
    pub values: Vec<T>,
    /// Requested left eigenvectors, normalized and stored as columns.
    pub left: Vec<T>,
    /// Requested right eigenvectors, normalized and stored as columns.
    pub right: Vec<T>,
}

fn conj([re, im]: Z) -> Z { [re, -im] }
fn mul([a, b]: Z, [c, d]: Z) -> Z { [a * c - b * d, a * d + b * c] }
fn add([a, b]: Z, [c, d]: Z) -> Z { [a + c, b + d] }
fn sub([a, b]: Z, [c, d]: Z) -> Z { [a - c, b - d] }
fn abs(x: Z) -> f64 { x[0].hypot(x[1]) }

struct Schur {
    n: usize,
    h: Vec<Z>,
    q: Vec<Z>,
}

impl Schur {
    fn at(&self, i: usize, j: usize) -> Z { self.h[i + j * self.n] }
}

fn compute<T: Copy, R>(n: usize, a: &[T], lda: usize, left: bool, right: bool,
                     get: fn(T) -> Z, put: fn(Z) -> R) -> (ComplexEigen<R>, usize) {
    assert!(lda >= n.max(1));
    let empty = ComplexEigen { values: Vec::new(), left: Vec::new(), right: Vec::new() };
    if n == 0 { return (empty, 0) }
    assert!(lda.checked_mul(n - 1).and_then(|v| v.checked_add(n)).is_some_and(|v| v <= a.len()));
    let mut h = vec![ZERO; n * n];
    let mut peak: f64 = 0.0;
    for j in 0..n {
        for i in 0..n {
            let at = get(a[i + j * lda]);
            if !at.iter().all(|v| v.is_finite()) { return (empty, n) }
            h[i + j * n] = at;
            peak = peak.max(at[0].abs()).max(at[1].abs());
        }
    }
    let scale = if peak != 0.0 && !(1e-120..=1e120).contains(&peak) { peak } else { 1.0 };
    if scale != 1.0 { for v in h.iter_mut().flatten() { *v /= scale; } }
    let mut q = if left || right { vec![ZERO; n * n] } else { Vec::new() };
    for (j, col) in q.chunks_exact_mut(n).enumerate() { col[j] = ONE; }
    let mut schur = Schur { n, h, q };
    let unconverged = schur.reduce();
    let values = (0..n).map(|i| put(schur.at(i, i).map(|v| v * scale))).collect();
    let vectors = |wanted, adjoint| -> Vec<R> {
        if wanted && unconverged == 0 {
            schur.vectors(adjoint).into_iter().map(put).collect()
        } else {
            Vec::new()
        }
    };
    (ComplexEigen { values, left: vectors(left, true), right: vectors(right, false) }, unconverged)
}

pub(crate) fn compute32(n: usize, a: &[[f32; 2]], lda: usize, left: bool, right: bool) -> (ComplexEigen<[f32; 2]>, usize) {
    compute(n, a, lda, left, right, |z| z.map(f64::from), |z| z.map(|v| v as f32))
}

pub(crate) fn compute64(n: usize, a: &[Z], lda: usize, left: bool, right: bool) -> (ComplexEigen<Z>, usize) {
    compute(n, a, lda, left, right, |z| z, |z| z)
}

/// General single-complex eigenproblem. An error is the number of leading
/// Schur indices still active when iteration stopped.
pub fn cgeev(n: usize, a: &[[f32; 2]], lda: usize, left: bool, right: bool) -> Result<ComplexEigen<[f32; 2]>, usize> {
    let (result, info) = compute32(n, a, lda, left, right);
    if info == 0 { Ok(result) } else { Err(info) }
}

/// General double-complex eigenproblem, with the same contract as cgeev.
pub fn zgeev(n: usize, a: &[Z], lda: usize, left: bool, right: bool) -> Result<ComplexEigen<Z>, usize> {
    let (result, info) = compute64(n, a, lda, left, right);
    if info == 0 { Ok(result) } else { Err(info) }
}
