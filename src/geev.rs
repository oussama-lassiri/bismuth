//! Dense nonsymmetric complex eigenproblems: balancing, Hessenberg reduction,
//! implicit shifted QR to Schur form, then left/right triangular eigenvector solves.

mod balance;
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
    /// The matrix was replaced by `D^-1 P^T A P D`: original positions of the rows, and the diagonal.
    order: Vec<usize>,
    d: Vec<f64>,
}

impl Schur {
    fn at(&self, i: usize, j: usize) -> Z { self.h[i + j * self.n] }
}

/// Divides by the returned number: so that the largest entry is `high` if it is above, or 1 if it is tiny.
fn rescale(h: &mut [Z], high: f64) -> f64 {
    let peak = h.iter().flatten().fold(0.0, |m: f64, v| m.max(v.abs()));
    let scale = if peak > high { peak / high } else if peak != 0.0 && peak < 1e-120 { peak } else { return 1.0 };
    for v in h.iter_mut().flatten() { *v /= scale; }
    scale
}

#[allow(clippy::too_many_arguments)]
fn compute<T: Copy, R>(n: usize, a: &[T], lda: usize, left: bool, right: bool, real: bool,
                     get: fn(T) -> Z, put: fn(Z) -> R) -> (ComplexEigen<R>, usize) {
    assert!(lda >= n.max(1));
    let empty = ComplexEigen { values: Vec::new(), left: Vec::new(), right: Vec::new() };
    if n == 0 { return (empty, 0) }
    assert!(lda.checked_mul(n - 1).and_then(|v| v.checked_add(n)).is_some_and(|v| v <= a.len()));
    let mut h = vec![ZERO; n * n];
    for j in 0..n {
        for i in 0..n {
            let at = get(a[i + j * lda]);
            if !at.iter().all(|v| v.is_finite()) { return (empty, n) }
            h[i + j * n] = at;
        }
    }
    // Balancing can bring a tiny entry level with a huge one, so before it nothing is made smaller than its norms need.
    let first = rescale(&mut h, 1e305);
    let (order, part) = balance::isolate(n, &mut h);
    let d = balance::balance(n, &mut h, part.clone());
    let second = rescale(&mut h, 1e120);
    let mut q = if left || right { vec![ZERO; n * n] } else { Vec::new() };
    for (j, col) in q.chunks_exact_mut(n).enumerate() { col[j] = ONE; }
    let mut schur = Schur { n, h, q, order, d };
    let unconverged = schur.reduce(real);
    // An eigenvalue that stands alone is an entry of A, which scaling for the others may have rounded to zero.
    let values = (0..n).map(|i| put(if part.contains(&i) { schur.at(i, i).map(|v| v * second * first) } else { get(a[schur.order[i] * (lda + 1)]) })).collect();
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
    compute(n, a, lda, left, right, false, |z| z.map(f64::from), |z| z.map(|v| v as f32))
}

pub(crate) fn compute64(n: usize, a: &[Z], lda: usize, left: bool, right: bool) -> (ComplexEigen<Z>, usize) {
    compute(n, a, lda, left, right, false, |z| z, |z| z)
}

/// General single-complex eigenproblem. An error is the number of leading
/// Schur indices still active when iteration stopped, or `n` if an entry of `a`
/// is infinite or not a number.
pub fn cgeev(n: usize, a: &[[f32; 2]], lda: usize, left: bool, right: bool) -> Result<ComplexEigen<[f32; 2]>, usize> {
    let (result, info) = compute32(n, a, lda, left, right);
    if info == 0 { Ok(result) } else { Err(info) }
}

/// General double-complex eigenproblem, with the same contract as cgeev.
pub fn zgeev(n: usize, a: &[Z], lda: usize, left: bool, right: bool) -> Result<ComplexEigen<Z>, usize> {
    let (result, info) = compute64(n, a, lda, left, right);
    if info == 0 { Ok(result) } else { Err(info) }
}

#[test]
fn repeated_values_of_real_matrices() {
    // Defective double zero, a nilpotent chain, a cycle, a graph with repeated values, and a tiny genuine pair.
    let cycle: Vec<f64> = (0..49).map(|q| f64::from(u8::from(q % 7 == (q / 7 + 1) % 7))).collect();
    let chain: Vec<f64> = (0..36).map(|q| f64::from(u8::from(q % 6 + 1 == q / 6))).collect();
    let graph: Vec<f64> = (0..400).map(|q| f64::from(u8::from((q * q + 6 * q) % 23 < 2))).collect();
    for (n, a) in [(3, vec![1., 1., 0., 1., 0., 1., 1., 0., 1.]), (6, chain), (7, cycle), (20, graph), (2, vec![1., 1e-25, -1e-25, 1.])] {
        let e = dgeev(n, &a, n, true, true).unwrap_or_else(|_| panic!("n = {n}: no result"));
        if n == 2 { assert_eq!(e.wi, [1e-25, -1e-25]) }
        let mut j = 0;
        while j < n {
            let (re, im) = (e.wr[j], e.wi[j]);
            if im != 0. { assert!(im > 0. && e.wr[j + 1] == re && e.wi[j + 1] == -im); }
            for (v, left) in [(&e.right, false), (&e.left, true)] {
                let (x, zero) = (&v[j * n..][..n], vec![0.; n]);
                let y = if im != 0. { &v[(j + 1) * n..][..n] } else { &zero[..] };
                let im = if left { -im } else { im };
                let size: f64 = x.iter().chain(y).map(|v| v * v).sum();
                assert!((size - 1.).abs() < 1e-14);
                for i in 0..n {
                    let at = |v: &[f64]| (0..n).map(|k| if left { a[k + i * n] } else { a[i + k * n] } * v[k]).sum::<f64>();
                    let (r, s) = (at(x) - re * x[i] + im * y[i], at(y) - re * y[i] - im * x[i]);
                    assert!(r.abs().max(s.abs()) < 1e-14 * n as f64, "n = {n}, value {j}: {r:e} {s:e}");
                }
            }
            j += if im != 0. { 2 } else { 1 };
        }
    }
}

#[test]
fn signed_zeros_below_the_subdiagonal_keep_the_order() {
    // Real entries with imaginary parts -0: a sweep that leaves out the zeros below its bulge reorders these values.
    let a = [-1., 2., 0., 0., 1., 0., 2., 0., 0., 1., 1., 1., 2., 2., 0., -1.].map(|v| [v, -0.0]);
    let want = [[2.698805504285623, 0.], [-2.393282658217046, 0.], [-0.6527614230342881, -1.1965675874952297],
                [-0.6527614230342882, 1.1965675874952302]];
    let double = zgeev(4, &a, 4, false, false).unwrap().values;
    let single = cgeev(4, &a.map(|z| z.map(|v| v as f32)), 4, false, false).unwrap().values;
    for (i, w) in want.iter().enumerate() {
        for k in 0..2 {
            assert!((double[i][k] - w[k]).abs() < 1e-12 && (f64::from(single[i][k]) - w[k]).abs() < 1e-6, "{double:?}");
        }
    }
}
