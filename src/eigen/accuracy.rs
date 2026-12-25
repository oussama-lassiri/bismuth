//! What the way through a tridiagonal matrix needs to be as good as the Jacobi rotations: the digits of small eigenvalues, and
//! a check of the result.
//!
//! The rotations compute with every row on its own scale. An eigenvalue with the vector v has an error of a few roundings of
//! max(|λ|, s), where s = Σ scale[k] |v[k]|². The reduction makes a few roundings of the largest eigenvalue, whatever λ is.
use super::jacobi;
use crate::number::{dot, Number};

/// The factor by which the error may exceed that of the rotations before something is done about it.
const LOSS: f64 = 4.0;

fn norm(d: &[f64]) -> f64 { d.iter().fold(0.0, |m, x| m.max(x.abs())) }

/// Whether eigenvalues without vectors may miss a digit or more that the rotations would find. A small eigenvalue of an
/// indefinite matrix often comes from cancellation, where the rotations gain less, so that only a large ratio counts.
pub(super) fn loses_digits(d: &[f64], scales: &[f64]) -> bool {
    let (norm, least) = (norm(d), |x: &[f64]| x.iter().fold(f64::MAX, |m, x| m.min(x.abs())));
    let definite = d.iter().all(|&x| x > -1e-14 * d.len() as f64 * norm);
    norm > (if definite { 8.0 } else { 64.0 }) * least(d).max(least(scales))
}

/// Computes the eigenvalues that the reduction may have spoiled again, from their vectors V and the matrix: the rounding errors
/// of Vᴴ H V are those of the scales. The errors of V itself enter squared. Returns false if that fails.
pub(super) fn restore_digits<W: Number>(n: usize, h: &[W], scales: &[f64], d: &mut [f64], basis: &mut [W]) -> bool {
    let (norm, zero) = (norm(d), W::default());
    let own = |v: &[W]| v.iter().zip(scales).fold(0.0, |s, (x, scale)| { let [a, b] = x.pair(); s + scale * (a * a + b * b) });
    let (which, own): (Vec<_>, Vec<_>) = basis.chunks(n).map(own).enumerate().filter(|&(i, s)| norm > LOSS * s.max(d[i].abs())).unzip();
    let k = which.len();
    if k == 0 { return true }
    let mut v = crate::gather(n * k, which.iter().flat_map(|&i| {
        let col = &basis[i * n..(i + 1) * n];
        let length = crate::number::norm(col);
        col.iter().map(move |x| x.map(|x| x / length))
    }));
    let (mut hv, mut g) = (vec![zero; n * k], vec![zero; k * k]);
    W::product(false, n, k, n, 1.0, h, n, &v, n, 0.0, &mut hv, n);
    W::product(true, k, k, n, 1.0, &v, n, &hv, n, 0.0, &mut g, k);
    // What is left beside the diagonal mixes eigenvalues that the reduction could not tell apart, unless it is a rounding error.
    let mut mixed = false;
    for j in 0..k {
        for i in j + 1..k {
            let x = &mut g[i + j * k];
            if x.size() <= 4.0 * f64::EPSILON * (own[i] * own[j]).sqrt() { *x = zero } else { mixed = true }
        }
    }
    let values = if mixed {
        let Ok((values, Some(turn))) = jacobi::decompose(k, crate::Uplo::Lower, true, |i, j| if i == j { g[i + j * k].real() } else { g[i + j * k] }) else { return false };
        W::product(false, n, k, k, 1.0, &v, n, &turn, k, 0.0, &mut hv, n);
        std::mem::swap(&mut v, &mut hv);
        values
    } else { (0..k).map(|i| g[i + i * k].pair()[0]).collect() };
    for ((&i, x), col) in which.iter().zip(values).zip(v.chunks(n)) {
        d[i] = x;
        basis[i * n..(i + 1) * n].copy_from_slice(col);
    }
    true
}

/// Whether the eigenvalues have the sum and the sum of squares that the matrix demands.
pub(super) fn sums_agree<W: Number>(n: usize, h: &[W], d: &[f64]) -> bool {
    let (mut trace, mut squares) = (0.0, 0.0);
    for (j, col) in h.chunks(n).enumerate() {
        trace += col[j].pair()[0];
        squares += dot(W::default(), col, col).pair()[0];
    }
    let (sum, square) = d.iter().fold((0.0, 0.0), |(s, q), x| (s + x, q + x * x));
    let limit = 16.0 * f64::EPSILON * n as f64;
    // A comparison with a value that is not a number is false.
    (sum - trace).abs() <= limit * squares.sqrt() && (square - squares).abs() <= limit * squares
}

/// Whether H V = V Λ and Vᴴ V = I hold for two random combinations of the columns. Any wrong entry changes these.
pub(super) fn probe_agrees<W: Number>(n: usize, h: &[W], d: &[f64], basis: &[W]) -> bool {
    let (zero, mut state) = (W::default(), 0x9e37_79b9_7f4a_7c15u64);
    // Between one and two in size, so that no column goes unnoticed.
    let x = crate::gather(2 * n, (0..2 * n).map(|_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        W::new([(1.0 + (state >> 12) as f64 / 2f64.powi(52)).copysign(state as i64 as f64), 0.0])
    }));
    let scaled = crate::gather(2 * n, x.iter().zip(d.iter().chain(d)).map(|(x, &d)| x.map(|x| x * d)));
    let (mut y, mut unit, mut rest) = (vec![zero; 2 * n], x, scaled);
    let product = |adjoint, f, a: &[W], b: &[W], g, c: &mut [W]| W::product(adjoint, n, 2, n, f, a, n, b, n, g, c, n);
    product(false, 1.0, basis, &unit, 0.0, &mut y);
    product(true, 1.0, basis, &y, -1.0, &mut unit);
    let mut image = vec![zero; 2 * n];
    product(false, 1.0, basis, &rest, 0.0, &mut image);
    rest = image;
    product(false, 1.0, h, &y, -1.0, &mut rest);
    let limit = 16.0 * f64::EPSILON * n as f64;
    let within = |x: &[W], limit: f64| x.iter().all(|x| x.size() <= limit);
    within(&unit, limit) && within(&rest, limit * norm(d))
}
