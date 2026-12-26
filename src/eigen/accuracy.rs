//! What the way through a tridiagonal matrix needs to be as good as the Jacobi rotations: the digits of small eigenvalues, and
//! a check of the result.
//!
//! The rotations compute with every row on its own scale. An eigenvalue with the vector v has an error of a few roundings of
//! max(|λ|, s), where s = Σ scale[k] |v[k]|². The reduction makes a few roundings of the largest eigenvalue, whatever λ is.
use super::jacobi;
use crate::number::{dot, Number};

fn norm(d: &[f64]) -> f64 { d.iter().fold(0.0, |m, x| m.max(x.abs())) }

/// Whether eigenvalues without vectors may miss a digit or more that the rotations would find. A small eigenvalue of an
/// indefinite matrix often comes from cancellation, where the rotations gain less, so that only a large ratio counts.
pub(super) fn loses_digits(d: &[f64], scales: &[f64]) -> bool {
    let (norm, least) = (norm(d), |x: &[f64]| x.iter().fold(f64::MAX, |m, x| m.min(x.abs())));
    let definite = d.iter().all(|&x| x > -1e-14 * d.len() as f64 * norm);
    norm > (if definite { 8.0 } else { 64.0 }) * least(d).max(least(scales))
}

/// Computes the ascending eigenvalues again from their vectors V and the matrix. The rounding errors of Vᴴ H V are those of the
/// scales, and the errors of V enter squared, except between eigenvalues that the reduction could hardly tell apart: these
/// need the products of all their vectors. Returns false if that fails.
pub(super) fn restore_digits<W: Number>(n: usize, h: &[W], scales: &[f64], d: &mut [f64], basis: &mut [W]) -> bool {
    let (norm, zero) = (norm(d), W::default());
    let mut image = vec![zero; n * n];
    W::product(false, n, n, n, 1.0, h, n, basis, n, 0.0, &mut image, n);
    let own: Vec<f64> = basis.chunks(n).zip(&*d).map(|(v, d)| {
        v.iter().zip(scales).fold(0.0, |s, (x, scale)| { let [a, b] = x.pair(); s + scale * (a * a + b * b) }).max(d.abs())
    }).collect();
    // The square of a coupling of some roundings of the norm, divided by this gap, is a rounding of the smaller eigenvalue.
    let near = |i: usize| d[i + 1] - d[i] <= 64.0 * f64::EPSILON * norm * (norm / own[i].min(own[i + 1]));
    let ends: Vec<usize> = (1..=n).filter(|&i| i == n || !near(i - 1)).collect();
    let mut start = 0;
    for end in ends {
        let (k, v, hv) = (end - start, &mut basis[start * n..end * n], &image[start * n..end * n]);
        let (d, own) = (&mut d[start..end], &own[start..end]);
        start = end;
        if k == 1 {
            d[0] = dot(zero, v, hv).pair()[0] / dot(zero, v, v).pair()[0];
            continue
        }
        // With Vᴴ V = I + E this is Vᴴ H V - (E D + D E) / 2, whose eigenvalues are right in spite of E.
        let (mut g, mut e) = (vec![zero; k * k], vec![zero; k * k]);
        W::product(true, k, k, n, 1.0, v, n, hv, n, 0.0, &mut g, k);
        W::product(true, k, k, n, 1.0, v, n, v, n, 0.0, &mut e, k);
        for (j, d) in d.iter_mut().enumerate() { *d = g[j + j * k].pair()[0] }
        let mut mixed = false;
        for j in 0..k {
            for i in j + 1..k {
                let x = g[i + j * k].add(e[i + j * k].map(|e| -e * (0.5 * (d[i] + d[j]))));
                // No more than a rounding error, or no more than that by its effect on two eigenvalues so far apart.
                let effect = x.size() * (x.size() / (d[i] - d[j]).abs().max(f64::MIN_POSITIVE));
                let none = x.size() <= 4.0 * f64::EPSILON * (own[i] * own[j]).sqrt() || effect <= 0.25 * f64::EPSILON * own[i].min(own[j]);
                mixed |= !none;
                g[i + j * k] = if none { zero } else { x };
                g[j + i * k] = g[i + j * k].conj();
            }
        }
        for (j, d) in d.iter_mut().enumerate() { *d *= 2.0 - e[j + j * k].pair()[0] }
        if !mixed { continue }
        for (j, &d) in d.iter().enumerate() { g[j + j * k] = W::new([d, 0.0]) }
        let Ok((values, Some(turn))) = jacobi::solve(k, g, true, usize::MAX) else { return false };
        let mut turned = vec![zero; n * k];
        W::product(false, n, k, k, 1.0, v, n, &turn, k, 0.0, &mut turned, n);
        v.copy_from_slice(&turned);
        d.copy_from_slice(&values);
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

/// Whether every eighth part of the ascending eigenvalues begins at its place among those of the tridiagonal matrix with these
/// diagonals. The sums hardly change if two eigenvalues are wrong by the same amount in opposite directions.
pub(super) fn places_agree(diagonal: &[f64], beside: &[f64], d: &[f64]) -> bool {
    let below = |x: f64| {
        let mut q = 1.0;
        (0..d.len()).filter(|&i| {
            q = diagonal[i] - x - if i == 0 { 0.0 } else { beside[i - 1] * (beside[i - 1] / q) };
            if q == 0.0 { q = -1e-300 }
            q < 0.0
        }).count()
    };
    let room = 4.0 * f64::EPSILON * d.len() as f64 * norm(d);
    (0..d.len()).step_by(d.len().div_ceil(8)).all(|i| below(d[i] - room) <= i && below(d[i] + room) > i)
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
    let limit = 64.0 * f64::EPSILON * n as f64;
    // Both are false for infinite numbers and for those that are none.
    let within = |x: &[W], limit: f64| x.iter().all(|x| x.size() < limit);
    within(&unit, limit) && within(&rest, limit * norm(d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eigen::decompose;
    use crate::number::Z;
    use crate::Uplo::Lower;

    /// Numbers in -1..1 without a pattern.
    fn noise(i: usize) -> f64 { ((i as f64 + 1.0) * 12.9898).sin() * 43758.5453 % 1.0 }

    /// The largest difference between the two ways, with and without vectors, relative to each eigenvalue.
    fn difference<W: Number>(n: usize, entry: impl Fn(usize, usize) -> W) -> f64 {
        let (old, _) = jacobi::solve(n, jacobi::fill(n, Lower, &entry).unwrap(), false, usize::MAX).unwrap();
        let new = |vectors| decompose(n, Lower, vectors, &entry).unwrap().0.into_iter().zip(&old);
        new(true).chain(new(false)).fold(0.0, |m, (x, y)| if x == *y { m } else { m.max(((x - y) / y).abs()) })
    }

    #[test]
    fn small_eigenvalues_have_the_digits_of_the_rotations() {
        // The rotations are right to about ten roundings in all of these.
        let limit = 60.0 * f64::EPSILON;
        for &n in &[16, 21, 40, 70] {
            for &span in &[1.0, 8.0, 64.0, 500.0, 4000.0] {
                // Rows in units that differ, so that the diagonal spans this factor.
                let unit = |i: usize| f64::powf(span, -0.5 * (i * 5 % n) as f64 / (n - 1) as f64);
                let far = |i: usize, j: usize| noise(i * n + j) / n as f64;
                let real = difference(n, |i, j| if i == j { 1.0 } else { far(i, j) } * unit(i) * unit(j));
                let complex = difference(n, |i, j| -> Z { [if i == j { 1.0 } else { far(i, j) }, if i == j { 0.0 } else { far(j, i) }].map(|x| x * unit(i) * unit(j)) });
                let signs = difference(n, |i, j| if i == j { 1.0 - 2.0 * (i % 2) as f64 } else { far(i, j) } * unit(i) * unit(j));
                // One small row beside many equal ones, and one large row.
                let small = difference(n, |i, j| if i == j { if i == n / 2 { 1.0 / span } else { 1.0 } } else if i.max(j) == n / 2 || i.min(j) == n / 2 { far(i, j) / span.sqrt() } else { far(i, j) });
                let large = difference(n, |i, j| if i == j { if i == n / 2 { span } else { 1.0 } } else { far(i, j) });
                let all = [real, complex, signs, small, large];
                assert!(all.iter().all(|&x| x < limit), "{:?} at {} with {}", all, n, span);
            }
            // Equal entries everywhere: the largest eigenvalue is n times the others.
            assert!(difference(n, |i, j| if i == j { 1.0 } else { 0.8 + 0.1 * noise(i * n + j) / n as f64 }) < limit);
        }
    }

    #[test]
    fn eigenvalues_alone_lose_few_digits() {
        // A random matrix, whose small eigenvalues come without the correction. The others lose none, see above.
        for &n in &[16, 40, 70] {
            let entry = |i: usize, j: usize| noise(i * n + j);
            assert_ne!(decompose(n, Lower, false, entry).unwrap().0, decompose(n, Lower, true, entry).unwrap().0);
            assert!(difference(n, entry) < 60.0 * 128.0 * f64::EPSILON);
        }
    }

    #[test]
    fn blocks_do_not_disturb_each_other() {
        // A singular block, two rows that agree to twelve digits and an empty row, all shuffled.
        let n = 31;
        let place = |i: usize| i * 12 % n;
        let entry = |i: usize, j: usize| match (place(i).min(place(j)), place(i).max(place(j))) {
            (28, 28) | (29, 29) => 0.125,
            (28, 29) => 0.125 * (1.0 - 2f64.powi(-40)),
            (_, j) if j < 28 => 1.0,
            _ => 0.0,
        };
        for &vectors in &[false, true] {
            let (values, _) = decompose(n, Lower, vectors, entry).unwrap();
            assert!(values.iter().any(|&x| x == 0.0));
            assert!(values.iter().any(|&x| (x * 2f64.powi(43) - 1.0).abs() < 1e-3), "{:?}", values);
        }
    }

    #[test]
    fn faults_are_noticed() {
        let n = 50;
        let entry = |i: usize, j: usize| noise(i.max(j) * n + i.min(j));
        let h: Vec<f64> = (0..n * n).map(|k| entry(k % n, k / n)).collect();
        let (values, basis) = decompose(n, Lower, true, entry).unwrap();
        let basis = basis.unwrap();
        assert!(sums_agree(n, &h, &values) && probe_agrees(n, &h, &values, &basis));
        for &fault in &[1e-10, -1e-3, f64::NAN, f64::INFINITY] {
            for k in 0..n {
                let mut wrong = values.clone();
                wrong[k] += fault;
                assert!(!sums_agree(n, &h, &wrong) && !probe_agrees(n, &h, &wrong, &basis));
                let mut wrong = basis.clone();
                wrong[(k * 7919) % (n * n)] += fault;
                assert!(!probe_agrees(n, &h, &values, &wrong));
            }
        }
        // The first entry of the tridiagonal matrix that is taken for zero, but is not.
        let (diagonal, beside) = (vec![1.0; 40], vec![1e-6; 40]);
        let right: Vec<f64> = (1..41).map(|i| 1.0 - 2e-6 * (i as f64 * std::f64::consts::PI / 41.0).cos()).collect();
        assert!(places_agree(&diagonal, &beside, &right) && !places_agree(&diagonal, &beside, &diagonal));
        // Two vectors in each other's place are orthonormal, but belong to other eigenvalues.
        let mut wrong = values.clone();
        wrong.swap(3, 40);
        assert!(!probe_agrees(n, &h, &wrong, &basis));
    }
}
