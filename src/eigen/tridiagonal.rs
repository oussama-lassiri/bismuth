//! Eigenvalues by reduction to a tridiagonal matrix. The Jacobi rotations keep the matrices that are small, strongly graded or
//! almost diagonal, and every matrix whose result does not pass a check.
use super::accuracy::{loses_digits, places_agree, probe_agrees, restore_digits, sums_agree};
use super::jacobi::{fill, solve, Eigen};
use crate::number::{axpy, columns, dot, largest, norm, rotate, Number};
use crate::Uplo;
use std::sync::Mutex;

/// Below this size the rotations are about as fast, and much faster if few are needed.
const SMALL: usize = 16;
/// The reflectors that one matrix product applies at a time.
const BLOCK: usize = 32;
/// The rows of eigenvectors that stay in the cache while many rotations pass over them.
const ROWS: usize = 64;
/// The rotations find each eigenvalue of a definite D B D, where B has a unit diagonal, with a relative error that does not
/// depend on D. The reduction loses up to the factor (max D / min D)² of that, which the correction from the eigenvectors wins
/// back. Above this limit for the factor nothing is left to chance, and the rotations do the work.
const SPREAD: f64 = 4096.0;
/// In a matrix with entries around one, what is smaller than this counts as zero. Squares of the others do not vanish.
const TINY: f64 = 1e-100;

/// H = I - tau v vᴴ with v[0] = 1 and Hᴴ x = beta e₁. Replaces x with v and returns beta and tau.
fn reflector<W: Number>(x: &mut [W]) -> (f64, W) {
    let (head, tail) = (x[0], norm(&x[1..]));
    let ([re, im], size) = (head.pair(), head.size().hypot(tail));
    x[0] = W::ONE;
    if size < TINY || (tail == 0.0 && im == 0.0) { return (if size < TINY { 0.0 } else { re }, W::default()) }
    let beta = -size.copysign(re);
    let f = W::ONE.div(W::new([re - beta, im]));
    for x in &mut x[1..] { *x = x.mul(f) }
    (beta, W::new([(beta - re) / beta, -im / beta]))
}

/// `y += a x`, where only the lower triangle of the Hermitian `a` is read.
fn multiply<W: Number>(a: &[W], lda: usize, x: &[W], y: &mut [W]) {
    for j in 0..x.len() {
        let col = &a[j * lda + j..j * lda + x.len()];
        axpy(x[j], col, &mut y[j..]);
        y[j] = dot(y[j], &col[1..], &x[j + 1..]);
    }
}

/// Qᴴ A Q = T for the lower triangle of `a`, whose columns receive the reflectors of Q, with the first one in the second row.
/// Returns their factors and the diagonals of T.
fn reduce<W: Number>(n: usize, a: &mut [W]) -> (Vec<f64>, Vec<f64>, Vec<W>) {
    let zero = W::default();
    let (mut d, mut e, mut tau) = (vec![0.0; n], vec![0.0; n], vec![zero; n]);
    // The columns after a block change by -V Wᴴ - W Vᴴ, all at once in a matrix product.
    let mut w = vec![zero; n * BLOCK];
    for start in (0..n).step_by(BLOCK) {
        let end = n.min(start + BLOCK);
        for j in start..end {
            let (left, rest) = a.split_at_mut(j * n);
            let (col, right) = rest.split_at_mut(n);
            let (before, w) = w.split_at_mut((j - start) * n);
            let pairs = || left[start * n..].chunks(n).zip(before.chunks(n));
            for (v, w) in pairs() {
                axpy(w[j].conj().neg(), &v[j..], &mut col[j..]);
                axpy(v[j].conj().neg(), &w[j..], &mut col[j..]);
            }
            d[j] = col[j].pair()[0];
            col[..=j].fill(zero);
            w[..n].fill(zero);
            if j + 1 == n { break }
            let (v, w) = (&mut col[j + 1..], &mut w[j + 1..n]);
            let (beta, t) = reflector(v);
            (e[j], tau[j]) = (beta, t);
            if t == zero { continue }
            multiply(&right[j + 1..], n, v, w);
            for (x, y) in pairs() {
                let (x, y) = (&x[j + 1..], &y[j + 1..]);
                let (f, g) = (dot(zero, y, v), dot(zero, x, v));
                axpy(f.neg(), x, w);
                axpy(g.neg(), y, w);
            }
            for x in w.iter_mut() { *x = t.mul(*x) }
            axpy(t.mul(dot(zero, w, v)).map(|x| -0.5 * x), v, w);
        }
        let (rows, k) = (n - end, 2 * BLOCK);
        if rows == 0 { break }
        let (v, rest) = a.split_at_mut(end * n);
        let (mut both, mut adjoint) = (vec![zero; rows * k], vec![zero; k * rows]);
        for (q, col) in v[start * n..].chunks(n).chain(w.chunks(n)).enumerate() {
            both[q * rows..][..rows].copy_from_slice(&col[end..]);
            for (i, x) in col[end..].iter().enumerate() { adjoint[(q + BLOCK) % k + i * k] = x.conj() }
        }
        for j in (0..rows).step_by(2 * BLOCK) {
            let columns = (2 * BLOCK).min(rows - j);
            W::product(false, rows - j, columns, k, -1.0, &both[j..], rows, &adjoint[j * k..], k, 1.0, &mut rest[j * n + end + j..], n);
        }
    }
    (d, e, tau)
}

/// The implicit QL method for a tridiagonal matrix: replaces `d` with the eigenvalues, in no order, and hands every rotation
/// of the columns i and i + 1 to `turn`. Returns whether it converged.
fn iterate(d: &mut [f64], e: &mut [f64], mut turn: impl FnMut(usize, f64, f64)) -> bool {
    let n = d.len();
    let norm = d.iter().chain(&*e).fold(0.0, |m: f64, x| m.max(x.abs()));
    for l in 0..n {
        let mut rounds = 0;
        'again: loop {
            // Next to larger ones, eigenvalues near zero never settle to their own digits, only to those of the largest.
            let least = if rounds < 10 { TINY } else { f64::EPSILON * 0.5 * norm };
            let small = |i: usize| e[i].abs() <= (f64::EPSILON * 0.5 * (d[i].abs() + d[i + 1].abs())).max(least);
            let m = (l..n - 1).find(|&i| small(i)).unwrap_or(n - 1);
            if m == l { break }
            if rounds == 60 { return false }
            rounds += 1;
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut g = d[m] - d[l] + e[l] / (g + g.hypot(1.0).copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            for i in (l..m).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let squares = f * f + g * g;
                let r = if squares > TINY { squares.sqrt() } else { f.hypot(g) };
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    continue 'again
                }
                (s, c) = (f / r, g / r);
                g = d[i + 1] - p;
                let r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                turn(i, c, s);
            }
            d[l] -= p;
            (e[l], e[m]) = (g, 0.0);
        }
    }
    true
}

/// Applies the rotations in turn to the columns of all blocks of rows.
fn flush(n: usize, z: &mut [f64], turns: &mut Vec<(usize, f64, f64)>) {
    let team = if n * turns.len() > 1 << 20 { usize::MAX } else { 1 };
    let blocks = Mutex::new(z.chunks_mut(ROWS * n));
    crate::parallel_team(team, &|| loop {
        let Some(block) = blocks.lock().unwrap().next() else { return };
        for &(i, c, s) in &*turns {
            let (x, y) = columns(block, block.len() / n, i, i + 1);
            rotate(x, y, c, s);
        }
    });
    turns.clear();
}

/// Multiplies `b` by Q, in blocks I - V T Vᴴ.
fn apply<W: Number>(n: usize, a: &[W], tau: &[W], b: &mut [W]) {
    let zero = W::default();
    let (mut gram, mut t) = (vec![zero; BLOCK * BLOCK], vec![zero; BLOCK * BLOCK]);
    let (mut w, mut tw) = (vec![zero; BLOCK * n], vec![zero; BLOCK * n]);
    for start in (0..n - 1).step_by(BLOCK).rev() {
        let (rows, k) = (n - 1 - start, BLOCK.min(n - 1 - start));
        let v = &a[start * n + start + 1..];
        W::product(true, k, k, rows, 1.0, v, n, v, n, 0.0, &mut gram, k);
        t.fill(zero);
        for j in 0..k {
            for i in 0..j {
                let total = (i..j).fold(zero, |s, l| s.add(t[i + l * k].mul(gram[l + j * k])));
                t[i + j * k] = total.mul(tau[start + j]).neg();
            }
            t[j + j * k] = tau[start + j];
        }
        W::product(true, k, n, rows, 1.0, v, n, &b[start + 1..], n, 0.0, &mut w, k);
        W::product(false, k, n, k, 1.0, &t, k, &w, k, 0.0, &mut tw, k);
        W::product(false, rows, n, k, -1.0, v, n, &tw, k, 1.0, &mut b[start + 1..], n);
    }
}

/// Puts the eigenvalues in order, and the columns with them.
fn sorted<W: Number>(n: usize, (d, basis): Eigen<W>) -> Eigen<W> {
    if d.windows(2).all(|w| w[0] <= w[1]) { return (d, basis) }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let basis = basis.map(|b| crate::gather(n * n, order.iter().flat_map(|&i| &b[i * n..(i + 1) * n]).copied()));
    (order.iter().map(|&i| d[i]).collect(), basis)
}

/// The eigenvalues and eigenvectors of `h`, whose rows have the scales `scales`, through the tridiagonal matrix. `None` if that
/// did not converge, or if the result is not what `h` demands. With `direct`, eigenvalues alone if that costs few digits.
fn fast<W: Number>(n: usize, h: &[W], scales: &[f64], direct: bool) -> Option<Eigen<W>> {
    let mut a = crate::gather(n * n, h.iter().copied());
    let (mut d, mut e, tau) = reduce(n, &mut a);
    if direct {
        let (mut values, mut rest) = (d.clone(), e.clone());
        if iterate(&mut values, &mut rest, |_, _, _| ()) && sums_agree(n, h, &values) {
            values.sort_by(f64::total_cmp);
            if places_agree(&d, &e, &values) && !loses_digits(&values, scales) { return Some((values, None)) }
        }
    }
    // The eigenvectors of the tridiagonal matrix, which are real, in blocks of rows.
    let (mut z, mut turns) = (vec![0.0; n * n], crate::gather(16 * n, None));
    for (b, block) in z.chunks_mut(ROWS * n).enumerate() {
        let rows = block.len() / n;
        for i in 0..rows { block[i + (b * ROWS + i) * rows] = 1.0 }
    }
    let converged = iterate(&mut d, &mut e, |i, c, s| {
        turns.push((i, c, s));
        if turns.len() == 16 * n { flush(n, &mut z, &mut turns) }
    });
    if !converged { return None }
    flush(n, &mut z, &mut turns);
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let mut basis = vec![W::default(); n * n];
    for (&j, col) in order.iter().zip(basis.chunks_mut(n)) {
        for (block, col) in z.chunks(ROWS * n).zip(col.chunks_mut(ROWS)) {
            for (x, &v) in col.iter_mut().zip(&block[j * (block.len() / n)..]) { *x = W::new([v, 0.0]) }
        }
    }
    drop(z);
    let mut d: Vec<_> = order.iter().map(|&i| d[i]).collect();
    apply(n, &a, &tau, &mut basis);
    drop(a);
    let sound = restore_digits(n, h, scales, &mut d, &mut basis) && sums_agree(n, h, &d) && probe_agrees(n, h, &d, &basis);
    if sound { Some(sorted(n, (d, Some(basis)))) } else { None }
}

/// Whether the rotations are at least as fast: no sweep may need more than the returned number of them. That holds for a matrix
/// with few entries beside the diagonal, if the rotations do not fill it, and for a small one with only tiny entries there.
fn few<W: Number>(n: usize, h: &[W]) -> Option<usize> {
    let root = crate::gather(n, (0..n).map(|i| h[i + i * n].size().sqrt()));
    let above = || (1..n).flat_map(|q| h[q * n..][..q].iter().enumerate().map(move |(p, x)| (p, q, x.size())));
    let weak = 1e-6 * root.iter().fold(0.0, |m: f64, x| m.max(x * x));
    if n < 64 && above().all(|(_, _, x)| x <= weak) { return Some(usize::MAX) }
    let most = n * (n / 3).min(25);
    if above().filter(|&(p, q, x)| x > f64::EPSILON * root[p] * root[q]).nth(most).is_none() { Some(most + 1) } else { None }
}

/// The eigenvalues of a matrix `h` with both triangles that does not fall into blocks. With `direct`, see `fast`.
fn whole<W: Number>(n: usize, mut h: Vec<W>, vectors: bool, direct: bool) -> Result<Eigen<W>, usize> {
    if n < SMALL { return solve(n, h, vectors, usize::MAX) }
    let mut scales: Vec<f64> = h.chunks(n).enumerate().map(|(j, col)| largest(&col[..j]).max(largest(&col[j + 1..]))).collect();
    let peak = (0..n).fold(0.0, |m: f64, j| m.max(scales[j]).max(h[j + j * n].size()));
    // The square of D in each row: the diagonal entry or, where that is small in an indefinite matrix, what the others require.
    for (j, x) in scales.iter_mut().enumerate() { *x = h[j + j * n].size().max(*x * (*x / peak)) }
    if scales.iter().any(|&x| x < peak / SPREAD) { return solve(n, h, vectors, usize::MAX) }
    // A power of two, which costs no digits.
    let scale = f64::from_bits((peak.to_bits() & 0x7ff << 52).max(1));
    for x in &mut h { *x = x.map(|v| v / scale) }
    for x in &mut scales { *x /= scale }
    let (mut d, basis) = match fast(n, &h, &scales, direct) { Some(found) => found, None => solve(n, h, vectors, usize::MAX)? };
    for x in &mut d { *x *= scale }
    Ok((d, basis.filter(|_| vectors)))
}

/// Which rows belong together: those of a block have the same number, and no entry leads from one block to another.
fn blocks<W: Number>(n: usize, h: &[W]) -> (usize, Vec<usize>) {
    let (mut count, mut left, mut block) = (0, n, vec![usize::MAX; n]);
    let mut open = Vec::new();
    for first in 0..n {
        if block[first] != usize::MAX { continue }
        block[first] = count;
        left -= 1;
        open.push(first);
        while let Some(j) = open.pop() {
            if left == 0 { break }
            for (i, &x) in h[j * n..(j + 1) * n].iter().enumerate() {
                if x != W::default() && block[i] == usize::MAX { block[i] = count; left -= 1; open.push(i) }
            }
        }
        count += 1;
    }
    (count, block)
}

pub(crate) fn decompose<W: Number>(
    n: usize, uplo: Uplo, vectors: bool, read: impl Fn(usize, usize) -> W,
) -> Result<(Vec<f64>, Option<Vec<W>>), usize> {
    let mut h = fill(n, uplo, &read)?;
    if let Some(most) = if n < SMALL { Some(usize::MAX) } else { few(n, &h) } {
        match solve(n, h, vectors, most) { Err(0) => h = fill(n, uplo, &read)?, done => return done }
    }
    let (count, block) = blocks(n, &h);
    if count == 1 { return whole(n, h, vectors, !vectors) }
    // Rounding errors of one block must not reach the small eigenvalues of another, and those that take the place of a zero
    // should be as small as they can be next to them: hence never the direct way.
    let mut basis = vec![W::default(); if vectors { n * n } else { 0 }];
    let mut d = Vec::with_capacity(n);
    for b in 0..count {
        let rows: Vec<_> = (0..n).filter(|&i| block[i] == b).collect();
        let m = rows.len();
        let part = crate::gather(m * m, rows.iter().flat_map(|&j| rows.iter().map(move |&i| (i, j))).map(|(i, j)| h[i + j * n]));
        let (values, part) = whole(m, part, vectors, false)?;
        for (j, col) in part.iter().flat_map(|part| part.chunks(m)).enumerate() {
            for (&i, &x) in rows.iter().zip(col) { basis[i + (d.len() + j) * n] = x }
        }
        d.extend(values);
    }
    Ok(sorted(n, (d, if vectors { Some(basis) } else { None })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::Z;

    /// Numbers in -1..1 without a pattern.
    fn noise(i: usize) -> f64 { ((i as f64 + 1.0) * 12.9898).sin() * 43758.5453 % 1.0 }

    /// The larger of the errors of A V = V L and Vᴴ V = I, relative to `peak`, for the lower triangle that `entry` gives.
    fn error<W: Number>(n: usize, uplo: Uplo, peak: f64, entry: impl Fn(usize, usize) -> W) -> f64 {
        let full = |i, j| if i >= j { entry(i, j) } else { entry(j, i).conj() };
        let read = |i, j| { assert!(if uplo == Uplo::Lower { i >= j } else { i <= j }); full(i, j) };
        let (values, basis) = decompose(n, uplo, true, read).unwrap();
        let (alone, none) = decompose(n, uplo, false, read).unwrap();
        assert!(none.is_none() && values.windows(2).all(|w| w[0] <= w[1]));
        let apart = values.iter().zip(&alone).fold(0.0, |m: f64, (x, y)| m.max((x / peak - y / peak).abs()));
        let v = basis.unwrap();
        let a: Vec<W> = (0..n * n).map(|k| full(k % n, k / n).map(|x| x / peak)).collect();
        let (mut gram, mut rest) = (vec![W::default(); n * n], vec![W::default(); n * n]);
        for j in 0..n {
            gram[j + j * n] = W::ONE;
            for i in 0..n { rest[i + j * n] = v[i + j * n].map(|x| x * (values[j] / peak)) }
        }
        W::product(true, n, n, n, 1.0, &v, n, &v, n, -1.0, &mut gram, n);
        W::product(false, n, n, n, 1.0, &a, n, &v, n, -1.0, &mut rest, n);
        gram.iter().chain(&rest).fold(apart, |m, x| m.max(x.size()))
    }

    #[test]
    fn eigenvectors_of_every_kind_of_matrix() {
        for n in [16, 33, 64, 97, 300] {
            let limit = 1e-15 * n as f64 * (n as f64).sqrt();
            for uplo in [Uplo::Lower, Uplo::Upper] {
                let real = |peak: f64, entry: &dyn Fn(usize, usize) -> f64| {
                    let e = error(n, uplo, peak, |i, j| peak * entry(i, j));
                    assert!(e < limit, "{} at {}", e, n);
                };
                let random = |i: usize, j: usize| noise(i * n + j);
                for peak in [1.0, 1e300, 1e-300] { real(peak, &random) }
                real(1.0, &|_, _| 1.0); // rank one, and n - 1 times the same eigenvalue
                real(1.0, &|i, j| if i == j { 2.0 } else if i == j + 1 { -1.0 } else { 0.0 });
                real(1.0, &|i, j| if i % 3 == 0 || j % 3 == 0 { 0.0 } else { random(i, j) });
                real(1.0, &|i, j| if (i < n / 2) != (j < n / 2) { 0.0 } else { random(i, j) });
                real(1.0, &|i, j| if i == j { 1.0 } else if i == j + 1 { 1e-170 } else { 0.0 });
                // Those that the rotations finish at once.
                real(1.0, &|i, j| if i == j { 1.0 } else if j == 0 { -0.1 } else { 0.0 });
                real(1.0, &|i, j| if i == j { random(i, i) } else { 1e-9 * random(i, j) });
                real(1.0, &|i, j| if i == j { 1.0 + random(i, i) } else { 5e-324 });
                let e = error(n, uplo, 1.0, |i, j| -> Z { [random(i, j), if i == j { 0.0 } else { noise(i + j * n + 7) }] });
                assert!(e < limit, "{} at {}, complex", e, n);
            }
        }
    }

    #[test]
    fn small_eigenvalues_next_to_large_entries() {
        // D B D with a well-conditioned B: every eigenvalue has a relative error of a few roundings, as from the rotations.
        let n = 40;
        let read = |i: usize, j: usize| (if i == j { 2.0 } else { noise(i * j) / n as f64 }) * 2f64.powi(-((i + j) as i32));
        let (values, _) = decompose(n, Uplo::Lower, false, read).unwrap();
        // The determinant from the Cholesky factor is as exact.
        let mut a: Vec<f64> = (0..n * n).map(|k| read(k % n, k / n)).collect();
        crate::potrf_f64(Uplo::Lower, n, &mut a, n).unwrap();
        let determinant: f64 = (0..n).map(|i| 2.0 * a[i + i * n].ln()).sum();
        assert!((values.iter().map(|x| x.ln()).sum::<f64>() - determinant).abs() < 1e-11);
    }

    #[test]
    fn numbers_that_are_not_finite() {
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(decompose(20, Uplo::Lower, true, |i, j| if (i, j) == (15, 3) { bad } else { 1.0 }).is_err());
        }
    }
}
