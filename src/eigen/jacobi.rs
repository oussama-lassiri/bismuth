//! Scaled cyclic Jacobi diagonalization. Each plane rotation is unitary.
use crate::number::{columns, rotate, Number};
use crate::Uplo;

/// Eigenvalues in ascending order and, if asked for, eigenvectors in columns.
pub(super) type Eigen<W> = (Vec<f64>, Option<Vec<W>>);

/// Rotates every pair of rows once, but stops after `most` rotations. Returns how many it made.
fn sweep<W: Number>(h: &mut [W], basis: &mut Option<Vec<W>>, n: usize, most: usize) -> usize {
    let mut turns = 0;
    for q in 1..n {
        for p in 0..q {
            let (pp, pq, qq) = (p + p*n, p + q*n, q + q*n);
            let (a, b, d) = (h[pp].pair()[0], h[pq], h[qq].pair()[0]);
            let off = b.size();
            // A local criterion preserves meaningful rotations in small blocks,
            // even if an unrelated diagonal entry is much larger.
            if off <= (f64::EPSILON * a.abs().sqrt()) * d.abs().sqrt() { continue }
            let gap = 0.5*d - 0.5*a;
            let t = if gap == 0.0 { 1.0 } else { off.copysign(gap)/(gap.abs() + gap.hypot(off)) };
            if t == 0.0 { continue }
            if turns == most { return turns }
            let c = 1.0 / 1.0_f64.hypot(t);
            // A subnormal size is too coarse to give b/off the size one, so the phase comes from a larger b.
            let b = if off < 1e-290 { b.map(|x| x * 2f64.powi(100)) } else { b };
            let size = b.size();
            let s = b.map(|x| (x/size) * (c*t));
            let w = t * off;
            let (x, y) = columns(h, n, p, q);
            rotate(x, y, c, s);
            (h[pp], h[pq]) = (W::new([a-w, 0.0]), W::default());
            (h[q + p*n], h[qq]) = (W::default(), W::new([d+w, 0.0]));
            for k in 0..n { (h[p + k*n], h[q + k*n]) = (h[k + p*n].conj(), h[k + q*n].conj()) }
            if let Some(v) = basis {
                let (x, y) = columns(v, n, p, q);
                rotate(x, y, c, s);
            }
            turns += 1;
        }
    }
    turns
}

/// Both triangles of a Hermitian matrix that `read` gives one triangle of, or an error if an entry is not finite.
pub(super) fn fill<W: Number>(n: usize, uplo: Uplo, read: impl Fn(usize, usize) -> W) -> Result<Vec<W>, usize> {
    const SIDE: usize = 64;
    let mut h = vec![W::default(); n.checked_mul(n).ok_or(1usize)?];
    // In squares, which keeps the entries and their mirror images in the cache.
    for (left, top) in (0..n).step_by(SIDE).flat_map(|j| (j..n).step_by(SIDE).map(move |i| (j, i))) {
        for j in left..n.min(left + SIDE) {
            for i in top.max(j)..n.min(top + SIDE) {
                let x = if uplo == Uplo::Lower { read(i, j) } else { read(j, i).conj() };
                let [re, im] = x.pair();
                if !re.is_finite() || !im.is_finite() { return Err(1) }
                h[j + i * n] = x.conj();
                h[i + j * n] = x;
            }
        }
    }
    Ok(h)
}

/// The ascending eigenvalues of `h`, which holds both triangles, and the eigenvectors in columns. Gives up with status 0 as
/// soon as one sweep over all pairs of rows needs more than `most` rotations.
pub(super) fn solve<W: Number>(n: usize, mut h: Vec<W>, vectors: bool, most: usize) -> Result<Eigen<W>, usize> {
    let largest = h.iter().map(|x| x.pair()).fold(0.0, |m: f64, [re, im]| m.max(re.abs()).max(im.abs()));
    // Bound the spectral norm without flattening the dynamic range for
    // ordinary matrices. Lift uniformly tiny matrices out of subnormals.
    let high = f64::MAX / (4.0 * n.max(1) as f64);
    let scale = if largest > high { largest / high }
        else if largest > 0.0 && largest < f64::MIN_POSITIVE.sqrt() { largest }
        else { 1.0 };
    if scale != 1.0 {
        for x in &mut h { *x = x.map(|v| v/scale); }
    }
    let mut basis = vectors.then(|| {
        let mut v = vec![W::default(); n * n];
        for i in 0..n { v[i + i*n] = W::ONE; }
        v
    });
    for _ in 0..80 {
        let turns = sweep(&mut h, &mut basis, n, most);
        if turns == most { return Err(0) }
        if turns == 0 {
            let mut order: Vec<_> = (0..n).collect();
            let value = |i: usize| h[i+i*n].pair()[0];
            order.sort_by(|&i, &j| value(i).total_cmp(&value(j)));
            let eig = order.iter().map(|&i| value(i) * scale).collect();
            let basis = basis.map(|v| crate::gather(n * n, order.iter().flat_map(|&i| &v[i*n..(i+1)*n]).copied()));
            return Ok((eig, basis));
        }
    }
    // Positive LAPACK-style convergence status: count remaining off-diagonals on a tridiagonal scale.
    Err(n.saturating_sub(1).max(1))
}
