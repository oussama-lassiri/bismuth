//! Scaled cyclic Jacobi diagonalization. Each plane rotation is unitary.
use crate::number::{columns, rotate, Number};
use crate::Uplo;

fn sweep<W: Number>(h: &mut [W], basis: &mut Option<Vec<W>>, n: usize) -> bool {
    let mut changed = false;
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
            changed = true;
        }
    }
    changed
}

pub(crate) fn decompose<W: Number>(
    n: usize, uplo: Uplo, vectors: bool, read: impl Fn(usize, usize) -> W,
) -> Result<(Vec<f64>, Option<Vec<W>>), usize> {
    let len = n.checked_mul(n).ok_or(1usize)?;
    let mut h = vec![W::default(); len];
    let mut largest: f64 = 0.0;
    for j in 0..n {
        let rows = if uplo == Uplo::Lower { j..n } else { 0..j+1 };
        for i in rows {
            let x = read(i, j);
            let [re, im] = x.pair();
            if !re.is_finite() || !im.is_finite() { return Err(1) }
            largest = largest.max(re.abs()).max(im.abs());
            h[i + j*n] = x;
            if i != j { h[j + i*n] = x.conj(); }
        }
    }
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
        let mut v = vec![W::default(); len];
        for i in 0..n { v[i + i*n] = W::ONE; }
        v
    });
    for _ in 0..80 {
        if !sweep(&mut h, &mut basis, n) {
            let mut order: Vec<_> = (0..n).collect();
            let value = |i: usize| h[i+i*n].pair()[0];
            order.sort_by(|&i, &j| value(i).total_cmp(&value(j)));
            let eig = order.iter().map(|&i| value(i) * scale).collect();
            let basis = basis.map(|v| crate::gather(len, order.iter().flat_map(|&i| &v[i*n..(i+1)*n]).copied()));
            return Ok((eig, basis));
        }
    }
    // Positive LAPACK-style convergence status: count remaining off-diagonals on a tridiagonal scale.
    Err(n.saturating_sub(1).max(1))
}
