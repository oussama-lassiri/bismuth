//! Scaled cyclic Jacobi diagonalization. Each plane rotation is unitary.
use crate::Uplo;

pub(crate) type Complex = [f64; 2];

fn conj([r, i]: Complex) -> Complex { [r, -i] }

fn multiply([ar, ai]: Complex, [br, bi]: Complex) -> Complex {
    [ar*br - ai*bi, ar*bi + ai*br]
}

fn rotate(x: Complex, y: Complex, c: f64, s: Complex) -> (Complex, Complex) {
    let sy = multiply(conj(s), y);
    let sx = multiply(s, x);
    ([c*x[0] - sy[0], c*x[1] - sy[1]], [c*y[0] + sx[0], c*y[1] + sx[1]])
}

fn sweep(h: &mut [Complex], basis: &mut Option<Vec<Complex>>, n: usize) -> bool {
    let mut changed = false;
    for q in 1..n {
        for p in 0..q {
            let (pp, pq, qq) = (p + p*n, p + q*n, q + q*n);
            let (a, b, d) = (h[pp][0], h[pq], h[qq][0]);
            let off = b[0].hypot(b[1]);
            // A local criterion preserves meaningful rotations in small blocks,
            // even if an unrelated diagonal entry is much larger.
            if off <= (f64::EPSILON * a.abs().sqrt()) * d.abs().sqrt() { continue }
            let gap = 0.5*d - 0.5*a;
            let t = if gap == 0.0 { 1.0 } else { off.copysign(gap)/(gap.abs() + gap.hypot(off)) };
            if t == 0.0 { continue }
            let c = 1.0 / 1.0_f64.hypot(t);
            // A subnormal size is too coarse to give b/off the size one, so the phase comes from a larger b.
            let b = if off < 1e-290 { b.map(|x| x * 2f64.powi(100)) } else { b };
            let size = b[0].hypot(b[1]);
            let s = b.map(|x| (x/size) * (c*t));
            let w = t * off;
            h[pp] = [a-w, 0.0];
            h[qq] = [d+w, 0.0];
            h[pq] = [0.0; 2];
            h[q + p*n] = [0.0; 2];
            for k in 0..n {
                if k != p && k != q {
                    let (u, v) = rotate(h[k + p*n], h[k + q*n], c, s);
                    (h[k + p*n], h[k + q*n], h[p + k*n], h[q + k*n]) = (u, v, conj(u), conj(v));
                }
                if let Some(v) = basis {
                    (v[k + p*n], v[k + q*n]) = rotate(v[k + p*n], v[k + q*n], c, s);
                }
            }
            changed = true;
        }
    }
    changed
}

pub(crate) fn decompose(
    n: usize, uplo: Uplo, vectors: bool, read: impl Fn(usize, usize) -> Complex,
) -> Result<(Vec<f64>, Option<Vec<Complex>>), usize> {
    let len = n.checked_mul(n).ok_or(1usize)?;
    let mut h = vec![[0.0; 2]; len];
    let mut largest: f64 = 0.0;
    for j in 0..n {
        let rows = if uplo == Uplo::Lower { j..n } else { 0..j+1 };
        for i in rows {
            let x = read(i, j);
            if x.iter().any(|v| !v.is_finite()) { return Err(1) }
            largest = largest.max(x[0].abs()).max(x[1].abs());
            h[i + j*n] = x;
            if i != j { h[j + i*n] = conj(x); }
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
        let mut v = vec![[0.0; 2]; len];
        for i in 0..n { v[i + i*n] = [1.0, 0.0]; }
        v
    });
    for _ in 0..80 {
        if !sweep(&mut h, &mut basis, n) {
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by(|&i, &j| h[i+i*n][0].total_cmp(&h[j+j*n][0]));
            let eig = order.iter().map(|&i| h[i+i*n][0] * scale).collect();
            let basis = basis.map(|v| crate::gather(len, order.iter().flat_map(|&i| &v[i*n..(i+1)*n]).copied()));
            return Ok((eig, basis));
        }
    }
    // Positive LAPACK-style convergence status: count remaining off-diagonals on a tridiagonal scale.
    Err(n.saturating_sub(1).max(1))
}
