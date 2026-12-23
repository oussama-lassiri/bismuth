use super::{conj, mul, norm, Z, ZERO};

fn correlation(x: &[Z], y: &[Z], a: f64, b: f64) -> Z {
    let mut sum = ZERO;
    for (&x, &y) in x.iter().zip(y) {
        let v = mul(conj(x.map(|q| q / a)), y.map(|q| q / b));
        sum[0] += v[0];
        sum[1] += v[1];
    }
    sum
}

fn rotate(x: &mut [Z], y: &mut [Z], c: f64, s: Z) {
    for (x, y) in x.iter_mut().zip(y) {
        let t = mul(conj(s), *y);
        let u = mul(s, *x);
        *x = [c * x[0] - t[0], c * x[1] - t[1]];
        *y = [u[0] + c * y[0], u[1] + c * y[1]];
    }
}

/// For extreme norm ratios the stored rotation can underflow even though
/// its correction to the small column is representable. Apply the limiting
/// projection from normalized columns rather than multiplying tiny sine by x.
fn project(large: &[Z], small: &mut [Z], a: f64, b: f64, dot: Z) {
    for (&x, y) in large.iter().zip(small) {
        let correction = mul(dot, x.map(|v| v / a));
        *y = [(y[0] / b - correction[0]) * b, (y[1] / b - correction[1]) * b];
    }
}

fn pair(a: &mut [Z], m: usize, i: usize, j: usize) -> (&mut [Z], &mut [Z]) {
    let (left, right) = a.split_at_mut(j * m);
    (&mut left[i * m..][..m], &mut right[..m])
}

pub(super) fn sweep(m: usize, n: usize, a: &mut [Z], v: &mut [Z]) -> Result<(), usize> {
    let tolerance = 2.0 * f64::EPSILON * (m as f64).sqrt();
    // Near underflow each entry is only known to the smallest subnormal number: no finer angle can be reached.
    let coarse = 4.0 * (m as f64).sqrt() * f64::from_bits(1);
    let sweeps = 35 + 6 * n.ilog2();
    let mut reach = vec![0.0f64; n];
    for _ in 0..sweeps {
        // A column in the span of the others shrinks with every sweep and never settles. Compare it with its own
        // greatest length, so that small singular values of columns that were short from the start stay exact.
        for (column, reach) in a.chunks_exact_mut(m).zip(&mut reach) {
            let length = norm(column);
            *reach = reach.max(length);
            if length < 1e-290 * *reach { column.fill(ZERO) }
        }
        let mut changed = false;
        for j in 1..n {
            for i in 0..j {
                let (x, y) = pair(a, m, i, j);
                let (a, b) = (norm(x), norm(y));
                if a == 0.0 || b == 0.0 { continue }
                let dot = correlation(x, y, a, b);
                let abs = dot[0].hypot(dot[1]);
                if abs <= tolerance || abs * a.min(b) <= coarse { continue }
                changed = true;
                let r = a.min(b) / a.max(b);
                let gap = (1.0 - r) * (1.0 + r);
                let cross = 2.0 * r * abs;
                let tan = (cross / (gap + gap.hypot(cross))).copysign(b - a);
                let cos = 1.0 / 1.0f64.hypot(tan);
                let sin = dot.map(|q| q / abs * (tan * cos));
                if r < 1e-150 {
                    if a >= b { project(x, y, a, b, dot); } else { project(y, x, b, a, conj(dot)); }
                } else {
                    rotate(x, y, cos, sin);
                }
                if !v.is_empty() {
                    let (x, y) = pair(v, n, i, j);
                    rotate(x, y, cos, sin);
                }
            }
        }
        if !changed { return Ok(()) }
    }
    Err(1)
}
