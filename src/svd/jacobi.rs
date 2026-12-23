use crate::loops::sum;
use crate::number::{columns, dot, norm, rotate, Number};

/// The cosine of the angle between two columns of the lengths `a` and `b`.
fn correlation<W: Number>(x: &[W], y: &[W], a: f64, b: f64) -> W {
    let usual = 1e-140..1e140;
    if usual.contains(&a) && usual.contains(&b) { return dot(W::default(), x, y).map(|v| v / a / b) }
    // SAFETY: the columns have the same length.
    unsafe { sum(W::default(), x.len(), (x.as_ptr(), 1), (y.as_ptr(), 1), |x, y| x.map(|q| q / a).conj().mul(y.map(|q| q / b))) }
}

/// For extreme norm ratios the stored rotation can underflow even though
/// its correction to the small column is representable. Apply the limiting
/// projection from normalized columns rather than multiplying tiny sine by x.
/// Entries that it does not touch keep their digits, which dividing by the length could cost them.
fn project<W: Number>(large: &[W], small: &mut [W], a: f64, b: f64, dot: W) {
    for (&x, y) in large.iter().zip(small) {
        let ([re, im], t) = (y.pair(), dot.mul(x.map(|v| v / a)).pair());
        let less = |v: f64, t: f64| if t == 0.0 { v } else { (v / b - t) * b };
        *y = W::new([less(re, t[0]), less(im, t[1])]);
    }
}

pub(super) fn sweep<W: Number>(m: usize, n: usize, a: &mut [W], v: &mut [W]) -> Result<(), usize> {
    let tolerance = 2.0 * f64::EPSILON * (m as f64).sqrt();
    // Near underflow each entry is only known to the smallest subnormal number: no finer angle can be reached.
    let coarse = 4.0 * (m as f64).sqrt() * f64::from_bits(1);
    // A column in the span of the others can shrink to nothing instead of settling, by at least 1e-15 with every sweep. It
    // may do so: what a structured matrix leaves over in the end can be its smallest singular value.
    let sweeps = 60 + 6 * n.ilog2();
    for _ in 0..sweeps {
        let mut changed = false;
        for j in 1..n {
            for i in 0..j {
                let (x, y) = columns(a, m, i, j);
                let (a, b) = (norm(x), norm(y));
                if a == 0.0 || b == 0.0 { continue }
                let dot = correlation(x, y, a, b);
                let abs = dot.size();
                if abs <= tolerance || abs * a.min(b) <= coarse { continue }
                changed = true;
                let r = a.min(b) / a.max(b);
                let gap = (1.0 - r) * (1.0 + r);
                let cross = 2.0 * r * abs;
                let tan = (cross / (gap + gap.hypot(cross))).copysign(b - a);
                let cos = 1.0 / 1.0f64.hypot(tan);
                let sin = dot.map(|q| q / abs * (tan * cos));
                if r < 1e-150 {
                    if a >= b { project(x, y, a, b, dot); } else { project(y, x, b, a, dot.conj()); }
                } else {
                    rotate(x, y, cos, sin);
                }
                if !v.is_empty() {
                    let (x, y) = columns(v, n, i, j);
                    rotate(x, y, cos, sin);
                }
            }
        }
        if !changed { return Ok(()) }
    }
    Err(1)
}
