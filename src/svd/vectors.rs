use crate::number::{axpy, dot, norm, Number};

fn project<W: Number>(x: &mut [W], u: &[W], m: usize) {
    for col in u.chunks_exact(m) {
        let f = dot(W::default(), col, x).neg();
        axpy(f, col, x);
    }
}

pub(super) fn left<W: Number>(m: usize, count: usize, b: &[W], norms: &[f64], order: &[usize]) -> Vec<W> {
    if count == 0 { return Vec::new() }
    let mut basis = crate::gather(m.checked_mul(count).expect("bismuth::svd: output extent overflow"), None);
    let mut unused = vec![1.0; m];
    let mut x = vec![W::default(); m];
    for j in 0..count {
        let length = order.get(j).map_or(0.0, |&c| norms[c]);
        let mut known = length != 0.0;
        if known {
            for (dst, &value) in x.iter_mut().zip(&b[order[j] * m..][..m]) {
                *dst = value.map(|v| v / length);
            }
            // A column this short lost digits to underflow. Without a direction of its own it only fills up the basis.
            if length < f64::MIN_POSITIVE / f64::EPSILON {
                project(&mut x, &basis, m);
                let d = norm(&x);
                known = d > 0.5;
                if known { for v in &mut x { *v = v.map(|v| v / d) } }
            }
        }
        if !known {
            // The coordinate with maximum residual mass remains bounded away
            // from zero, even for the final column of a full unitary basis.
            let i = (0..m).max_by(|&a, &b| f64::total_cmp(&unused[a], &unused[b])).unwrap();
            x.fill(W::default());
            x[i] = W::ONE;
            project(&mut x, &basis, m);
            project(&mut x, &basis, m);
            let d = norm(&x);
            for v in &mut x { *v = v.map(|v| v / d) }
        }
        for (weight, x) in unused.iter_mut().zip(&x) { let [re, im] = x.pair(); *weight -= re * re + im * im; }
        basis.extend_from_slice(&x);
    }
    basis
}
