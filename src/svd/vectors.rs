use super::{conj, mul, norm, Z, ZERO};

fn project(x: &mut [Z], u: &[Z], m: usize) {
    for col in u.chunks_exact(m) {
        let mut dot = ZERO;
        for (&q, &v) in col.iter().zip(x.iter()) {
            let z = mul(conj(q), v);
            dot[0] += z[0];
            dot[1] += z[1];
        }
        for (&q, v) in col.iter().zip(x.iter_mut()) {
            let z = mul(q, dot);
            v[0] -= z[0];
            v[1] -= z[1];
        }
    }
}

pub(super) fn left(m: usize, count: usize, b: &[Z], norms: &[f64], order: &[usize]) -> Vec<Z> {
    if count == 0 { return Vec::new() }
    let mut basis = crate::gather(m.checked_mul(count).expect("bismuth::svd: output extent overflow"), None);
    let mut unused = vec![1.0; m];
    let mut x = vec![ZERO; m];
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
                for v in x.iter_mut().flatten() { *v /= d; }
            }
        }
        if !known {
            // The coordinate with maximum residual mass remains bounded away
            // from zero, even for the final column of a full unitary basis.
            let i = (0..m).max_by(|&a, &b| f64::total_cmp(&unused[a], &unused[b])).unwrap();
            x.fill(ZERO);
            x[i][0] = 1.0;
            project(&mut x, &basis, m);
            project(&mut x, &basis, m);
            let d = norm(&x);
            for v in x.iter_mut().flatten() { *v /= d; }
        }
        for (weight, &[re, im]) in unused.iter_mut().zip(&x) { *weight -= re * re + im * im; }
        basis.extend_from_slice(&x);
    }
    basis
}
