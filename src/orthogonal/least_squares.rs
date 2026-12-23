use super::{check, Codec, Qr};
use crate::number::{largest, Number};
use crate::{CTranspose::{self, NoTrans, Trans}, Diag, Uplo};

/// Scales by a power of two, which it returns, only as far as needed: up to `low` if the largest entry is below it, and
/// down to `high` if it is above. More than that would lose small entries next to a huge one.
fn scale<W: Number>(x: &mut [W], low: f64, high: f64) -> i32 {
    let max = largest(x);
    if max == 0.0 || !max.is_finite() || (low..=high).contains(&max) { return 0 }
    let power = (if max < low { low } else { high }.log2().floor() - max.log2().floor()) as i32;
    scale_by(x, power);
    power
}

fn scale_by<W: Number>(x: &mut [W], mut power: i32) {
    // Multipliers themselves must be normal, including when x is subnormal
    // or when the ratio of the two input scales exceeds floating-point range.
    while power != 0 {
        let step = power.clamp(-1022, 1023);
        let multiplier = 2f64.powi(step);
        for v in &mut *x { *v = v.map(|v| v * multiplier) }
        power -= step;
    }
}

pub(super) fn gels<T: Copy, W: Number>(trans: CTranspose, m: usize, n: usize, nrhs: usize, a: &mut [T], lda: usize,
                           b: &mut [T], ldb: usize, (get, put): Codec<T, W>) -> Result<(), usize> {
    let (k, d) = (m.min(n), m.max(n));
    check(a.len(), lda, m, n);
    check(b.len(), ldb, d, nrhs);
    if nrhs == 0 || d == 0 { return Ok(()) }
    let lq = m < n;
    let zero = W::default();
    let conjugate_rhs = |x: W| if trans == Trans { x.conj() } else { x };
    let rhs_rows = if trans == NoTrans { m } else { n };
    let mut qr = Qr::new(lq, m, n, a, lda, get);
    if k == 0 || qr.data.iter().all(|&x| x == zero) {
        for j in 0..nrhs { b[j * ldb..j * ldb + d].fill(put(zero)); }
        return Ok(());
    }

    let mut rhs = vec![zero; d * nrhs];
    for j in 0..nrhs {
        for i in 0..rhs_rows { rhs[i + j * d] = conjugate_rhs(get(b[i + j * ldb])); }
    }
    // In the QR view, op(A) is either Q R (least squares) or Rᴴ Qᴴ
    // (minimum norm), independent of whether the source was QR or LQ.
    let overdetermined = (trans == NoTrans) != lq;
    // With D for the scaling of the view's columns, (A D) y = b gives x = D y, and (A D)ᴴ x = D b keeps x.
    // A D has no large column that A does not have, so D b is no larger than a multiple of x.
    // What is made smaller keeps no more room than reflections need, because its small entries vanish first.
    let high = 2f64.powi(1018 - d.ilog2() as i32 / 2);
    let power_a = crate::gather(k, qr.data.chunks_exact_mut(d).map(|a| scale(a, 1e-290, high)));
    let unscale = |x: &mut [W], more: i32| for (x, &power) in x.chunks_exact_mut(1).zip(&power_a) { scale_by(x, power + more) };
    if !overdetermined { rhs.chunks_exact_mut(d).for_each(|b| unscale(b, 0)); }
    let mut power_b = crate::gather(nrhs, rhs.chunks_exact_mut(d).map(|b| scale(b, 1e-290, f64::MAX)));
    let tau = qr.factor();
    let singular = (0..k).find(|&i| qr.data[i + i * d] == zero);
    if singular.is_none() {
        let solve = |rhs: &mut [W], nrhs| {
            if overdetermined { qr.apply_q(true, false, &tau, rhs, d, nrhs); }
            W::solve(Uplo::Upper, !overdetermined, Diag::NonUnit, k, &qr.data, d, rhs, d, nrhs);
            if !overdetermined { qr.apply_q(false, false, &tau, rhs, d, nrhs); }
        };
        let given = crate::gather(d * nrhs, rhs.iter().copied());
        solve(&mut rhs, nrhs);
        for ((col, given), power) in rhs.chunks_exact_mut(d).zip(given.chunks_exact(d)).zip(&mut power_b) {
            let finite = |x: &[W]| x.iter().flat_map(|v| v.pair()).all(|v| v.is_finite());
            if finite(col) || !finite(given) { continue }
            // What cancels in the end can overflow on the way. Then again with a smaller right-hand side, at most 2^8 times
            // smaller than needed, for the same reason.
            let attempt = |less: i32, col: &mut [W]| {
                col.copy_from_slice(given);
                scale_by(col, -less);
                solve(col, 1);
                finite(col)
            };
            let most = (largest(given).log2() as i32 + 1022).max(0);
            let (mut low, mut high) = (0, most.min(8));
            while !attempt(high, col) && high < most { (low, high) = (high, most.min(2 * high)) }
            while high - low > 8 {
                let middle = (low + high) / 2;
                if attempt(middle, col) { high = middle } else { low = middle }
            }
            attempt(high, col);
            *power -= high;
        }
        for ((j, col), &power) in rhs.chunks_exact_mut(d).enumerate().zip(&power_b) {
            // The rows below the solution hold the residual, which is on the scale of B alone.
            let (x, rest) = col.split_at_mut(if overdetermined { k } else { 0 });
            unscale(x, -power);
            scale_by(rest, -power);
            for (dst, &src) in b[j * ldb..][..d].iter_mut().zip(col.iter()) { *dst = put(conjugate_rhs(src)); }
        }
    }
    for (j, &power) in power_a.iter().enumerate() { scale_by(&mut qr.data[j * d..][..=j], -power); }
    qr.store(lq, a, lda, put);
    singular.map_or(Ok(()), Err)
}
