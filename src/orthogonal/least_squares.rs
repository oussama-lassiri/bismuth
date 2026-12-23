use super::{check, conj, Codec, Qr, Z, ONE, ZERO};
use crate::{CTranspose::{self, ConjTrans, NoTrans, Trans}, Diag, Layout, Side, Uplo};

/// Power-of-two scaling preserves all normal components before QR or LQ.
fn scale(x: &mut [Z]) -> i32 {
    let max = x.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
    if max == 0.0 || !max.is_finite() || (1e-150..=1e150).contains(&max) { return 0 }
    let power = -(max.log2().floor() as i32);
    scale_by(x, power);
    power
}

fn scale_by(x: &mut [Z], mut power: i32) {
    // Multipliers themselves must be normal, including when x is subnormal
    // or when the ratio of the two input scales exceeds floating-point range.
    while power != 0 {
        let step = power.clamp(-1022, 1023);
        let multiplier = 2f64.powi(step);
        for v in x.iter_mut().flatten() { *v *= multiplier; }
        power -= step;
    }
}

pub(super) fn gels<T: Copy>(trans: CTranspose, m: usize, n: usize, nrhs: usize, a: &mut [T], lda: usize,
                           b: &mut [T], ldb: usize, (get, put): Codec<T>) -> Result<(), usize> {
    let (k, d) = (m.min(n), m.max(n));
    check(a.len(), lda, m, n);
    check(b.len(), ldb, d, nrhs);
    if nrhs == 0 || d == 0 { return Ok(()) }
    let lq = m < n;
    let conjugate_rhs = |x| if trans == Trans { conj(x) } else { x };
    let (rhs_rows, out_rows) = if trans == NoTrans { (m, n) } else { (n, m) };
    let mut qr = Qr::new(lq, m, n, a, lda, get);
    if k == 0 || qr.data.iter().all(|&x| x == ZERO) {
        for j in 0..nrhs { b[j * ldb..j * ldb + d].fill(put(ZERO)); }
        return Ok(());
    }

    let mut rhs = vec![ZERO; d * nrhs];
    for j in 0..nrhs {
        for i in 0..rhs_rows { rhs[i + j * d] = conjugate_rhs(get(b[i + j * ldb])); }
    }
    let power_a = scale(&mut qr.data);
    let power_b = scale(&mut rhs);
    let tau = qr.factor();
    qr.store(lq, a, lda, put);
    // In the QR view, op(A) is either Q R (least squares) or Rᴴ Qᴴ
    // (minimum norm), independent of whether the source was QR or LQ.
    let overdetermined = (trans == NoTrans) != lq;
    if overdetermined { qr.apply_q(true, &tau, &mut rhs, d, nrhs); }
    if let Some(i) = (0..k).find(|&i| qr.data[i + i * d] == ZERO) { return Err(i) }
    crate::ztrsm(Layout::ColMajor, Side::Left, Uplo::Upper,
                 if overdetermined { NoTrans } else { ConjTrans }, Diag::NonUnit,
                 k, nrhs, ONE, &qr.data, d, &mut rhs, d);
    if !overdetermined { qr.apply_q(false, &tau, &mut rhs, d, nrhs); }
    for j in 0..nrhs {
        let col = &mut rhs[j * d..][..d];
        // The rows below the solution hold the residual, which is on the scale of B alone.
        let (x, residual) = col.split_at_mut(out_rows);
        scale_by(x, power_a - power_b);
        scale_by(residual, -power_b);
        for (dst, &src) in b[j * ldb..][..d].iter_mut().zip(col.iter()) { *dst = put(conjugate_rhs(src)); }
    }
    Ok(())
}
