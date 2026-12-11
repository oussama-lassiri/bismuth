//! BLIS 5-loop f64 driver (SPEC.md section 6): packs A and B, feeds `bismuth_ukr_f64_8x6` one MR x NR tile at a time.
use crate::ukr::{bismuth_ukr_f64_8x6, MR, NR};
use std::cell::RefCell;
const KC: usize = 384; const MC: usize = 288; const NC: usize = 4080;
thread_local!(static BUF: RefCell<(Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new())) });
/// Packs x(r, p) = src[r*rs + p*cs] (r < rows, p < kc) into w-lane panels, (r, p) at [(r/w)*w*kc + w*p + r%w], pads 0.0.
fn pack(dst: &mut Vec<f64>, src: &[f64], rows: usize, kc: usize, rs: usize, cs: usize, w: usize) -> usize {
    let len = rows.div_ceil(w) * w * kc; // grow-only: dst.len() >= whole panels for this block
    if dst.len() < len + 8 { dst.resize(len + 8, 0.0); }
    let off = dst.as_ptr().align_offset(64); // returned: panels start at dst[off], 64-byte aligned (off < 8)
    for (q, panel) in dst[off..off + len].chunks_exact_mut(w * kc).enumerate() {
        if q * w + w <= rows && rs == 1 { // full panel, lanes contiguous: one w-wide copy per p
            for p in 0..kc { panel[w * p..w * p + w].copy_from_slice(&src[q * w + p * cs..q * w + p * cs + w]); }
            continue;
        }
        if q * w + w <= rows && cs == 1 { // full panel, k contiguous: walk each lane's run of kc values
            for l in 0..w {
                for (p, &v) in src[(q * w + l) * rs..(q * w + l) * rs + kc].iter().enumerate() { panel[w * p + l] = v; }
            }
            continue;
        }
        for p in 0..kc {
            for (l, x) in panel[w * p..w * p + w].iter_mut().enumerate() {
                *x = if q * w + l < rows { src[(q * w + l) * rs + p * cs] } else { 0.0 };
            }
        }
    }
    off
}
/// Column-major C <- alpha*op(A)*op(B) + beta*C. Arguments are already validated by lib.rs.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f64(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize,
                b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if m == 0 || n == 0 || k == 0 || alpha == 0.0 || !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return crate::reference::gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    let ((rsa, csa), (rsb, csb)) = (if ta { (lda, 1) } else { (1, lda) }, if tb { (ldb, 1) } else { (1, ldb) });
    let (kb, mb) = (k.div_ceil(k.div_ceil(KC)), m.div_ceil(m.div_ceil(MC)).next_multiple_of(MR)); // even blocks; mb < MC + MR
    BUF.with_borrow_mut(|(pa, pb)| for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        for pc in (0..k).step_by(kb) {
            let (kc, beta_p) = (kb.min(k - pc), if pc == 0 { beta } else { 1.0 });
            let ob = pack(pb, &b[pc * rsb + jc * csb..], nc, kc, csb, rsb, NR);
            for ic in (0..m).step_by(mb) {
                let mc = mb.min(m - ic);
                let oa = pack(pa, &a[ic * rsa + pc * csa..], mc, kc, rsa, csa, MR); // no resize until next pack: oa/ob valid
                for (jr, ir) in (0..nc).step_by(NR).flat_map(|jr| (0..mc).step_by(MR).map(move |ir| (jr, ir))) {
                    let (mr, nr, c0) = (MR.min(mc - ir), NR.min(nc - jr), (jc + jr) * ldc + ic + ir);
                    // Panel ir/MR of A starts at ir*kc, panel jr/NR of B at jr*kc; the slices check MR*kc / NR*kc values.
                    let (ap, bp) = (pa[oa + ir * kc..oa + (ir + MR) * kc].as_ptr(), pb[ob + jr * kc..ob + (jr + NR) * kc].as_ptr());
                    if mr == MR && nr == NR {
                        // SAFETY: AVX2+FMA detected; ap/bp hold MR*kc / NR*kc; last element (jc+jr+5)*ldc+ic+ir+7 <= ldc*(n-1)+m-1.
                        unsafe { bismuth_ukr_f64_8x6(kc, ap, bp, c[c0..].as_mut_ptr(), ldc, alpha, beta_p) }
                    } else {
                        let mut t = [0.0; MR * NR];
                        // SAFETY: AVX2+FMA detected; ap/bp as above; t holds 8 rows x 6 columns at ldc = MR.
                        unsafe { bismuth_ukr_f64_8x6(kc, ap, bp, t.as_mut_ptr(), MR, alpha, 0.0) }
                        for (j, i) in (0..nr).flat_map(|j| (0..mr).map(move |i| (j, i))) {
                            let x = &mut c[c0 + j * ldc + i]; // beta_p == 0.0: C is never read (may be NaN)
                            *x = if beta_p == 0.0 { t[j * MR + i] } else { t[j * MR + i] + beta_p * *x };
                        }
                    }
                }
            }
        }
    });
}
