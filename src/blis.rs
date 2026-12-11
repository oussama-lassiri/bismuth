//! BLIS 5-loop driver (SPEC.md section 6), generic over f64/f32: packs A and B, feeds one MR x NR micro-kernel tile at a time.
use crate::ukr::{bismuth_ukr_f32_16x4_direct, bismuth_ukr_f32_16x6, bismuth_ukr_f64_8x4_direct, bismuth_ukr_f64_8x6};
use std::cell::RefCell;
const MC: usize = 288; const NC: usize = 4080;
thread_local!(static BUF64: RefCell<(Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new())) };
              static BUF32: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) });
/// Packs x(r, p) = src[r*rs + p*cs] (r < rows, p < kc) into w-lane panels, (r, p) at [(r/w)*w*kc + w*p + r%w], pads 0.0.
fn pack<T: Copy + From<i8>>(dst: &mut Vec<T>, src: &[T], rows: usize, kc: usize, rs: usize, cs: usize, w: usize) -> usize {
    let len = rows.div_ceil(w) * w * kc; // grow-only: dst.len() >= whole panels for this block
    if dst.len() < len + 64 / size_of::<T>() { dst.resize(len + 64 / size_of::<T>(), T::from(0)); }
    let off = dst.as_ptr().align_offset(64); // returned: panels start at dst[off], 64-byte aligned (off < 64 / size_of::<T>())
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
                *x = if q * w + l < rows { src[(q * w + l) * rs + p * cs] } else { T::from(0) };
            }
        }
    }
    off
}
/// Column-major C <- alpha*op(A)*op(B) + beta*C. Arguments are already validated by lib.rs.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f64(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize,
                b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    gemm::<f64, 8, 6, 384>(bismuth_ukr_f64_8x6, bismuth_ukr_f64_8x4_direct, &BUF64, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Single-precision [`gemm_f64`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize,
                b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize) {
    gemm::<f32, 16, 6, 512>(bismuth_ukr_f32_16x6, bismuth_ukr_f32_16x4_direct, &BUF32, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// The driver. `ukr` must be a `bismuth_ukr_*` kernel for an MR x NR tile of T (its `# Safety` contract); MR * NR <= 96.
/// `dir` must be the direct NN kernel for an MR x 4 tile of T. KC caps the k-block (f64 384, f32 512: panels fit L1d).
#[allow(clippy::too_many_arguments)]
fn gemm<T, const MR: usize, const NR: usize, const KC: usize>(ukr: unsafe fn(usize, *const T, *const T, *mut T, usize, T, T),
        dir: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        buf: &'static std::thread::LocalKey<RefCell<(Vec<T>, Vec<T>)>>, ta: bool, tb: bool, m: usize, n: usize, k: usize,
        alpha: T, a: &[T], lda: usize, b: &[T], ldb: usize, beta: T, c: &mut [T], ldc: usize)
    where T: Copy + PartialEq + From<i8> + core::ops::Add<Output = T> + core::ops::Mul<Output = T> {
    let (zero, one) = (T::from(0), T::from(1));
    assert!(MR * NR <= 96, "edge tile t holds 96 values");
    if m == 0 || n == 0 || k == 0 || alpha == zero || !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return crate::reference::gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    if !ta && !tb && m % MR == 0 && n % 4 == 0 && k <= 128 { // small/skinny NN: no packing (large k: a page per k-step)
        let mut tile = |ir: usize, jr: usize| {
            // SAFETY: AVX2+FMA detected; ir + MR <= m and jr + 4 <= n, and lib.rs validated (k-1)*lda + m <= a.len(),
            // (n-1)*ldb + k <= b.len(), (n-1)*ldc + m <= c.len(), so every address dir forms is inside a, b and c.
            unsafe { dir(k, a[ir..].as_ptr(), lda, b[jr * ldb..].as_ptr(), ldb, c[ir + jr * ldc..].as_mut_ptr(), ldc, alpha, beta) }
        };
        if n <= m { // A strip reused across the inner loop
            for ir in (0..m).step_by(MR) { for jr in (0..n).step_by(4) { tile(ir, jr) } }
        } else { // B strip reused
            for jr in (0..n).step_by(4) { for ir in (0..m).step_by(MR) { tile(ir, jr) } }
        }
        return;
    }
    let ((rsa, csa), (rsb, csb)) = (if ta { (lda, 1) } else { (1, lda) }, if tb { (ldb, 1) } else { (1, ldb) });
    let (kb, mb) = (k.div_ceil(k.div_ceil(KC)), m.div_ceil(m.div_ceil(MC)).next_multiple_of(MR)); // even blocks; mb < MC + MR
    buf.with_borrow_mut(|(pa, pb)| for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        for pc in (0..k).step_by(kb) {
            let (kc, beta_p) = (kb.min(k - pc), if pc == 0 { beta } else { one });
            let ob = pack(pb, &b[pc * rsb + jc * csb..], nc, kc, csb, rsb, NR);
            for ic in (0..m).step_by(mb) {
                let mc = mb.min(m - ic);
                let oa = pack(pa, &a[ic * rsa + pc * csa..], mc, kc, rsa, csa, MR); // no resize until next pack: oa/ob valid
                for (jr, ir) in (0..nc).step_by(NR).flat_map(|jr| (0..mc).step_by(MR).map(move |ir| (jr, ir))) {
                    let (mr, nr, c0) = (MR.min(mc - ir), NR.min(nc - jr), (jc + jr) * ldc + ic + ir);
                    // Panel ir/MR of A starts at ir*kc, panel jr/NR of B at jr*kc; the slices check MR*kc / NR*kc values.
                    let (ap, bp) = (pa[oa + ir * kc..oa + (ir + MR) * kc].as_ptr(), pb[ob + jr * kc..ob + (jr + NR) * kc].as_ptr());
                    if mr == MR && nr == NR {
                        // SAFETY: AVX2+FMA detected; ukr is MR x NR; ap/bp hold MR*kc / NR*kc; last element
                        // (jc+jr+NR-1)*ldc+ic+ir+MR-1 <= ldc*(n-1)+m-1.
                        unsafe { ukr(kc, ap, bp, c[c0..].as_mut_ptr(), ldc, alpha, beta_p) }
                    } else {
                        let mut t = [zero; 96];
                        // SAFETY: AVX2+FMA detected; ap/bp as above; t holds MR rows x NR columns at ldc = MR (MR*NR <= 96).
                        unsafe { ukr(kc, ap, bp, t.as_mut_ptr(), MR, alpha, zero) }
                        for (j, i) in (0..nr).flat_map(|j| (0..mr).map(move |i| (j, i))) {
                            let x = &mut c[c0 + j * ldc + i]; // beta_p == 0.0: C is never read (may be NaN)
                            *x = if beta_p == zero { t[j * MR + i] } else { t[j * MR + i] + beta_p * *x };
                        }
                    }
                }
            }
        }
    });
}
