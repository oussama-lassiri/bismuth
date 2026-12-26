//! Single-threaded 4-column packed GEMM for the additional SIMD backends.
use super::{pack_into, ArchOps};
use core::ops::{Add, Mul};

#[cfg_attr(target_arch = "aarch64", path = "wide/neon.rs")]
#[cfg_attr(target_arch = "powerpc64", path = "wide/vsx.rs")]
#[cfg_attr(target_arch = "riscv64", path = "wide/rvv.rs")]
#[cfg_attr(target_arch = "x86_64", path = "wide/avx512.rs")]
mod kernel;

pub(super) fn available() -> bool {
    kernel::available()
}

macro_rules! entry {
    ($entry:ident, $t:ty, $mr:literal, $kernel:ident, $bound:expr) => {
        #[allow(clippy::too_many_arguments)]
        fn $entry(
            ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: $t,
            a: &[$t], lda: usize, b: &[$t], ldb: usize, beta: $t, c: &mut [$t], ldc: usize,
        ) {
            // RVV permission belongs to the calling thread, not the process.
            #[cfg(target_arch = "riscv64")]
            if !kernel::thread_enabled() {
                return (super::REFERENCE.$entry)(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            }
            // Keep the tuned parallel path when AVX2 is available.
            #[cfg(target_arch = "x86_64")]
            if crate::pool::threads() > 1 && crate::avx2_fma() {
                return (super::AVX2_FMA.$entry)(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            }
            // Preserve the portable driver's recovery for products near the exponent limits.
            if m != 0 && n != 0 && k != 0 && alpha != 0. {
                let extreme = |x: $t| x != 0. && !(1. / $bound..=$bound).contains(&x.abs());
                let scan = |x: &[$t], ld, rows, cols| {
                    x.chunks(ld).take(cols).any(|col| col[..rows].iter().copied().any(extreme))
                };
                let (ar, ac) = if ta { (k, m) } else { (m, k) };
                let (br, bc) = if tb { (n, k) } else { (k, n) };
                // Preserve the portable driver's range when combining partials with beta*C.
                // Never read C when beta makes it irrelevant.
                let extreme_output = beta != 0. && (extreme(beta) || scan(c, ldc, m, n));
                // In f32, a million terms near the bound can also overflow
                // a partial sum even when every individual term fits.
                let extreme_depth = size_of::<$t>() == 4 && k >= 1 << 20;
                if extreme(alpha) || extreme_output || extreme_depth || scan(a, lda, ar, ac) || scan(b, ldb, br, bc) {
                    return (super::REFERENCE.$entry)(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
                }
            }
            // SAFETY: this entry is selected only after ISA detection and, on RVV, thread permission.
            unsafe { gemm::<$t, $mr>(kernel::$kernel, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) }
        }
    };
}

entry!(f64, f64, 8, bismuth_ukr_f64_8x4, 2f64.powi(320));
entry!(f32, f32, 16, bismuth_ukr_f32_16x4, 2f32.powi(36));
pub(super) static OPS: ArchOps = ArchOps { f64, f32 };

type Kernel<T> = unsafe fn(usize, *const T, *const T, *mut T);

/// Safety: the calling CPU/thread must support the kernel's ISA. As in the
/// other drivers, the public entry has already checked all matrix dimensions.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm<T, const MR: usize>(
    kernel: Kernel<T>, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: T,
    a: &[T], lda: usize, b: &[T], ldb: usize, beta: T, c: &mut [T], ldc: usize,
) where T: Copy + From<i8> + PartialEq + Add<Output = T> + Mul<Output = T> {
    const MC: usize = 128;
    const NC: usize = 256;
    const KC: usize = 256;
    const NR: usize = 4;
    let (zero, one) = (T::from(0), T::from(1));
    if m == 0 || n == 0 || k == 0 || alpha == zero {
        return crate::reference::gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    let (ar, ap) = if ta { (lda, 1) } else { (1, lda) };
    let (br, bp) = if tb { (1, ldb) } else { (ldb, 1) };
    let mut pa = vec![zero; m.min(MC).next_multiple_of(MR) * k.min(KC)];
    let mut pb = vec![zero; n.min(NC).next_multiple_of(NR) * k.min(KC)];
    let mut tile = [zero; 64];
    // Match the portable path's sign for exact zero in a negated dot product.
    let flip = alpha == T::from(-1) && beta == zero;
    let scale = if flip { one } else { alpha };
    for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        for pc in (0..k).step_by(KC) {
            let kc = KC.min(k - pc);
            let beta = if pc == 0 { beta } else { one };
            let pb = &mut pb[..nc.next_multiple_of(NR) * kc];
            pack_into::<T, NR>(pb, &b[jc * br + pc * bp..], nc, kc, br, bp);
            for ic in (0..m).step_by(MC) {
                let mc = MC.min(m - ic);
                let pa = &mut pa[..mc.next_multiple_of(MR) * kc];
                pack_into::<T, MR>(pa, &a[ic * ar + pc * ap..], mc, kc, ar, ap);
                for (j, b) in pb.chunks_exact(NR * kc).enumerate() {
                    let jr = j * NR;
                    for (i, a) in pa.chunks_exact(MR * kc).enumerate() {
                        let ir = i * MR;
                        // SAFETY: the ISA was checked, a/b are full packed panels,
                        // and the kernel writes exactly MR*NR <= 64 tile elements.
                        unsafe { kernel(kc, a.as_ptr(), b.as_ptr(), tile.as_mut_ptr()) };
                        for col in 0..NR.min(nc - jr) {
                            let start = (jc + jr + col) * ldc + ic + ir;
                            let dst = &mut c[start..][..MR.min(mc - ir)];
                            for (x, &sum) in dst.iter_mut().zip(&tile[col * MR..]) {
                                let part = scale * sum;
                                let val = if beta == zero { part } else { beta * *x + part };
                                *x = if flip && pc + kc == k { T::from(-1) * val } else { val };
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
