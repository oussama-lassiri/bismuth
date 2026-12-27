//! BLIS 5-loop driver (SPEC.md section 6), generic over f64/f32: packs A and B, feeds one MR x NR micro-kernel tile at a time.
#[cfg(target_arch = "x86_64")]
use crate::ukr::{bismuth_ukr_f32_16x3, bismuth_ukr_f32_16x4_direct, bismuth_ukr_f32_16x6, bismuth_ukr_f32_16x6_direct, bismuth_ukr_f32_8x6, bismuth_ukr_f64_4x6, bismuth_ukr_f64_8x3, bismuth_ukr_f64_8x4_direct, bismuth_ukr_f64_8x6, bismuth_ukr_f64_8x6_direct};
#[cfg(target_arch = "x86_64")]
type Ukr<T> = unsafe fn(usize, *const T, *const T, *mut T, usize, T, T);
/// Dispatches a partial/edge packed tile to half-height (MR/2 x 6), half-width (MR x 3), or full MR x NR kernel.
/// # Safety: AVX2+FMA; `ap`/`bp` hold `MR*kc`/`NR*kc`, `dst` covers disjoint `mr x nr` at `ldc` (`beta==0`: C not read).
#[inline(always)]
#[cfg(target_arch = "x86_64")]
unsafe fn ukr_edge<T: Copy + PartialEq + From<i8>, const MR: usize, const NR: usize>(
    u: (Ukr<T>, Ukr<T>, Ukr<T>), kc: usize, ap: *const T, bp: *const T, dst: *mut T, ldc: usize, alpha: T, beta: T, mr: usize, nr: usize,
) {
    let (h, zero) = (MR / 2, T::from(0));
    let (f, ld, direct) = if mr <= h { (u.1, h, mr == h && nr == NR) }
        else if nr <= 3 { (u.2, MR, mr == MR && nr == 3) }
        else { (u.0, MR, false) };
    // SAFETY: caller guarantees AVX2+FMA, packed panels, and valid disjoint mr x nr tile in dst.
    unsafe {
        if direct { return f(kc, ap, bp, dst, ldc, alpha, beta); }
        let mut t = [zero; 96];
        if beta != zero { for j in 0..nr { core::ptr::copy_nonoverlapping(dst.add(j * ldc), t[j * ld..].as_mut_ptr(), mr) } }
        f(kc, ap, bp, t.as_mut_ptr(), ld, alpha, beta);
        for j in 0..nr { core::ptr::copy_nonoverlapping(t[j * ld..].as_ptr(), dst.add(j * ldc), mr) }
    }
}
use std::cell::RefCell;
use std::sync::{atomic::{AtomicPtr, Ordering::{Acquire, Release}}, Mutex};
use crate::pool::PerProcess;
#[cfg(target_arch = "x86_64")]
use std::sync::{atomic::{AtomicUsize, Ordering::Relaxed}, TryLockError};
#[cfg(target_arch = "x86_64")]
const MC: usize = 288;
#[cfg(target_arch = "x86_64")]
const NC: usize = 4080;
/// Bytes that the shared copies of both operands may take. They stay allocated between calls.
#[cfg(all(target_arch = "x86_64", not(test)))]
fn packed_limit() -> usize { 128 << 20 }
#[cfg(test)]
thread_local!(static LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(128 << 20) });
#[cfg(all(target_arch = "x86_64", test))]
fn packed_limit() -> usize { LIMIT.get() }
thread_local!(static BUF64: RefCell<(Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new())) };
              static BUF32: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) });
static SHB64: PerProcess<Mutex<(Vec<f64>, Vec<f64>)>> = PerProcess::new(); // shared packed (A, B), parallel path, grow-only
static SHB32: PerProcess<Mutex<(Vec<f32>, Vec<f32>)>> = PerProcess::new();
pub(crate) fn trim_local() -> usize {
    let mut b = 0;
    let _ = BUF64.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += (g.0.capacity() + g.1.capacity()) * 8; *g = (Vec::new(), Vec::new()); });
    let _ = BUF32.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += (g.0.capacity() + g.1.capacity()) * 4; *g = (Vec::new(), Vec::new()); });
    b
}
pub(crate) fn trim_shared() -> usize {
    let mut b = 0;
    { let mut g = SHB64.lock().unwrap_or_else(|e| e.into_inner()); b += (g.0.capacity() + g.1.capacity()) * 8; *g = (Vec::new(), Vec::new()); }
    { let mut g = SHB32.lock().unwrap_or_else(|e| e.into_inner()); b += (g.0.capacity() + g.1.capacity()) * 4; *g = (Vec::new(), Vec::new()); }
    b
}
/// C shared by the parallel workers as a raw pointer: they write disjoint tiles, so no `&mut` slices may overlap.
#[cfg(target_arch = "x86_64")]
struct CPtr<T>(*mut T);
// SAFETY: workers only write disjoint C tiles through the pointer, and the scope ends before `c` is used again.
#[cfg(target_arch = "x86_64")]
unsafe impl<T: Send> Send for CPtr<T> {}
// SAFETY: as for Send; no two workers ever touch the same element.
#[cfg(target_arch = "x86_64")]
unsafe impl<T: Send> Sync for CPtr<T> {}
#[cfg(target_arch = "x86_64")]
impl<T> CPtr<T> {
    /// # Safety: i must lie inside the validated C length ldc * (n - 1) + m.
    unsafe fn at(&self, i: usize) -> *mut T { unsafe { self.0.add(i) } } // SAFETY: the caller keeps i inside C, see above.
}
/// Runs f on `threads` scoped threads; the one spawn site (a persistent pool replaces it). Panics propagate at join.
#[cfg(target_arch = "x86_64")]
fn run(threads: usize, f: impl Fn() + Sync) {
    crate::pool::run(threads, &f);
}
/// [`pack_into`] a grow-only Vec; returns off: the rows.div_ceil(w) panels start at dst[off], 64-byte aligned.
#[cfg(target_arch = "x86_64")]
fn pack<T: Copy + From<i8> + 'static, const W: usize>(dst: &mut Vec<T>, src: &[T], rows: usize, kc: usize, rs: usize, cs: usize) -> usize {
    let len = rows.div_ceil(W) * W * kc; // grow-only: dst.len() >= whole panels for this block
    if dst.len() < len + 64 / size_of::<T>() { crate::extend(dst, len + 64 / size_of::<T>(), T::from(0)); }
    let off = dst.as_ptr().align_offset(64); // off < 64 / size_of::<T>()
    // Use the same groups of eight packed panels as a worker. A partial
    // last group still pads only the lanes beyond the live row count.
    for (q, piece) in dst[off..off + len].chunks_mut(8 * W * kc).enumerate() {
        let r = q * 8 * W;
        stream_pack::<T, W>(piece, &src[r*rs..], rows-r, kc, rs, cs);
    }
    off
}
/// Packs x(r, p) = src[r*rs + p*cs] (r < rows, p < kc) into the whole w-lane panels of dst, (r, p) at
/// [(r/w)*w*kc + w*p + r%w], pads 0.0.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "powerpc64", target_endian = "little", target_os = "linux"),
    all(target_arch = "riscv64", target_os = "linux"),
))]
fn pack_into<T: Copy + From<i8>>(dst: &mut [T], src: &[T], rows: usize, kc: usize, rs: usize, cs: usize, w: usize) {
    // Full panels, lanes contiguous: sweep each source column once, scattering w-wide runs into the panels (one stream).
    let full = if rs == 1 { (rows / w).min(dst.len() / (w * kc)) } else { 0 };
    for p in (0..kc).filter(|_| full > 0) {
        let col = &src[p * cs..p * cs + full * w];
        for q in 0..full { dst[q * w * kc + w * p..q * w * kc + w * p + w].copy_from_slice(&col[q * w..q * w + w]); }
    }
    for (q, panel) in dst.chunks_exact_mut(w * kc).enumerate().skip(full) {
        for p in 0..kc {
            for (l, x) in panel[w * p..w * p + w].iter_mut().enumerate() {
                *x = if q * w + l < rows { src[(q * w + l) * rs + p * cs] } else { T::from(0) };
            }
        }
    }
}
/// A column-major GEMM entry (the signature of [`gemm_f64`] / [`gemm_f32`]).
type GemmFn<T> = fn(bool, bool, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
/// Per-process backend: one whole monomorphized driver per type, so its kernels stay direct, compile-time-constant calls.
struct ArchOps { f64: GemmFn<f64>, f32: GemmFn<f32> }
#[cfg(target_arch = "x86_64")]
static AVX2_FMA: ArchOps = ArchOps { f64: avx2_f64, f32: avx2_f32 };
static REFERENCE: ArchOps = ArchOps {
    f64: |ta,tb,m,n,k,g,a,da,b,db,s,c,dc| portable(ta,tb,m,n,k,g,a,da,b,db,s,c,dc,f64::mul_add,|x| x),
    f32: |ta,tb,m,n,k,g,a,da,b,db,s,c,dc| portable(ta,tb,m,n,k,g,a,da,b,db,s,c,dc,f32::mul_add,|x| x as f32),
};
/// Reference arithmetic in 512-term panels. Repair individual results when
/// rounding each product separately risks overflow or loss of subnormals.
#[allow(clippy::too_many_arguments)]
fn portable<T>(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: T, a: &[T], lda: usize,
               b: &[T], ldb: usize, beta: T, c: &mut [T], ldc: usize, fma: fn(T,T,T)->T, cast: fn(f64)->T)
    where T: Copy + PartialEq + From<i8> + Into<f64> + core::ops::Add<Output = T> + core::ops::Mul<Output = T> {
    const KB: usize = 512;
    let (zero, one) = (T::from(0), T::from(1));
    if m == 0 || n == 0 || k == 0 || alpha == zero {
        return crate::reference::gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    let tiny = if std::mem::size_of::<T>() == 8 { f64::MIN_POSITIVE } else { f32::MIN_POSITIVE as f64 };
    let limit = KB as f64 * tiny;
    // Negate the complete dot so a zero Cholesky update gives -0.
    let flip = alpha == T::from(-1) && beta == zero;
    let g = if flip { one } else { alpha };
    // With all three nonzero factors in this range, even their smallest product
    // exceeds 512 * MIN_POSITIVE and the largest stays finite. Exact zeros
    // therefore need no replay, particularly on sparse inverse corrections.
    let bound = if tiny == f64::MIN_POSITIVE { 2f64.powi(320) } else { 2f64.powi(36) };
    let extreme = |x: T| x != zero && !(1./bound..=bound).contains(&x.into().abs());
    let (rows, cols) = if ta { (k,m) } else { (m,k) };
    let scan_b = !extreme(g) && !a.chunks(lda).take(cols).any(|col| col[..rows].iter().copied().any(extreme));
    let mut tmp = [zero; 128];
    for j in 0..n {
        let b = &b[if tb { j } else { j*ldb }..];
        let replay = !scan_b || (0..k).any(|q| extreme(b[if tb { q*ldb } else { q }]));
        for (r, ys) in c[j*ldc..][..m].chunks_mut(128).enumerate() {
            let a = &a[if ta { r*128*lda } else { r*128 }..];
            let term = |i: usize, q: usize| {
                let x = a[if ta { q+i*lda } else { i+q*lda }];
                let y = b[if tb { q*ldb } else { q }];
                let v = g*y;
                if g != one && (v == zero || !v.into().is_finite()) { (x*y,g) } else { (x,v) }
            };
            let (mut seed, mut lost) = ([zero;128], [false;128]);
            if beta != zero { for (t,&x) in seed.iter_mut().zip(ys.iter()) { *t = beta*x; } }
            let s = &mut tmp[..ys.len()];
            for p in (0..k).step_by(KB) {
                let w = KB.min(k-p);
                let aa = &a[if ta { p } else { p*lda }..];
                let bb = &b[if tb { p*ldb } else { p }..];
                // Only an unsplit reduction starts with beta*C. Longer ones add complete partials.
                let initial = if k<=KB { beta } else { zero };
                if initial != zero { s.copy_from_slice(ys); }
                crate::reference::gemm(ta,tb,s.len(),1,w,g,aa,lda,bb,ldb,initial,s,s.len());
                for (i,(x,&v)) in ys.iter_mut().zip(s.iter()).enumerate() {
                    let mut t = v;
                    if replay && (!v.into().is_finite() || v.into().abs() <= limit) {
                        let mut acc = if initial == zero { zero } else { seed[i] };
                        for q in p..p+w {
                            let (u,z) = term(i,q);
                            let h = u*z;
                            let small = h.into().abs() <= tiny && u != zero && z != zero;
                            lost[i] |= small;
                            // Include every term of a nonnegative panel in the replay range.
                            acc = if h.into().abs() <= limit || !h.into().is_finite() { fma(u,z,acc) } else { acc+h };
                        }
                        if acc.into().is_finite() { t = acc; }
                    }
                    *x = if k<=KB || (p==0 && beta==zero) { t } else if p==0 { seed[i]+t } else { *x+t };
                }
            }
            for (i,x) in ys.iter_mut().enumerate() {
                if lost[i] && (*x).into().abs() <= k as f64*tiny {
                    // Round tiny cancellations and cross-panel underflow once. Never regroup a
                    // normal-scale cancellation or change a single nonnegative panel of squares.
                    let terms = std::iter::once((seed[i],one)).chain((0..k).map(|p| term(i,p)));
                    let (mut pos,mut neg) = (false,false);
                    if terms.clone().all(|(u,v)| {
                        if u!=zero && v!=zero { if (u.into()<0.)==(v.into()<0.) { pos=true } else { neg=true } }
                        (u*v).into().abs() <= tiny
                    }) && (k>KB || pos && neg) { *x = cast(-crate::cholesky::inverse_dot(terms,one)); }
                }
                if flip { *x = T::from(-1) * *x; }
            }
        }
    }
}
#[cfg(any(
    all(target_arch = "x86_64", any(feature = "avx512", feature = "capi")),
    target_arch = "aarch64",
    all(target_arch = "powerpc64", target_endian = "little", target_os = "linux"),
    all(target_arch = "riscv64", target_os = "linux"),
))]
mod wide;

/// Select a supported GEMM backend once per process; RVV also checks each calling thread.
fn ops() -> &'static ArchOps {
    static OPS: AtomicPtr<ArchOps> = AtomicPtr::new(std::ptr::null_mut());
    // SAFETY: the pointer is null or comes from one of the static tables below.
    if let Some(known) = unsafe { OPS.load(Acquire).as_ref() } { return known }
    let choose = || -> &'static ArchOps {
        #[cfg(any(
            all(target_arch = "x86_64", any(feature = "avx512", feature = "capi")),
            target_arch = "aarch64",
            all(target_arch = "powerpc64", target_endian = "little", target_os = "linux"),
            all(target_arch = "riscv64", target_os = "linux"),
        ))]
        if wide::available() { return &wide::OPS }
        #[cfg(target_arch = "x86_64")]
        if crate::avx2_fma() { return &AVX2_FMA }
        &REFERENCE
    };
    let chosen = choose();
    OPS.store(chosen as *const _ as *mut _, Release);
    chosen
}
/// Demand-zero growth (`calloc`) so parallel workers first-touch packed panels onto their local NUMA node.
#[cfg(target_arch = "x86_64")]
fn numa_grow<T: Copy + From<i8>>(v: &mut Vec<T>, need: usize) -> bool {
    if v.len() >= need { return true }
    *v = Vec::new();
    crate::room::<T>(need) && { *v = vec![T::from(0); need]; true }
}
/// Column-major C <- alpha*op(A)*op(B) + beta*C. Arguments are already validated by lib.rs.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f64(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize,
                b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    (ops().f64)(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Single-precision [`gemm_f64`].
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize,
                b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize) {
    (ops().f32)(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// AVX2+FMA f64 backend: 8x6 packed, 8x4 direct (+prefetch), 8x6 direct. Only [`ops`] selects it, after detection.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn avx2_f64(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize,
            b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    gemm::<f64, 8, 6, 384>(f64::mul_add, (bismuth_ukr_f64_8x6, bismuth_ukr_f64_4x6, bismuth_ukr_f64_8x3), bismuth_ukr_f64_8x4_direct::<false>, bismuth_ukr_f64_8x4_direct::<true>, bismuth_ukr_f64_8x6_direct, &BUF64, &SHB64, None, None, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// AVX2+FMA f32 backend: 16x6 packed, 16x4 direct (+prefetch), 16x6 direct. Only [`ops`] selects it, after detection.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn avx2_f32(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize,
            b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize) {
    if !ta && !tb && (32..=256).contains(&m) && m % 32 == 0 && n >= 12 && n % 4 == 0
        && (1..=64).contains(&k) && alpha == 1. && beta == 1. {
        let full = n/6*6 - if n%6 == 2 { 6 } else { 0 };
        for j in (0..full).step_by(3) { for i in (0..m).step_by(32) {
            // SAFETY: this backend requires AVX2/FMA, i+32<=m, j+3<=n
            // and the caller checked all leading dimensions and lengths.
            unsafe { bismuth_ukr_f32_32x3_update(k,a[i..].as_ptr(),lda,b[j*ldb..].as_ptr(),ldb,
                                                  c[j*ldc+i..].as_mut_ptr(),ldc) }
        }}
        for j in (full..n).step_by(4) { for i in (0..m).step_by(16) {
            // SAFETY: the four- or eight-column remainder contains full 16 by 4
            // tiles, with the same validated strides and feature requirements.
            unsafe { bismuth_ukr_f32_16x4_direct::<false>(k,a[i..].as_ptr(),lda,b[j*ldb..].as_ptr(),ldb,
                                                           c[j*ldc+i..].as_mut_ptr(),ldc,alpha,beta) }
        }}
        return
    }
    gemm::<f32, 16, 6, 512>(f32::mul_add, (bismuth_ukr_f32_16x6, bismuth_ukr_f32_8x6, bismuth_ukr_f32_16x3), bismuth_ukr_f32_16x4_direct::<false>, bismuth_ukr_f32_16x4_direct::<true>, bismuth_ukr_f32_16x6_direct, &BUF32, &SHB32, None, None, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Update a short, unpacked product with four A loads and three B broadcasts.
/// # Safety
/// AVX2/FMA and live column-major A (32 by k), B (k by 3) and disjoint
/// readable and writable C (32 by 3) with the given strides.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f32_32x3_update(k: usize, a: *const f32, lda: usize, b: *const f32,
                                     ldb: usize, c: *mut f32, ldc: usize) {
    use core::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); 3]; 4];
    // SAFETY: i*8+7 < 32, p < k and j < 3, and C is disjoint from A and B.
    unsafe {
        for p in 0..k {
            let v: [_;3] = core::array::from_fn(|j| _mm256_broadcast_ss(&*b.add(j*ldb+p)));
            for (i,t) in acc.iter_mut().enumerate() {
                let x = _mm256_loadu_ps(a.add(p*lda+i*8));
                for j in 0..3 { t[j] = _mm256_fmadd_ps(x,v[j],t[j]); }
            }
        }
        for j in 0..3 { for i in 0..4 {
            let out = c.add(j*ldc+i*8);
            _mm256_storeu_ps(out,_mm256_add_ps(acc[i][j],_mm256_loadu_ps(out)));
        }}
    }
}
/// Column-major SYRK triangle `C <- alpha*op(A)*op(A)^T + beta*C` (op(A) = A^T when `tr`) on gemm's packed
/// path, only the `lower` / upper triangle read or written. Sizes validated by the caller. Returns false, touching
/// nothing, unless AVX2+FMA, a sufficiently large update and alpha != 0, k > 0 (that path is then certain).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
pub(crate) fn syrk_f64(lower: bool, tr: bool, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, beta: f64, c: &mut [f64], ldc: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if syrk_ok(n, k, alpha == 0.0, beta != 0.0) {
        gemm::<f64, 8, 6, 384>(f64::mul_add, (bismuth_ukr_f64_8x6, bismuth_ukr_f64_4x6, bismuth_ukr_f64_8x3), bismuth_ukr_f64_8x4_direct::<false>, bismuth_ukr_f64_8x4_direct::<true>, bismuth_ukr_f64_8x6_direct, &BUF64, &SHB64, Some(lower), None, tr, !tr, n, n, k, alpha, a, lda, a, lda, beta, c, ldc);
        return true;
    }
    false // Caller uses the recursive GEMM path when packing is unavailable.
}
/// Single-precision [`syrk_f64`].
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
pub(crate) fn syrk_f32(lower: bool, tr: bool, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, beta: f32, c: &mut [f32], ldc: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if syrk_ok(n, k, alpha == 0.0, beta != 0.0) {
        gemm::<f32, 16, 6, 512>(f32::mul_add, (bismuth_ukr_f32_16x6, bismuth_ukr_f32_8x6, bismuth_ukr_f32_16x3), bismuth_ukr_f32_16x4_direct::<false>, bismuth_ukr_f32_16x4_direct::<true>, bismuth_ukr_f32_16x6_direct, &BUF32, &SHB32, Some(lower), None, tr, !tr, n, n, k, alpha, a, lda, a, lda, beta, c, ldc);
        return true;
    }
    false
}
/// SYRK uses the packed path in both drivers because ta != tb.
#[cfg(target_arch = "x86_64")]
fn syrk_ok(n: usize, k: usize, alpha_zero: bool, update: bool) -> bool {
    !alpha_zero && k > 0 && ((n >= 256 && n.saturating_mul(n).saturating_mul(k) >= 1 << 24)
        || (update && n >= 192 && crate::pool::threads() == 1))
        && std::ptr::eq(ops(), &AVX2_FMA)
}
/// Full panels of contiguous rows. The last column needs no padding.
#[inline]
pub(crate) fn pack_columns<T: Copy, const W: usize>(dst: &mut [T], src: &[T], kc: usize, cs: usize) {
    let count = dst.len() / kc;
    let panels = dst.as_chunks_mut::<W>().0;
    if W != 6 && count == 8 * W {
        // Fixed group of eight disjoint panels. Visit each source column once.
        let mut chunks = panels.chunks_exact_mut(kc);
        let mut lanes: [&mut [[T; W]]; 8] = core::array::from_fn(|_| chunks.next().unwrap());
        for p in 0..kc {
            let col = src[p*cs..][..8*W].as_chunks::<W>().0;
            for (j, lane) in lanes.iter_mut().enumerate() { lane[p] = col[j] }
        }
        return;
    }
    for p in 0..kc {
        let col = src[p * cs..p * cs + count].as_chunks::<W>().0;
        for (panel, line) in panels.chunks_exact_mut(kc).zip(col) { panel[p] = *line; }
    }
}

/// AVX2 transpose packers for `cs == 1` full panels (`W = 16/8/6`).
/// # Safety: CPU has AVX2; `dst` has `W * kc` and `src` covers `W` rows of stride `rs` and length `kc`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_t_f32_16(dst: &mut [f32], src: &[f32], kc: usize, rs: usize) {
    use core::arch::x86_64::*;
    let (mut p, dp, sp) = (0, dst.as_mut_ptr(), src.as_ptr());
    while p + 8 <= kc {
        for h in 0..2 { unsafe { // SAFETY: (h*8+r)*rs + p + 8 <= 15*rs + kc; dp + (p+7)*16 + h*8 + 8 <= 16*kc.
            let mut v: [__m256; 8] = core::array::from_fn(|r| _mm256_loadu_ps(sp.add((h * 8 + r) * rs + p)));
            for i in [0, 2, 4, 6] { let (x, y) = (v[i], v[i + 1]); v[i] = _mm256_unpacklo_ps(x, y); v[i + 1] = _mm256_unpackhi_ps(x, y); }
            for i in [0, 4] {
                let (x, y, z, w) = (v[i], v[i + 1], v[i + 2], v[i + 3]);
                v[i] = _mm256_shuffle_ps::<0x44>(x, z); v[i + 1] = _mm256_shuffle_ps::<0xee>(x, z);
                v[i + 2] = _mm256_shuffle_ps::<0x44>(y, w); v[i + 3] = _mm256_shuffle_ps::<0xee>(y, w);
            }
            for j in 0..4 {
                _mm256_storeu_ps(dp.add((p + j) * 16 + h * 8), _mm256_permute2f128_ps::<0x20>(v[j], v[j + 4]));
                _mm256_storeu_ps(dp.add((p + j + 4) * 16 + h * 8), _mm256_permute2f128_ps::<0x31>(v[j], v[j + 4]));
            }
        } }
        p += 8;
    }
    for pp in p..kc { for l in 0..16 { dst[pp * 16 + l] = src[l * rs + pp]; } }
}
/// [`pack_t_f32_16`] for f64 and panels of `W` = 8 or 6.
/// # Safety
/// CPU has AVX2; `dst` has `W * kc` and `src` covers `W` rows of stride `rs` and length `kc`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_t_f64<const W: usize>(dst: &mut [f64], src: &[f64], kc: usize, rs: usize) {
    use core::arch::x86_64::*;
    let (mut p, dp, sp) = (0, dst.as_mut_ptr(), src.as_ptr());
    while p + 4 <= kc {
        unsafe { // SAFETY: (W-1)*rs + p + 4 <= src.len(); (p+3)*W + W <= dst.len().
            for h in 0..(W / 4) {
                let r: [__m256d; 4] = core::array::from_fn(|i| _mm256_loadu_pd(sp.add((h * 4 + i) * rs + p)));
                let (t0, t1, t2, t3) = (_mm256_unpacklo_pd(r[0], r[1]), _mm256_unpackhi_pd(r[0], r[1]), _mm256_unpacklo_pd(r[2], r[3]), _mm256_unpackhi_pd(r[2], r[3]));
                for (k, cv) in IntoIterator::into_iter([_mm256_permute2f128_pd::<0x20>(t0, t2), _mm256_permute2f128_pd::<0x20>(t1, t3), _mm256_permute2f128_pd::<0x31>(t0, t2), _mm256_permute2f128_pd::<0x31>(t1, t3)]).enumerate() {
                    _mm256_storeu_pd(dp.add((p + k) * W + h * 4), cv);
                }
            }
            if W == 6 {
                let (r4, r5) = (_mm256_loadu_pd(sp.add(4 * rs + p)), _mm256_loadu_pd(sp.add(5 * rs + p)));
                let (u0, u1) = (_mm256_unpacklo_pd(r4, r5), _mm256_unpackhi_pd(r4, r5));
                for (k, pv) in IntoIterator::into_iter([_mm256_castpd256_pd128(u0), _mm256_castpd256_pd128(u1), _mm256_extractf128_pd::<1>(u0), _mm256_extractf128_pd::<1>(u1)]).enumerate() {
                    _mm_storeu_pd(dp.add((p + k) * 6 + 4), pv);
                }
            }
        }
        p += 4;
    }
    for pp in p..kc { for l in 0..W { dst[pp * W + l] = src[l * rs + pp]; } }
}
/// [`pack_t_f32_16`] for panels of 6.
/// # Safety
/// CPU has AVX2; `dst` has `6 * kc` and `src` covers 6 rows of stride `rs` and length `kc`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_t_f32_6(dst: &mut [f32], src: &[f32], kc: usize, rs: usize) {
    use core::arch::x86_64::*;
    let (mut p, dp, sp) = (0, dst.as_mut_ptr(), src.as_ptr());
    while p + 4 <= kc {
        unsafe { // SAFETY: 5*rs + p + 4 <= src.len(); (p+3)*6 + 6 <= dst.len().
            let r: [__m128; 4] = core::array::from_fn(|i| _mm_loadu_ps(sp.add(i * rs + p)));
            let (t0, t1, t2, t3) = (_mm_unpacklo_ps(r[0], r[1]), _mm_unpackhi_ps(r[0], r[1]), _mm_unpacklo_ps(r[2], r[3]), _mm_unpackhi_ps(r[2], r[3]));
            for (k, cv) in IntoIterator::into_iter([_mm_movelh_ps(t0, t2), _mm_movehl_ps(t2, t0), _mm_movelh_ps(t1, t3), _mm_movehl_ps(t3, t1)]).enumerate() {
                _mm_storeu_ps(dp.add((p + k) * 6), cv);
                *dp.add((p + k) * 6 + 4) = *sp.add(4 * rs + p + k);
                *dp.add((p + k) * 6 + 5) = *sp.add(5 * rs + p + k);
            }
        }
        p += 4;
    }
    for pp in p..kc { for l in 0..6 { dst[pp * 6 + l] = src[l * rs + pp]; } }
}

/// Pack full panels in groups. When K is contiguous in the source,
/// interleave the lanes in destination order, including in a short last
/// group. The final partial panel still needs padding.
#[cfg(target_arch = "x86_64")]
fn stream_pack<T: Copy + From<i8> + 'static, const W: usize>(dst: &mut [T], src: &[T], rows: usize, kc: usize, rs: usize, cs: usize) {
    let count = dst.len() / kc;
    if count <= rows && rs == 1 {
        pack_columns::<T, W>(dst, src, kc, cs);
    } else if cs == 1 {
        let full = count.min(rows) / W * W;
        let (body, tail) = dst.split_at_mut(full * kc);
        let (f32_t, f64_t) = (core::any::TypeId::of::<T>() == core::any::TypeId::of::<f32>(), core::any::TypeId::of::<T>() == core::any::TypeId::of::<f64>());
        for (q, panel) in body.chunks_exact_mut(W * kc).enumerate() {
            let sub = &src[q * W * rs..];
            if f32_t && (W == 16 && kc >= 8 || W == 6 && kc >= 4) {
                // SAFETY: T is f32. stream_pack is only called from AVX2+FMA backends; panel holds W * kc numbers and sub covers
                // W rows of stride rs and length kc.
                unsafe {
                    let (d, s) = (core::slice::from_raw_parts_mut(panel.as_mut_ptr() as *mut f32, panel.len()), core::slice::from_raw_parts(sub.as_ptr() as *const f32, sub.len()));
                    if W == 16 { pack_t_f32_16(d, s, kc, rs) } else { pack_t_f32_6(d, s, kc, rs) }
                }; continue;
            }
            if f64_t && (W == 8 || W == 6) && kc >= 4 {
                // SAFETY: T is f64, and the rest as above.
                unsafe {
                    let (d, s) = (core::slice::from_raw_parts_mut(panel.as_mut_ptr() as *mut f64, panel.len()), core::slice::from_raw_parts(sub.as_ptr() as *const f64, sub.len()));
                    pack_t_f64::<W>(d, s, kc, rs);
                }; continue;
            }
            let lanes: [&[T]; W] = core::array::from_fn(|l| &sub[l * rs..][..kc]);
            for (p, row) in panel.as_chunks_mut::<W>().0.iter_mut().enumerate() { *row = core::array::from_fn(|l| lanes[l][p]); }
        }
        if !tail.is_empty() {
            pack_into(tail, &src[full * rs..], rows - full, kc, rs, cs, W);
        }
    } else {
        pack_into(dst, src, rows, kc, rs, cs, W);
    }
}
/// Skip only structurally zero terms of the indicated triangular operand.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq)]
enum Cut { Lower(bool), UpperRight }

/// The driver. `fma` is the type's fused multiply-add function item.
/// `ukr` must be a `bismuth_ukr_*` kernel for an MR x NR tile of T (its `# Safety` contract); MR * NR <= 96.
/// `dir` / `dirp` / `dir6` must be the direct NN kernel for an MR x 4 tile of T without / with the next-strip prefetch / MR x 6.
/// KC caps the k-block (f64 384, f32 512: panels fit L1d). Caller: an AVX2+FMA backend, so AVX2 and FMA are detected.
/// `cut`: a triangular inverse update with a lower left (true) or right (false) factor.
/// `tri` = Some(lower): only that triangle of the m x m C is read or written.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn gemm<T, const MR: usize, const NR: usize, const KC: usize>(fma: impl Fn(T, T, T) -> T + Copy + Sync, ukr: (Ukr<T>, Ukr<T>, Ukr<T>),
        dir: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        dirp: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        dir6: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        buf: &'static std::thread::LocalKey<RefCell<(Vec<T>, Vec<T>)>>, shb: &'static PerProcess<Mutex<(Vec<T>, Vec<T>)>>, tri: Option<bool>, cut: Option<bool>, ta: bool, tb: bool, m: usize, n: usize, k: usize,
        alpha: T, a: &[T], lda: usize, b: &[T], ldb: usize, beta: T, c: &mut [T], ldc: usize)
    where T: Copy + PartialEq + From<i8> + core::ops::Add<Output = T> + core::ops::Mul<Output = T> + Send + Sync + 'static {
    // Tall dense NN products whose two packed A panels (all rows) far exceed cache: hand drive successive
    // row groups of 4 * 48 rows per worker, so the active packed storage stays bounded. Each C element keeps
    // its k-blocks (kb depends only on k) and kernel order; B, alpha and beta are unchanged.
    if (512..=2048).contains(&n) && (768..=2048).contains(&k) && m >= 16 * n.max(k)
        && tri.is_none() && cut.is_none() && !ta && !tb && alpha != T::from(0) {
        let t = crate::pool::threads();
        let kb = k.div_ceil(k.div_ceil(KC));
        let bytes = m.saturating_mul(kb).saturating_mul(2 * size_of::<T>());
        if (16..=32).contains(&t) && bytes >= 192 << 20 {
            let group = 4 * 48 * t;
            for i in (0..m).step_by(group) {
                drive::<T,MR,NR,KC>(fma, ukr, dir, dirp, dir6, buf, shb, None, None,
                    false, false, group.min(m - i), n, k, alpha, &a[i..], lda, b, ldb, beta, &mut c[i..], ldc);
            }
            return;
        }
    }
    drive::<T,MR,NR,KC>(fma, ukr, dir, dirp, dir6, buf, shb, tri, cut.map(Cut::Lower),
        ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn drive<T, const MR: usize, const NR: usize, const KC: usize>(fma: impl Fn(T, T, T) -> T + Copy + Sync, ukr: (Ukr<T>, Ukr<T>, Ukr<T>),
        dir: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        dirp: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        dir6: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        buf: &'static std::thread::LocalKey<RefCell<(Vec<T>, Vec<T>)>>, shb: &'static PerProcess<Mutex<(Vec<T>, Vec<T>)>>, tri: Option<bool>, cut: Option<Cut>, ta: bool, tb: bool, m: usize, n: usize, k: usize,
        alpha: T, a: &[T], lda: usize, b: &[T], ldb: usize, beta: T, c: &mut [T], ldc: usize)
    where T: Copy + PartialEq + From<i8> + core::ops::Add<Output = T> + core::ops::Mul<Output = T> + Send + Sync + 'static {
    let (zero, one) = (T::from(0), T::from(1));
    assert!(MR * NR <= 96, "edge tile t holds 96 values");
    if m == 0 || n == 0 || k == 0 || alpha == zero {
        return crate::reference::gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    if !ta && n == 1 { // matrix-vector: R-row strips of contiguous A columns, no packing or padded tiles
        const R: usize = 128;
        // The packed path's balanced k-blocks; each partial uses the same writeback as a packed tile.
        let kb = k.div_ceil(k.div_ceil(KC));
        let gemv = |i0: usize, cc: &mut [T]| {
            let mut part = [zero; R]; // caller-owned accumulators: the kernel streams them, no heap
            for p0 in (0..k).step_by(kb) {
                let s = &mut part[..cc.len()];
                s.fill(zero); // here, not in the kernel: a call there would keep 7 values in callee-saved registers (rbp too)
                // SAFETY: gemm's caller is an AVX2+FMA backend, so both features are detected (the kernel only indexes slices).
                unsafe { bismuth_ukr_gemv(fma, &a[i0 + p0 * lda..], lda, &b[if tb { p0 * ldb } else { p0 }..], if tb { ldb } else { 1 }, kb.min(k - p0), s) }
                let bt = if p0 == 0 { beta } else { one };
                for (x, &s) in cc.iter_mut().zip(&*s) {
                    *x = if bt == zero { alpha*s } else if alpha == one || alpha == T::from(-1) {
                        alpha*s + bt* *x
                    } else { fma(alpha, s, bt* *x) };
                }
            }
        };
        if m.saturating_mul(k) >= 1 << 20 && m >= 4 * R && crate::pool::threads() > 1 {
            // Disjoint R-row chunks of C handed out under a lock that is released before the chunk is computed.
            let chunks = Mutex::new(c[..m].chunks_mut(R).enumerate());
            run(crate::pool::threads(), || while let Some((i, cc)) = { let x = chunks.lock().unwrap_or_else(|e| e.into_inner()).next(); x } { gemv(i * R, cc) });
        } else {
            for (i, cc) in c[..m].chunks_mut(R).enumerate() { gemv(i * R, cc) }
        }
        return;
    }
    let work = m.saturating_mul(n).saturating_mul(k);
    let units = (alpha == one || alpha == T::from(-1)) && (beta == zero || beta == one || beta == T::from(-1));
    // A short reduction can still produce a large output. Pack these NN
    // products to reuse B across rows and share tiles between workers.
    // Keep four-wide tails on their original path unless both scales are exact.
    let short = !ta && !tb && tri.is_none() && cut.is_none() && k <= 128 &&
        m % MR == 0 && n % 4 == 0 && m.min(n) >= 128 && work >= 1 << 24 &&
        (n % NR == 0 || units);
    // Small or skinny-N NN: no packing (packing A costs about as much as using it when n is small).
    // 128 < k <= 1024 only when the call would not take the parallel path (same threshold as `threads` below); the cap
    // bounds the (k/64)-step rounding of 64-wide partials into C to ~31% (f32) / ~6% (f64) of the correctness tolerance.
    if !short && !ta && !tb && m % MR == 0 && n % 4 == 0
        && (k <= 128 || (n <= 32 && k <= 1024 && (m.saturating_mul(n).saturating_mul(k) < 1 << 24 || crate::pool::threads() <= 1))) {
        // Tall narrow products have independent row strips. Gather a private
        // output tile so shared columns need no aliasing pointer arithmetic.
        // Require at least n rows per strip, preserving the 64-term chunks.
        if n <= 32 && m >= 32*MR && k > 64 {
            let workers = crate::pool::threads().min(8).min(work >> 18);
            if workers > 1 {
                let goal = m / (2 * workers);
                let step = (64..=256).step_by(32).filter(|&s| m % s == 0 || m % s >= n)
                    .min_by_key(|s| s.abs_diff(goal));
                if let Some(step) = step {
                    let strips = Mutex::new(c.chunks_mut(ldc).take(n)
                        .map(|col| col[..m].chunks_mut(step).enumerate()).collect::<Vec<_>>());
                    return run(workers, || {
                        let mut out = vec![zero; n*step];
                        let mut cols = Vec::with_capacity(n);
                        loop {
                            cols.extend(strips.lock().unwrap().iter_mut().filter_map(Iterator::next));
                            let Some(&(q, ref first)) = cols.first() else { break };
                            let rows = first.len();
                            if beta != zero {
                                for (y, (_, x)) in out.chunks_mut(step).zip(&cols) { y[..rows].copy_from_slice(x); }
                            }
                            // A nested pool job runs on one worker, including when
                            // this caller alone drains a contended pool.
                            drive::<T,MR,NR,KC>(fma,ukr,dir,dirp,dir6,buf,shb,None,None,false,false,
                                rows,n,k,alpha,&a[q*step..],lda,b,ldb,beta,&mut out,step);
                            for ((_, x), y) in cols.drain(..).zip(out.chunks(step)) { x.copy_from_slice(&y[..rows]); }
                        }
                    });
                }
            }
        }
        if lda % (64 / size_of::<T>()) == 0 && m >= 32 * MR && n <= m && (k > 64 || m > 256) && a.as_ptr() as usize % 64 != 0 { // A misaligned, same in every column
            return direct_aligned::<T, MR>(dir, dirp, dir6, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
        // Column groups wd(jr) of width 6 (dir6), else 4; n % 4 == 0 ends exactly (16 = 6+6+4, 64 = 10x6 + 4).
        let wd = |jr: usize| if n - jr >= 10 || n - jr == 6 { 6 } else { 4 }; // jr <= n
        let cols = || core::iter::successors(Some(0), move |&jr| Some(jr + wd(jr))).take_while(move |&jr| jr < n);
        let mut tile = |ir: usize, jr: usize, p0: usize, kk: usize, bt: T, pf: bool| {
            let f = if wd(jr) == 6 { dir6 } else if pf { dirp } else { dir };
            // SAFETY: AVX2+FMA detected; ir + MR <= m, jr + wd(jr) <= n, p0 + kk <= k, and lib.rs validated
            // (k-1)*lda + m <= a.len(), (n-1)*ldb + k <= b.len(), (n-1)*ldc + m <= c.len(), so every address dir reads
            // or writes (rows ir.., columns p0..p0+kk of A; rows p0..p0+kk of B) is inside a, b and c (dirp only prefetches more).
            unsafe { f(kk, a[ir + p0 * lda..].as_ptr(), lda, b[p0 + jr * ldb..].as_ptr(), ldb, c[ir + jr * ldc..].as_mut_ptr(), ldc, alpha, bt) }
        };
        if n <= m && (k > 64 || m > 256) { // k-chunks of 64; in a chunk the strips run back to back, each MR x 64 A chunk reused across jr (L1)
            // and the next strip's chunk prefetched just before use (p0 outermost keeps prefetch distance and TLB set small)
            for p0 in (0..k).step_by(64) {
                let (kk, bb) = (64.min(k - p0), if p0 == 0 { beta } else { one });
                for ir in (0..m).step_by(MR) { for jr in cols() { tile(ir, jr, p0, kk, bb, ir + MR < m && kk >= 64) } }
            }
        } else { // B strip reused; small square shapes with short k run faster this way (tall or long-k keep strips outer)
            for jr in cols() { for ir in (0..m).step_by(MR) { tile(ir, jr, 0, k, beta, false) } }
        }
        return;
    }
    let ((rsa, csa), (rsb, csb)) = (if ta { (lda, 1) } else { (1, lda) }, if tb { (ldb, 1) } else { (1, ldb) });
    let kb = k.div_ceil(k.div_ceil(KC));
    let mc_cap = ((768 << 10) / (kb * size_of::<T>())).clamp(MC, 512) / MR * MR;
    let mb = m.div_ceil(m.div_ceil(mc_cap)).next_multiple_of(MR); // even blocks; L2-sized per precision
    // Match the direct reduction's 64-term partials, including its short tail.
    let kb = if short && n <= m { kb.min(64) } else { kb };
    static ACTIVE: PerProcess<AtomicUsize> = PerProcess::new();
    struct Active(bool); impl Drop for Active { fn drop(&mut self) { if self.0 { ACTIVE.fetch_sub(1, Relaxed); } } }
    let par_ok = crate::pool::threads() > 1 && work >= 1 << 18 && m * n >= 2 * MR * NR;
    // Split a product whose packed operands would be too large, on whole tiles.
    let packed = m.next_multiple_of(MR).saturating_add(n.next_multiple_of(NR)).saturating_mul(2 * kb * size_of::<T>());
    if par_ok && cut.is_none() && packed.saturating_add(256) > packed_limit() {
        let mut part = |tri, i: usize, j: usize, m, n| drive::<T, MR, NR, KC>(fma, ukr, dir, dirp, dir6, buf, shb, tri, None, ta, tb,
            m, n, k, alpha, &a[i * rsa..], lda, &b[j * csb..], ldb, beta, &mut c[i + j * ldc..], ldc);
        let half = (m.max(n) / 2).next_multiple_of(48);
        match tri {
            None if m >= n => { part(None, 0, 0, half, n); part(None, half, 0, m - half, n) }
            None => { part(None, 0, 0, m, half); part(None, 0, half, m, n - half) }
            Some(lower) => {
                part(tri, 0, 0, half, half);
                if lower { part(None, half, 0, n - half, half) } else { part(None, 0, half, half, n - half) }
                part(tri, half, half, n - half, n - half);
            }
        }
        return;
    }
    let (_act, contended) = (Active(par_ok), par_ok && ACTIVE.fetch_add(1, Relaxed) > 0);
    // One-barrier lock-free column strips when A fits in private L2 (<= 160 KiB): pack A once per worker, claim strips atomically.
    if par_ok && !contended && tri.is_none() && cut.is_none() && k <= kb && work < 1 << 23
        && m * k * size_of::<T>() <= 160 << 10 && n >= 2 * NR {
        let t = crate::pool::threads().min(n.div_ceil(NR)).min((work >> 15).max(1));
        if t > 1 && n.div_ceil(NR) >= t {
            let step = (n.div_ceil(2 * t).max(1)).next_multiple_of(NR);
            let (chunks, next, cp) = (n.div_ceil(step), AtomicUsize::new(0), CPtr(c.as_mut_ptr()));
            return run(t, || crate::pool::with_scratch(buf, |(pa, pb)| {
                let oa = pack::<T, MR>(pa, a, m, k, rsa, csa);
                loop {
                    let q = next.fetch_add(1, Relaxed); if q >= chunks { break }
                    let (j, nc) = (q * step, step.min(n - q * step));
                    let ob = pack::<T, NR>(pb, &b[j * csb..], nc, k, csb, rsb);
                    for (jr, ir) in (0..nc).step_by(NR).flat_map(|jr| (0..m).step_by(MR).map(move |ir| (jr, ir))) {
                        let (mr, nr, c0) = (MR.min(m - ir), NR.min(nc - jr), (j + jr) * ldc + ir);
                        let (ap, bp) = (pa[oa + ir * k..].as_ptr(), pb[ob + jr * k..].as_ptr());
                        // SAFETY: AVX2+FMA; pa/pb hold packed MR*k/NR*k; worker owns disjoint columns j..j+nc.
                        unsafe {
                            if mr == MR && nr == NR { (ukr.0)(k, ap, bp, cp.at(c0), ldc, alpha, beta); }
                            else { ukr_edge::<T, MR, NR>(ukr, k, ap, bp, cp.at(c0), ldc, alpha, beta, mr, nr); }
                        }
                    }
                }
            }));
        }
    }
    let threads = if par_ok { crate::pool::threads().min((work >> 16).max(1)) } else { 1 };
    let threads = if tri.is_none() && work < 1 << 26 && (contended || ACTIVE.load(Relaxed) > 1) { threads.min((work >> 21).max(1)) } else { threads };
    static CONFLICTS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
    let conflicts = &CONFLICTS[usize::from(size_of::<T>() == 8)];
    let probe = (contended || ACTIVE.load(Relaxed) > 1) && work < 1 << 25 && tri.is_none();
    let dispatch = crate::pool::Dispatch::current();
    // A foreign scheduler may re-enter Bismuth while jobs are pending.
    // Its packing panels cannot be borrowed under the native cache lock.
    let custom = threads > 1 && dispatch.custom();
    let mut guard = if threads <= 1 || custom { None } else if work < 1 << 26 && tri.is_none() {
        match shb.try_lock() {
            Ok(g) => Some(g), Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => { conflicts.fetch_add(1, Relaxed); None }
        }
    } else { Some(shb.lock().unwrap_or_else(|e| e.into_inner())) };
    // When the columns of B form a handful of contiguous streams, keep the
    // normal K partition and pack only A. All tiles are full for these dimensions.
    // Four-wide endings fuse beta*C rather than alpha*sum. Use them only
    // when both multiplications are exact, including on later K blocks.
    if guard.is_none() && !custom && tri.is_none() && cut.is_none() && !ta && !tb && m % MR == 0 && (n % NR == 0 || (n % 4 == 0 && units))
        && m <= 2 * MC && k > 128 {
        // The shared panels are busy. Limit fresh per-caller scratch to one A panel.
        // Keep at most half the P-core L2 occupied by A. If the panel fits,
        // stream through source B and output C just once for this K block.
        let mb = if threads > 1 { MR } else if m * kb * size_of::<T>() <= 1 << 20 { m } else { mb };
        return crate::pool::with_scratch(buf, |(pa, _)| {
            for pc in (0..k).step_by(kb) {
                let (kc, bt) = (kb.min(k - pc), if pc == 0 { beta } else { one });
                for ic in (0..m).step_by(mb) {
                    let mc = mb.min(m - ic);
                    // Full MR runs, so the parallel packer's constant-width copy also works here.
                    if pa.len() < mc * kc + MR { crate::extend(pa, mc * kc + MR, zero); }
                    let oa = pa.as_ptr().align_offset(64);
                    stream_pack::<T, MR>(&mut pa[oa..oa+mc*kc], &a[ic + pc * lda..], mc, kc, 1, lda);
                    let mut j = 0;
                    while j < n {
                        let six = n - j >= 10 || n - j == 6;
                        let kernel = if six { dir6 } else { dir };
                        for i in (0..mc).step_by(MR) {
                            use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                            // SAFETY: AVX2 backend, both addresses belong to the full output tile.
                            for col in j..j + if six { 6 } else { 4 } {
                                let row = &c[ic+i+col*ldc..][..MR];
                                unsafe {
                                    _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().cast());
                                    _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().add(MR-1).cast());
                                }
                            }
                            // SAFETY: AVX2/FMA, MR packed A rows at stride MR, kc contiguous B
                            // entries in each full column, full MR x (4 or 6) C tile.
                            unsafe { kernel(kc, pa[oa+i*kc..].as_ptr(), MR, b[pc+j*ldb..].as_ptr(), ldb,
                                            c[ic+i+j*ldc..].as_mut_ptr(), ldc, alpha, bt) }
                        }
                        j += if six { 6 } else { 4 };
                    }
                }
            }
        });
    }
    // Stage partial tiles across the K blocks. The right edge owns the corner,
    // the bottom owns the remaining partial row, and a full column panel can
    // touch at most two diagonal tiles since MR >= NR. Bound extra storage.
    let right = if n % NR == 0 { 0 } else { m.div_ceil(MR) };
    let bottom = if m % MR == 0 { 0 } else { n / NR };
    let fringe = right + bottom + if tri.is_some() { 2 * (n / NR) } else { 0 };
    let (mp, np, al) = (m.div_ceil(MR), n.div_ceil(NR), 64 / size_of::<T>());
    // Two buffer sets per Vec (set 1 starts sa / sb after set 0, both 64-byte aligned): block r is packed into set r % 2.
    let (sa, sb, blocks) = ((mp * MR * kb).next_multiple_of(al), (np * NR * kb).next_multiple_of(al), k.div_ceil(kb));
    let (mut local, mut tiles) = ((Vec::new(), Vec::new()), Vec::<Mutex<[T;96]>>::new());
    let shared = (guard.is_some() || custom) && fringe <= (8 << 20) / size_of::<Mutex<[T;96]>>() && {
        let (va, vb) = guard.as_deref_mut().unwrap_or(&mut local);
        let fits = numa_grow(va, 2 * sa + al) && numa_grow(vb, 2 * sb + al) && tiles.try_reserve_exact(fringe).is_ok();
        if !fits { (*va, *vb) = (Vec::new(), Vec::new()); } // the serial path below needs little, but not nothing
        fits
    };
    if shared {
        let seen = if probe { conflicts.load(Relaxed) } else { 0 };
        // Per k block: pack A (m x kc, MR-row panels) and B (kc x n, NR-column panels) once, shared by all participants,
        // then compute mt x nt tiles of C (48x48 on large matrices; halved to MR/NR multiples to feed all workers on smaller shapes).
        let (mut mt, mut nt) = (48usize, 48usize);
        while mt > MR && m.div_ceil(mt) * n.div_ceil(nt) < 3 * threads { mt = (mt / 2).max(MR) / MR * MR; }
        while nt > NR && m.div_ceil(mt) * n.div_ceil(nt) < 3 * threads { nt = (nt / 2).max(NR) / NR * NR; }
        assert!(mt % MR == 0 && nt % NR == 0, "tiles hold whole micro-tiles except at the m/n edges");
        let (va, vb) = guard.as_deref_mut().unwrap_or(&mut local);
        assert!(MR >= NR);
        let edge = |i: usize, j: usize| {
            if j + NR > n { Some(i / MR) }
            else if i + MR > m { Some(right + j / NR) }
            else if tri.is_some() && i + MR > j && j + NR > i {
                Some(right + bottom + 2 * (j / NR) + (i / MR - j / MR))
            } else { None }
        };
        tiles.extend((0..fringe).map(|_| Mutex::new([zero;96])));
        let transfer = |c: &mut [T], tiles: &mut [Mutex<[T;96]>], load: bool| {
            for (p, slot) in tiles.iter_mut().enumerate() {
                let (i,j) = if p < right { (p*MR, n/NR*NR) }
                    else if p < right + bottom { (m/MR*MR, (p-right)*NR) }
                    else {
                        let q = p-right-bottom;
                        let j = q/2*NR;
                        ((j/MR + q%2)*MR, j)
                    };
                // The second diagonal slot may be unused or part of the bottom edge.
                if i >= m || edge(i,j) != Some(p) { continue }
                let t = slot.get_mut().unwrap();
                for col in j..n.min(j+NR) { for row in i..m.min(i+MR) {
                    if tri.is_some_and(|lo| if lo { row < col } else { row > col }) { continue }
                    let (x,y) = (&mut c[col*ldc+row], &mut t[(col-j)*MR + row-i]);
                    if load { *y = *x } else { *x = *y }
                }}
            }
        };
        if beta != zero { transfer(c, &mut tiles, true); }
        let (oa, ob, (tm, tn), cp) = (va.as_ptr().align_offset(64), vb.as_ptr().align_offset(64), (m.div_ceil(mt), n.div_ceil(nt)), CPtr(c.as_mut_ptr()));
        // A private queue per row band keeps packed A panels in a worker's L2. Any
        // participant can steal at tile granularity, including the caller running alone.
        #[repr(align(64))]
        struct Band { next: AtomicUsize, top: usize, rows: usize, packs: usize, total: usize, phase: usize }
        let gram = tri.is_some() && cut.is_some();
        let count = tm.min(threads);
        let (height, extra) = (tm / count, tm % count);
        let mut bands: Vec<_> = (0..count).map(|i| Band {
            next: AtomicUsize::new(0), top: i * height + i.min(extra),
            rows: height + usize::from(i < extra), packs: 0, total: 0, phase: 0,
        }).collect();
        // Step s computes the tiles of block s - 1 (none at s = 0) and packs block s (none at s = blocks), in one run.
        let pg = (mp + np).div_ceil(2 * threads).clamp(1, 8);
        for s in 0..=blocks {
            let (a0, a1) = va[oa..oa + 2 * sa].split_at_mut(sa);
            let (b0, b1) = vb[ob..ob + 2 * sb].split_at_mut(sb);
            let ((wa, ra), (wb, rb)) = if s % 2 == 0 { ((a0, a1), (b0, b1)) } else { ((a1, a0), (b1, b0)) };
            // Pack items: groups of pg micro-panels of block s (A, then B); chunks_mut pieces are disjoint `&mut`.
            let (pw, kw) = (s * kb, if s < blocks { kb.min(k - s * kb) } else { 0 });
            let pieces = wa[..mp * MR * kw].chunks_mut(pg * MR * kw.max(1)).enumerate().map(|(i, p)| (true, pg * MR * i, p))
                .chain(wb[..np * NR * kw].chunks_mut(pg * NR * kw.max(1)).enumerate().map(|(i, p)| (false, pg * NR * i, p)));
            let (pn, pieces) = (if kw == 0 { 0 } else { mp.div_ceil(pg) + np.div_ceil(pg) }, Mutex::new(pieces));
            // Ordering: the tiles read set (s - 1) % 2, completely packed by run s - 1 (a run's end is a barrier: every
            // participant's writes happen-before it returns). The pack items write set s % 2, which nobody reads in this
            // run: its last readers were the tiles of block s - 2, finished when run s - 1 returned.
            let pc = s.saturating_sub(1) * kb;
            let (kc, beta_p) = (kb.min(k - pc), if s == 1 { beta } else { one });
            let (pa, pb) = (&ra[..mp * MR * kc], &rb[..np * NR * kc]);
            // Each band interleaves its share of pack items with its own column sweep.
            // Pack counts sum to pn, independently of who finishes each task.
            for (i, band) in bands.iter_mut().enumerate() {
                *band.next.get_mut() = 0;
                band.packs = pn / count + usize::from(i < pn % count);
                band.total = band.packs + if s == 0 { 0 } else { band.rows * tn };
                // Stagger the short bursts of pack traffic across bands. phase < total
                // for every nonempty band, so the final pack count stays unchanged.
                let bin = band.total / count;
                band.phase = i * bin + bin / 2;
            }
            let drain = |band: &Band| loop {
                let (u, pn, nu) = (band.next.fetch_add(1, Relaxed), band.packs, band.total);
                if u >= nu { break; }
                // Widen before multiplying. The next pack starts when the remainder carries.
                let t = u as u128 * pn as u128 + band.phase as u128;
                let pk = (t / nu as u128) as usize;
                if t % nu as u128 >= (nu - pn) as u128 {
                    let (is_a, r, piece) = { let x = pieces.lock().unwrap().next(); x }.expect("exactly pn pack items");
                    // For a Gram product neither input panel contributes until its
                    // first possible nonzero row. Do not pack wholly absent chunks.
                    if gram && r >= pw + kw { continue }
                    if is_a { stream_pack::<T, MR>(piece, &a[r * rsa + pw * csa..], m - r, kw, rsa, csa) }
                    else { stream_pack::<T, NR>(piece, &b[pw * rsb + r * csb..], n - r, kw, csb, rsb) }
                    continue;
                }
                let u = u - pk;
                let (ic, jc) = ((band.top + u % band.rows) * mt, u / band.rows * nt);
                if gram && ic.max(jc) >= pc + kc { continue }
                if cut == Some(Cut::UpperRight) && jc + nt <= pc { continue }
                if tri.is_some_and(|lo| if lo { ic + mt <= jc } else { ic >= jc + nt }) { continue; } // tile outside triangle
                for (jr, ir) in (jc..n.min(jc + nt)).step_by(NR).flat_map(|jr| (ic..m.min(ic + mt)).step_by(MR).map(move |ir| (jr, ir))) {
                    let (mr, nr, c0) = (MR.min(m - ir), NR.min(n - jr), jr * ldc + ir); // MT % MR == 0: m is the only edge
                    // Omit only a known zero prefix or suffix of the triangular factor.
                    // A right factor can skip an initial panel because its destination starts at zero.
                    // W^T W uses both masks. The two operands are zero up to the
                    // later of the two panel starts. The first write, in the block
                    // of K where the tile starts, is the one that applies beta.
                    let lead = if gram { ir.max(jr) } else if cut == Some(Cut::Lower(false)) { jr } else { 0 };
                    let start = lead.saturating_sub(pc).min(kc);
                    let beta_p = if (gram || cut == Some(Cut::Lower(false))) && pc <= lead { beta } else { beta_p };
                    let end = match cut {
                        Some(Cut::UpperRight) => (jr+nr).saturating_sub(pc).min(kc),
                        Some(Cut::Lower(true)) if !gram => (ir+mr).saturating_sub(pc).min(kc),
                        _ => kc,
                    };
                    if end == start { continue }
                    let (ap,bp) = (pa[ir*kc+start*MR..ir*kc+end*MR].as_ptr(),
                                   pb[jr*kc+start*NR..jr*kc+end*NR].as_ptr());
                    let kc = end-start;
                    // act(i, j): C(ir+i, jr+j) is written; i - j is extreme at the corners (mr-1, 0) and (0, nr-1).
                    let act = |i: usize, j: usize| tri.is_none_or(|lo| if lo { ir + i >= jr + j } else { ir + i <= jr + j });
                    let (lc, uc) = (act(mr - 1, 0), act(0, nr - 1));
                    if !lc && !uc { continue; }
                    if let Some(p) = edge(ir,jr) {
                        let mut t = tiles[p].lock().unwrap();
                        // SAFETY: AVX2/FMA, packed inputs as above. The exclusive
                        // tile contains MR*NR <= 96 values and persists across phases.
                        unsafe { (ukr.0)(kc, ap, bp, t.as_mut_ptr(), MR, alpha, beta_p) }
                    } else {
                        // SAFETY: AVX2/FMA and packed inputs as above. Only full active tiles
                        // reach this call. Each worker owns disjoint live cells of C.
                        unsafe { (ukr.0)(kc, ap, bp, cp.at(c0), ldc, alpha, beta_p) }
                    }
                }
            };
            let start = AtomicUsize::new(0);
            let workers = if probe && (s == 0 || conflicts.load(Relaxed) != seen) { 1 } else { threads };
            dispatch.run(workers, &|| {
                let i = start.fetch_add(1, Relaxed) % count;
                for band in bands[i..].iter().chain(&bands[..i]) { drain(band); }
            });
        }
        transfer(c, &mut tiles, false);
        return;
    }
    drop(guard);
    if let (Some(lower), Some(_)) = (tri,cut) {
        serial::<T, MR, NR, true, true>(ukr, buf, m, n, k, kb, mb, (rsa, csa, rsb, csb), alpha, a, b, beta, c, ldc, lower);
    } else if let Some(Cut::Lower(left)) = cut {
        serial::<T, MR, NR, false, true>(ukr, buf, m, n, k, kb, mb, (rsa, csa, rsb, csb), alpha, a, b, beta, c, ldc, left);
    } else if let Some(lower) = tri {
        serial::<T, MR, NR, true, false>(ukr, buf, m, n, k, kb, mb, (rsa, csa, rsb, csb), alpha, a, b, beta, c, ldc, lower);
    } else {
        serial::<T, MR, NR, false, false>(ukr, buf, m, n, k, kb, mb, (rsa, csa, rsb, csb), alpha, a, b, beta, c, ldc, false);
    }
}
/// Compute a real plane of the complex update using the upper triangular B.
/// The caller has verified A is finite. B is zero below the diagonal.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn upper_f64(layout: crate::Layout, ta: crate::Transpose, tb: crate::Transpose,
        m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize,
        beta: f64, c: &mut [f64], ldc: usize) {
    assert!(layout == crate::Layout::ColMajor && ta == crate::Transpose::NoTrans && tb == ta);
    assert!(n == k && n > 384 && alpha == 1. && beta == 0.);
    crate::check(layout, ta, tb, m, n, k, a.len(), lda, b.len(), ldb, c.len(), ldc);
    if !std::ptr::eq(ops(), &AVX2_FMA) {
        return crate::gemm_f64(layout, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }
    drive::<f64, 8, 6, 384>(f64::mul_add, (bismuth_ukr_f64_8x6, bismuth_ukr_f64_4x6, bismuth_ukr_f64_8x3), bismuth_ukr_f64_8x4_direct::<false>, bismuth_ukr_f64_8x4_direct::<true>, bismuth_ukr_f64_8x6_direct, &BUF64, &SHB64, None, Some(Cut::UpperRight),
        false, false, m, n, k, 1., a, lda, b, ldb, 0., c, ldc);
}
/// W is a dense n by n array, explicitly zero above its lower triangle.
/// Use one packing pass per K panel for the active triangle of WᵀW.
pub(crate) fn gram_f64(_lower: bool, n: usize, w: &[f64], c: &mut [f64], ldc: usize) -> bool {
    assert!(n>0 && w.len()/n >= n && ldc >= n && c.len() >= n && (c.len()-n)/ldc >= n-1);
    #[cfg(target_arch = "x86_64")]
    if std::ptr::eq(ops(), &AVX2_FMA) {
        gemm::<f64, 8, 6, 384>(f64::mul_add, (bismuth_ukr_f64_8x6, bismuth_ukr_f64_4x6, bismuth_ukr_f64_8x3), bismuth_ukr_f64_8x4_direct::<false>, bismuth_ukr_f64_8x4_direct::<true>, bismuth_ukr_f64_8x6_direct, &BUF64, &SHB64, Some(_lower), Some(false),
            true, false, n, n, n, 1., w, n, w, n, 0., c, ldc);
        return true;
    }
    false // Caller computes the Gram product using SYRK/GEMM.
}
pub(crate) fn gram_f32(_lower: bool, n: usize, w: &[f32], c: &mut [f32], ldc: usize) -> bool {
    assert!(n>0 && w.len()/n >= n && ldc >= n && c.len() >= n && (c.len()-n)/ldc >= n-1);
    #[cfg(target_arch = "x86_64")]
    if std::ptr::eq(ops(), &AVX2_FMA) {
        gemm::<f32, 16, 6, 512>(f32::mul_add, (bismuth_ukr_f32_16x6, bismuth_ukr_f32_8x6, bismuth_ukr_f32_16x3), bismuth_ukr_f32_16x4_direct::<false>, bismuth_ukr_f32_16x4_direct::<true>, bismuth_ukr_f32_16x6_direct, &BUF32, &SHB32, Some(_lower), Some(false),
            true, false, n, n, n, 1., w, n, w, n, 0., c, ldc);
        return true;
    }
    false
}
/// Invert a block triangular factor with W21 = −W22 (L21 W11).
/// The caller checks scaling and provides lower W or transposed storage for L.
pub(crate) fn cross_f64(l: bool, n1: usize, n2: usize, a: &[f64], lda: usize, w: &mut [f64], ldw: usize) {
    #[cfg(target_arch = "x86_64")]
    if crate::avx2_fma() { return cross(l,n1,n2,a,lda,w,ldw,|left,ta,m,n,k,alpha,a,lda,b,ldb,c,ldc| {
        gemm::<f64, 8, 6, 384>(f64::mul_add, (bismuth_ukr_f64_8x6, bismuth_ukr_f64_4x6, bismuth_ukr_f64_8x3), bismuth_ukr_f64_8x4_direct::<false>, bismuth_ukr_f64_8x4_direct::<true>, bismuth_ukr_f64_8x6_direct, &BUF64, &SHB64, None, Some(left),
            ta, false, m, n, k, alpha, a, lda, b, ldb, 0., c, ldc);
    }) }
    cross(l,n1,n2,a,lda,w,ldw,|_,ta,m,n,k,g,a,da,b,db,c,dc| gemm_f64(ta,false,m,n,k,g,a,da,b,db,0.,c,dc));
}
pub(crate) fn cross_f32(l: bool, n1: usize, n2: usize, a: &[f32], lda: usize, w: &mut [f32], ldw: usize) {
    #[cfg(target_arch = "x86_64")]
    if crate::avx2_fma() { return cross(l,n1,n2,a,lda,w,ldw,|left,ta,m,n,k,alpha,a,lda,b,ldb,c,ldc| {
        gemm::<f32, 16, 6, 512>(f32::mul_add, (bismuth_ukr_f32_16x6, bismuth_ukr_f32_8x6, bismuth_ukr_f32_16x3), bismuth_ukr_f32_16x4_direct::<false>, bismuth_ukr_f32_16x4_direct::<true>, bismuth_ukr_f32_16x6_direct, &BUF32, &SHB32, None, Some(left),
            ta, false, m, n, k, alpha, a, lda, b, ldb, 0., c, ldc);
    }) }
    cross(l,n1,n2,a,lda,w,ldw,|_,ta,m,n,k,g,a,da,b,db,c,dc| gemm_f32(ta,false,m,n,k,g,a,da,b,db,0.,c,dc));
}
#[allow(clippy::too_many_arguments)]
fn cross<T: Copy + From<i8>>(l: bool, n1: usize, n2: usize, a: &[T], lda: usize, w: &mut [T], ldw: usize,
        g: impl Fn(bool,bool,usize,usize,usize,T,&[T],usize,&[T],usize,&mut [T],usize)) {
    let n = n1.checked_add(n2).unwrap();
    assert!(n1 > 0 && n2 > 0 && ldw >= n && w.len() >= (n-1).checked_mul(ldw).unwrap().checked_add(n).unwrap());
    let (r,c) = if l { (n2,n1) } else { (n1,n2) };
    assert!(lda >= r && a.len() >= (c-1).checked_mul(lda).unwrap().checked_add(r).unwrap());
    let (w0,w1) = w.split_at_mut(n1*ldw);
    if crate::avx2_fma() && n1 * n2 >= (16 << 20) / size_of::<T>() && n == ldw && n1 == n2 && n1 % crate::cholesky::PRODUCT_NB == 0 && crate::pool::threads() > 1 {
        // Reuse only large allocation-sized blocks at the root. Neither
        // LAUUM nor the blocked W^T W reads the upper-right quadrant again.
        // Store L21 W11 there instead of allocating another dense square.
        g(false,!l,n2,n1,n1,T::from(1),a,lda,w0,ldw,w1,ldw);
        g(true,false,n2,n1,n2,T::from(-1),&w1[n1..],ldw,w1,ldw,&mut w0[n1..],ldw);
    } else {
        let mut t = vec![T::from(0);n1*n2];
        g(false,!l,n2,n1,n1,T::from(1),a,lda,w0,ldw,&mut t,n2);
        g(true,false,n2,n1,n2,T::from(-1),&w1[n1..],ldw,&t,n2,&mut w0[n1..],ldw);
    }
}
/// The single-threaded packed path (its own function so edits elsewhere in `gemm` never move its code).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn serial<T, const MR: usize, const NR: usize, const TRI: bool, const CUT: bool>(ukr: (Ukr<T>, Ukr<T>, Ukr<T>),
        buf: &'static std::thread::LocalKey<RefCell<(Vec<T>, Vec<T>)>>, m: usize, n: usize, k: usize, kb: usize, mb: usize,
        (rsa, csa, rsb, csb): (usize, usize, usize, usize), alpha: T, a: &[T], b: &[T], beta: T, c: &mut [T], ldc: usize, lower: bool)
    where T: Copy + PartialEq + From<i8> + core::ops::Add<Output = T> + core::ops::Mul<Output = T> + 'static {
    let (zero, one) = (T::from(0), T::from(1));
    crate::pool::with_scratch(buf, |(pa, pb)| for jc in (0..n).step_by(NC) {
        let nc = NC.min(n - jc);
        for pc in (0..k).step_by(kb) {
            let (kc, beta_p) = (kb.min(k - pc), if pc == 0 { beta } else { one });
            let ob = pack::<T, NR>(pb, &b[pc * rsb + jc * csb..], nc, kc, csb, rsb);
            for ic in (0..m).step_by(mb) {
                let mc = mb.min(m - ic);
                if TRI && (if lower { ic + mc <= jc } else { ic >= jc + nc }) { continue; }
                let oa = pack::<T, MR>(pa, &a[ic * rsa + pc * csa..], mc, kc, rsa, csa); // no resize until next pack: oa/ob valid
                // Skip inactive rows outside this column strip. Keep the
                // corner mask for tiles that straddle the diagonal.
                for (jr, ir) in (0..nc).step_by(NR).flat_map(|jr| {
                    let lo = if TRI && lower { (jc+jr).saturating_sub(ic) / MR * MR } else { 0 };
                    let hi = if TRI && !lower { mc.min((jc+jr+NR.min(nc-jr)).saturating_sub(ic)) } else { mc };
                    (lo..hi).step_by(MR).map(move |ir| (jr,ir))
                }) {
                    let (mr, nr, c0) = (MR.min(mc - ir), NR.min(nc - jr), (jc + jr) * ldc + ic + ir);
                    // Panel ir/MR of A starts at ir*kc, panel jr/NR of B at jr*kc; the slices check MR*kc / NR*kc values.
                    // CUT products have a lower-triangular left or right factor. Skip
                    // only the zero prefix or suffix inside this same balanced K block.
                    // In a triangular Gram product both operands have a zero prefix.
                    // Even if we skipped whole panels, the first write applies beta.
                    let lead = if TRI && CUT { (ic+ir).max(jc+jr) } else if CUT && !lower { jc+jr } else { 0 };
                    let start = lead.saturating_sub(pc).min(kc);
                    let beta_p = if CUT && (TRI || !lower) && pc <= lead { beta } else { beta_p };
                    let end = if CUT && !TRI && lower { (ic+ir+mr).saturating_sub(pc).min(kc) } else { kc };
                    if CUT && end == start {
                        // No entries of this tile contribute to the current panel.
                        continue
                    }
                    let (ap, bp) = (pa[oa+ir*kc+start*MR..oa+ir*kc+end*MR].as_ptr(),
                                    pb[ob+jr*kc+start*NR..ob+jr*kc+end*NR].as_ptr());
                    let kc = end - start;
                    let active = |i: usize, j: usize| !TRI || if lower { ic+ir+i >= jc+jr+j } else { ic+ir+i <= jc+jr+j };
                    let (lo, hi) = (active(mr-1, 0), active(0, nr-1));
                    if mr == MR && nr == NR && lo && hi {
                        // SAFETY: AVX2+FMA detected; ukr is MR x NR; ap/bp hold MR*kc / NR*kc; last element
                        // (jc+jr+NR-1)*ldc+ic+ir+MR-1 <= ldc*(n-1)+m-1.
                        unsafe { (ukr.0)(kc, ap, bp, c[c0..].as_mut_ptr(), ldc, alpha, beta_p) }
                    } else if !TRI {
                        // SAFETY: AVX2+FMA detected; ap/bp hold MR*kc/NR*kc; c[c0..] holds mr x nr at ldc.
                        unsafe { ukr_edge::<T, MR, NR>(ukr, kc, ap, bp, c[c0..].as_mut_ptr(), ldc, alpha, beta_p, mr, nr) }
                    } else {
                        // Give the kernel beta*C through its normal fused epilogue.
                        let mut t = [zero; 96];
                        let cells = || (0..nr).flat_map(|j| (0..mr).map(move |i| (j, i))).filter(|&(j,i)| active(i,j));
                        if beta_p != zero {
                            for (j, i) in cells() { t[j * MR + i] = c[c0 + j * ldc + i]; }
                        }
                        // SAFETY: AVX2+FMA detected; ap/bp as above; t holds MR rows x NR columns at ldc = MR (MR*NR <= 96).
                        unsafe { (ukr.0)(kc, ap, bp, t.as_mut_ptr(), MR, alpha, beta_p) }
                        for (j, i) in cells() { c[c0 + j * ldc + i] = t[j * MR + i]; }
                    }
                }
            }
        }
    });
}
/// gemm's k-chunked direct path when every column of A starts r0 = (64 - a % 64) / size_of::<T>() elements before a
/// 64-byte boundary: strips start at rows r0, r0 + MR, ..., so their MR-row A loads never split a cache line; rows
/// 0..r0 (head) and m-MR+r0..m (tail) go through a local tile. Caller: gemm's k-chunked direct loop, m >= 32*MR.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn direct_aligned<T, const MR: usize>(dir: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        dirp: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        dir6: unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T),
        m: usize, n: usize, k: usize, alpha: T, a: &[T], lda: usize, b: &[T], ldb: usize, beta: T, c: &mut [T], ldc: usize)
    where T: Copy + PartialEq + From<i8> + core::ops::Add<Output = T> + core::ops::Mul<Output = T> + 'static {
    let (zero, one, r0) = (T::from(0), T::from(1), (64 - a.as_ptr() as usize % 64) / size_of::<T>()); // 1 <= r0 < MR
    let wd = |jr: usize| if n - jr >= 10 || n - jr == 6 { 6 } else { 4 }; // as in gemm's direct block
    let cols = || core::iter::successors(Some(0), move |&jr| Some(jr + wd(jr))).take_while(move |&jr| jr < n);
    for p0 in (0..k).step_by(64) {
        let (kk, bb) = (64.min(k - p0), if p0 == 0 { beta } else { one });
        let strips = core::iter::once((0, 0, r0)).chain((r0..m - MR).step_by(MR).map(|ir| (ir, 0, MR))).chain(core::iter::once((m - MR, r0, MR)));
        for ((ir, lo, hi), jr) in strips.flat_map(|s| cols().map(move |jr| (s, jr))) {
            let (w, ap, bp) = (wd(jr), a[ir + p0 * lda..].as_ptr(), b[p0 + jr * ldb..].as_ptr());
            if hi - lo == MR {
                let f = if w == 6 { dir6 } else if kk >= 64 { dirp } else { dir };
                // SAFETY: AVX2+FMA detected by gemm; ir + MR < m, jr + w <= n, p0 + kk <= k, and lib.rs validated the a, b, c
                // lengths, so every address f reads or writes is inside a, b and c (dirp's prefetch is a never-faulting hint).
                unsafe { f(kk, ap, lda, bp, ldb, c[ir + jr * ldc..].as_mut_ptr(), ldc, alpha, bb) }
            } else {
                let mut t = [zero; 96];
                if bb != zero { for (j, i) in (0..w).flat_map(|j| (lo..hi).map(move |i| (j, i))) { t[j * MR + i] = c[ir + i + (jr + j) * ldc] } }
                // SAFETY: as above for A and B (ir + MR <= m); t holds MR x w at ldc = MR (MR * 6 <= 96) with C's
                // rows lo..hi when bb != 0, so the kernel fuses bb as in place; bb == 0: t never read.
                unsafe { (if w == 6 { dir6 } else { dir })(kk, ap, lda, bp, ldb, t.as_mut_ptr(), MR, alpha, bb) }
                for (j, i) in (0..w).flat_map(|j| (lo..hi).map(move |i| (j, i))) {
                    let x = &mut c[ir + i + (jr + j) * ldc]; // bb == 0: C is never read (may be NaN)
                    *x = t[j * MR + i];
                }
            }
        }
    }
}
/// s[i] += sum over p < kk of a[i + p*lda] * x[p*incx], i < s.len(), accumulated in p order with one fused multiply-add
/// per term (no intermediate rounding or overflow of a product), like the packed micro-kernels.
/// # Safety
/// CPU has AVX2+FMA. Bounds: one up-front assert, then one slice check per column (none in the row loop).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_gemv<T: Copy, F: Fn(T, T, T) -> T + Copy>(fma: F, a: &[T], lda: usize, x: &[T], incx: usize, kk: usize, s: &mut [T]) {
    let n = s.len();
    assert!(kk >= 1 && a.len() >= (kk - 1) * lda + n && x.len() > (kk - 1) * incx, "kk columns of A and kk values of x");
    for (col, &xp) in a.chunks(lda).zip(x.iter().step_by(incx)).take(kk) {
        for (s, &v) in s.iter_mut().zip(&col[..n]) { *s = fma(v, xp, *s); }
    }
}

#[test]
fn busy_packing_buffer_allows_progress() {
    if crate::pool::threads() == 1 || !crate::avx2_fma() { return }
    // A caller whose whole product fits the contention cutoff must make
    // progress even while another caller owns this precision's workspace.
    let held = SHB64.lock().unwrap();
    let (send, done) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let a = vec![0.5; 256*256];
        let mut c = vec![f64::NAN; a.len()];
        gemm_f64(false, false, 256, 256, 256, 1., &a, 256, &a, 256, 0., &mut c, 256);
        send.send(c.iter().all(|&x| x == 64.)).unwrap();
    });
    let outcome = done.recv_timeout(std::time::Duration::from_secs(10));
    drop(held); // let even a wrongly blocked worker finish before failing
    worker.join().unwrap();
    assert_eq!(outcome, Ok(true));
}

#[test]
fn gram_starts_at_first_live_panel() {
    if !crate::avx2_fma() { return }
    // With W exactly one on and below the diagonal, the dot is the
    // length of the common suffix. The last row has only one live term.
    let (n, ld) = (769, 774);
    let mut w = vec![0f32;n*n];
    for j in 0..n { w[j*n+j..(j+1)*n].fill(1.); }
    let wd: Vec<_> = w.iter().copied().map(f64::from).collect();
    for lo in [true,false] {
        let mut c = vec![f32::NAN;(n-1)*ld+n];
        let mut d = vec![f64::NAN;c.len()];
        assert!(gram_f32(lo,n,&w,&mut c,ld));
        assert!(gram_f64(lo,n,&wd,&mut d,ld));
        for (i, (&x, &y)) in c.iter().zip(&d).enumerate() {
            let (r,j) = (i%ld,i/ld);
            if r < n && (if lo { r>=j } else { r<=j }) {
                assert_eq!((x,y), ((n-r.max(j)) as f32, (n-r.max(j)) as f64));
            } else {
                assert_eq!(x.to_bits(), f32::NAN.to_bits());
                assert_eq!(y.to_bits(), f64::NAN.to_bits());
            }
        }
    }
}

/// A product with a lower triangle on the right starts in the block of K that holds a column's first nonzero. Neither there nor
/// later may it read C.
#[test]
#[cfg(target_arch = "x86_64")]
fn products_with_a_triangle_never_read_the_destination() {
    if !crate::avx2_fma() { return }
    let cell = |i: usize, j: usize| ((i * 7 + j * 3) % 5) as f64 - 2.;
    // The sum of a row of L21 from column j on, which its product with a lower triangle of ones holds there.
    let tails = |i: usize, n1: usize| { let mut s = 0.; let mut v: Vec<f64> = (0..n1).rev().map(|j| { s += cell(i, j); s }).collect(); v.reverse(); v };
    let direct = || for (m, k) in [(70, 1100), (9, 530), (600, 600)] {
        let a: Vec<f64> = (0..m * k).map(|q| cell(q % m, q / m)).collect();
        let w: Vec<f64> = (0..k * k).map(|q| f64::from(u8::from(q % k >= q / k))).collect();
        let (mut c, mut d) = (vec![f64::NAN; m * k], vec![f32::NAN; m * k]);
        gemm::<f64, 8, 6, 384>(f64::mul_add, (bismuth_ukr_f64_8x6, bismuth_ukr_f64_4x6, bismuth_ukr_f64_8x3), bismuth_ukr_f64_8x4_direct::<false>, bismuth_ukr_f64_8x4_direct::<true>, bismuth_ukr_f64_8x6_direct, &BUF64, &SHB64, None, Some(false),
            false, false, m, k, k, 1., &a, m, &w, k, 0., &mut c, m);
        let (a, w): (Vec<_>, Vec<_>) = (a.iter().map(|&v| v as f32).collect(), w.iter().map(|&v| v as f32).collect());
        gemm::<f32, 16, 6, 512>(f32::mul_add, (bismuth_ukr_f32_16x6, bismuth_ukr_f32_8x6, bismuth_ukr_f32_16x3), bismuth_ukr_f32_16x4_direct::<false>, bismuth_ukr_f32_16x4_direct::<true>, bismuth_ukr_f32_16x6_direct, &BUF32, &SHB32, None, Some(false),
            false, false, m, k, k, 1., &a, m, &w, k, 0., &mut d, m);
        for i in 0..m { for (j, want) in tails(i, k).into_iter().enumerate() {
            assert!(c[i + j * m] == want && f64::from(d[i + j * m]) == want, "{m} {k}: ({i}, {j}) is {} and {}, not {want}", c[i + j * m], d[i + j * m]);
        } }
    };
    direct();
    crate::pool::run(1, &direct);
    // Large blocks of these sizes keep the first product in the unread upper right quarter instead of new memory.
    fn whole<T: Copy + Into<f64>>(run: fn(bool, usize, usize, &[T], usize, &mut [T], usize), cast: fn(f64) -> T, n1: usize, tail: impl Fn(usize) -> Vec<f64>, cell: impl Fn(usize, usize) -> f64) {
        let (n, a) = (2 * n1, (0..n1 * n1).map(|q| cast(cell(q % n1, q / n1))).collect::<Vec<T>>());
        let mut w = vec![cast(f64::NAN); n * n];
        for j in 0..n1 { for i in 0..n1 { // W11 is the triangle of ones and W22 the identity
            w[i + j * n] = cast(f64::from(u8::from(i >= j)));
            w[(n1 + j) * n + n1 + i] = cast(f64::from(u8::from(i == j)));
        } }
        run(true, n1, n1, &a, n1, &mut w, n);
        for i in 0..n1 { for (j, want) in tail(i).into_iter().enumerate() { assert!(w[n1 + i + j * n].into() == -want, "{n1}: ({i}, {j})") } }
    }
    whole::<f64>(cross_f64, |v| v, 1536, |i| tails(i, 1536), cell);
    whole::<f32>(cross_f32, |v| v as f32, 2048, |i| tails(i, 2048), cell);
}

#[test]
fn scalar_guarded_reductions() {
    // Use the portable table even on a machine that has AVX2 and FMA.
    let g = REFERENCE.f64;
    let (h, pad) = (2f64.powi(1023), f64::NAN);
    for ta in [false, true] { for tb in [false, true] {
        let (da, db) = (if ta { 1 } else { 3 }, if tb { 3 } else { 1 });
        let (mut a, mut b) = (vec![pad; 513*da+1], vec![pad; 513*db+1]);
        for q in 0..514 { a[q*da]=0.; b[q*db]=1.; }
        a[0]=-h; a[da]=h; b[db]=2.;
        let mut c = [pad, 7.];
        let (lda, ldb) = (if ta {515} else {da}, if tb {db} else {515});
        g(ta,tb,1,1,514,1.,&a,lda,&b,ldb,-0.,&mut c,3);
        assert_eq!(c, [h, 7.]);
        // The last two terms cancel before the final panel is added to the first.
        a[0]=1.; a[da]=0.; b[db]=1.; a[512*da]=h; a[513*da]=-h;
        g(ta,tb,1,1,514,1.,&a,lda,&b,ldb,0.,&mut c,3);
        assert_eq!(c, [1., 7.]);
    } }
    let mut c = [-f64::MAX / 2.];
    g(false,false,1,1,1,f64::MAX,&[1.5],1,&[1.],1,2.,&mut c,1);
    assert_eq!(c[0], f64::MAX/2.);
    g(false,false,1,1,1,-1.,&[0.],1,&[1.],1,0.,&mut c,1);
    assert_eq!(c[0].to_bits(), (-0f64).to_bits());
    // Incremental FMA would round 1+0.5 to two units and leave one unit after cancellation.
    let r = 2f64.powi(-537);
    g(false,false,1,1,4,1.,&[r,r/2.,-r/2.,-r],1,&[r;4],4,0.,&mut c,1);
    assert_eq!(c[0], 0.);
    let (mut aa, bb) = ([0.;513], [1.;513]);
    aa[..4].copy_from_slice(&[h,2f64.powi(970),-h,f64::from_bits(1)]);
    aa[512]=f64::MAX;
    g(false,false,1,1,513,1.,&aa,1,&bb,513,0.,&mut c,1);
    assert_eq!(c[0], f64::MAX);
    aa.fill(0.);
    aa[511..].fill(r/2.);
    g(false,false,1,1,513,1.,&aa,1,&[r;513],513,0.,&mut c,1);
    assert_eq!(c[0].to_bits(), 1);
    let (w, mut y) = (2f32.powi(-75), [f32::NAN]);
    // The exact sum is two subnormal units. Rounding each product first loses both halves.
    (REFERENCE.f32)(false,false,1,1,3,1.,&[w,2.*w,w],1,&[w;3],3,0.,&mut y,1);
    assert_eq!(y[0].to_bits(), 2);
    // The second square is a normal product halfway between two floats.
    let x = [1.5*w,4097.*w];
    (REFERENCE.f32)(false,false,1,1,2,1.,&x,1,&x,2,0.,&mut y,1);
    assert_eq!(y[0].to_bits(), 8_392_706);
}

#[test]
fn short_wide_products_preserve_direct_arithmetic() {
    use crate::{gemm_f64, Layout::ColMajor, Transpose::NoTrans};
    if !crate::avx2_fma() { return }
    let h = 0.75 * f64::MAX;
    for (m,n,k) in [(512,512,96), (512,516,96), (2048,8,777)] {
        let ld = m + 3;
        let mut a = vec![0.; (k-1)*ld+m];
        let b = vec![1.; n*k];
        let mut c = vec![f64::NAN; (n-1)*ld+m];
        // At n <= m the old split at 64 avoids h+h. At n > m one
        // continuous sum keeps the final 1 that a separate -h+1 loses.
        a[0] = h;
        a[64*ld] = if n <= m { h } else { -h };
        a[65*ld] = if n <= m { -h } else { 1. };
        gemm_f64(ColMajor,NoTrans,NoTrans,m,n,k,1.,&a,ld,&b,k,0.,&mut c,ld);
        for col in c.chunks(ld) {
            assert_eq!(col[0], if n <= m { h } else { 1. });
            assert!(col[1..m].iter().all(|&x| x == 0.));
            assert!(col[m..].iter().all(|x| x.is_nan()));
        }
    }
    // A four-wide ending fuses beta*C. Pre-scaling C would overflow.
    let mut a = vec![0.; 512*64];
    let mut c = vec![0.; 512*512];
    a[0] = -f64::MAX;
    c[504*512] = h;
    gemm_f64(ColMajor,NoTrans,NoTrans,512,512,64,1.,&a,512,&vec![1.; 512*64],64,2.,&mut c,512);
    assert_eq!(c[504*512], 2f64.mul_add(h, -f64::MAX));
}

#[test]
fn partial_tiles_fuse_alpha_like_the_interior() {
    if !crate::avx2_fma() { return }
    fn check<T: Copy + Into<f64>>(g: GemmFn<T>, cast: fn(f64) -> T, max: f64, (m,n,k): (usize,usize,usize)) {
        let ld = m + 3;
        let mut a = vec![cast(0.); (k-1)*ld+m];
        a[..m].fill(cast(1.5));
        let mut b = vec![cast(1.); k*n];
        let mut c = vec![cast(-7.); (n-1)*ld+m];
        let sign = |j| if j % 2 == 0 { 1. } else { -1. };
        for (j,col) in c.chunks_mut(ld).enumerate() {
            b[j*k] = cast(sign(j));
            col[..m].fill(cast(-sign(j)*(max/2.)));
        }
        // Scaling the dot separately overflows, while the fused result is exact.
        g(false,false,m,n,k,cast(max),&a,ld,&b,k,cast(2.),&mut c,ld);
        for (j,col) in c.chunks(ld).enumerate() {
            for &v in &col[..m] { assert_eq!(v.into(), sign(j)*(max/2.)); }
            for &v in &col[m..] { assert_eq!(v.into(), -7.); }
        }
    }
    let both = |dims| {
        check(gemm_f32, |v| v as f32, f32::MAX as f64, dims);
        check(gemm_f64, |v| v, f64::MAX, dims);
    };
    crate::pool::run(1, &|| both((17,13,96)));
    for dims in [(1,1,3),(129,1,96),(17,13,129),(145,143,131),(257,259,255)] { both(dims) }

    // Two K panels, including tiles that cross the diagonal or the bottom corner.
    let (n,k,ld) = (257,513,260);
    let mut a = vec![0.; n*k];
    a[..n].fill(1.);
    a[n..3*n].fill(0.5);
    for lo in [true,false] {
        let active = |i,j| i < n && if lo { i >= j } else { i <= j };
        let mut c = vec![-7.; (n-1)*ld+n];
        for (u,x) in c.iter_mut().enumerate() { if active(u%ld,u/ld) { *x = -f64::MAX/2.; } }
        assert!(syrk_f64(lo,false,n,k,f64::MAX,&a,n,2.,&mut c,ld));
        for (u,&x) in c.iter().enumerate() {
            assert_eq!(x, if active(u%ld,u/ld) { f64::MAX/2. } else { -7. });
        }
    }
}
/// Products too large for the packing limit are split, and give the same numbers.
#[test]
#[cfg(target_arch = "x86_64")]
fn large_operands_are_split() {
    use crate::{Layout::ColMajor, Transpose::{NoTrans, Trans}};
    if !crate::avx2_fma() || crate::pool::threads() < 2 { return }
    let (k, at) = (300, |i: usize| (i * 7919 % 1009) as f64 - 500.);
    for (m, n) in [(1003, 130), (131, 1002), (701, 701)] {
        let (lda, ldb, ldc) = (m + 3, k + 1, m + 2);
        let (a, b): (Vec<_>, Vec<_>) = ((0..lda * k).map(at).collect(), (0..ldb * n).map(at).collect());
        let mut want: Vec<_> = (0..ldc * n).map(at).collect();
        let (first, mut got) = (want.clone(), want.clone());
        crate::gemm_f64(ColMajor, NoTrans, NoTrans, m, n, k, 2., &a, lda, &b, ldb, 3., &mut want, ldc);
        LIMIT.set(1 << 20); // these operands take 5.4 to 6.8 MB
        crate::gemm_f64(ColMajor, NoTrans, NoTrans, m, n, k, 2., &a, lda, &b, ldb, 3., &mut got, ldc);
        assert!(got == want, "{m} x {n}");
        for lower in [true, false].into_iter().filter(|_| m == n) {
            for (t, ld) in [(false, lda), (true, ldb)] {
                let (x, mut full, mut half) = (if t { &b } else { &a }, first.clone(), first.clone());
                crate::gemm_f64(ColMajor, if t { Trans } else { NoTrans }, if t { NoTrans } else { Trans }, n, n, k, 2., x, ld, x, ld, 3., &mut full, ldc);
                assert!(syrk_f64(lower, t, n, k, 2., x, ld, 3., &mut half, ldc));
                for (i, (&h, (&f, &old))) in half.iter().zip(full.iter().zip(&first)).enumerate() {
                    let inside = i % ldc < n && if lower { i % ldc >= i / ldc } else { i % ldc <= i / ldc };
                    assert!(h == if inside { f } else { old }, "{lower} {t} {i}");
                }
            }
        }
        LIMIT.set(128 << 20);
    }
}
