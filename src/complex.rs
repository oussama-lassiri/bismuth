//! Complex GEMM (`zgemm` / `cgemm`, drop-in for CBLAS) by Gauss's 3M method: three real GEMMs on split planes.
//! With A = Ar + i Ai, B = Br + i Bi: P1 = Ar Br, P2 = Ai Bi, P3 = (Ar + Ai)(Br + Bi), AB = (P1 - P2) + i (P3 - P1 - P2).
//! 3M is normwise stable (error bounded by eps * k * |A| |B| like 4M) but its imaginary part is less accurate componentwise
//! when |Re| >> |Im| (Higham, Accuracy and Stability, 23.2.4). If max(|re| + |im|) of A times that of B times k exceeds
//! MAX / 8, or an operand holds an infinity or NaN, 3M could return a NaN where the product has a value, so the reference sum
//! runs instead: for range, not accuracy. That path is scalar (shared among the threads) and many times slower.
//! With AVX2, a product of few rows and columns skips the planes: a kernel adds Ar Br, Ai Bi, Ar Bi and Ai Br of each element.
use crate::{Layout, Transpose};
use std::cell::RefCell;
use std::ops::{Add, Mul, Neg, Sub};
use std::sync::Mutex;

mod table;
pub use self::table::MesonTable;

/// How a complex operand enters the product (CBLAS `CblasNoTrans` / `CblasTrans` / `CblasConjTrans`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CTranspose {
    /// As stored.
    NoTrans,
    /// Transposed.
    Trans,
    /// Conjugated and transposed.
    ConjTrans,
}
thread_local!(static S64: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) }; // grow-only plane scratch
              static S32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) });
pub(crate) fn trim_local() -> usize {
    let mut b = 0;
    let _ = S64.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 8; *g = Vec::new(); });
    let _ = S32.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 4; *g = Vec::new(); });
    b
}
type Real<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
/// Double-complex GEMM, drop-in for `cblas_zgemm`: `C <- alpha * op(A) * op(B) + beta * C` on interleaved `[re, im]`
/// pairs. `C` is `m x n`, `op(A)` is `m x k`, `op(B)` is `k x n`; leading dimensions count complex elements.
/// `beta == 0` never reads `C`; `alpha == 0` or `k == 0` never reads `A` or `B`; slices need only the minimal BLAS length.
///
/// The 3M method adds three real products. A real or imaginary part of the result that is much smaller than
/// `|op(A)| |op(B)|` therefore has fewer correct digits than from a library that forms it from its own four terms.
/// Where the result has only a few rows and columns, x86-64 machines with AVX2 form it from those four terms.
///
/// # Panics
/// Like [`crate::gemm_f64`]: on a leading dimension smaller than the stored row (or column) length, or a short slice.
#[allow(clippy::too_many_arguments)]
pub fn zgemm(layout: Layout, transa: CTranspose, transb: CTranspose, m: usize, n: usize, k: usize, alpha: [f64; 2],
             a: &[[f64; 2]], lda: usize, b: &[[f64; 2]], ldb: usize, beta: [f64; 2], c: &mut [[f64; 2]], ldc: usize) {
    let _timer = crate::monitor::enter("zgemm");
    gemm3m(crate::gemm_f64, C64_DOT, &S64, [f64::MAX / 8.0, k as f64], 0, None, layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Single-complex GEMM, drop-in for `cblas_cgemm`. Same contract as [`zgemm`].
#[allow(clippy::too_many_arguments)]
pub fn cgemm(layout: Layout, transa: CTranspose, transb: CTranspose, m: usize, n: usize, k: usize, alpha: [f32; 2],
             a: &[[f32; 2]], lda: usize, b: &[[f32; 2]], ldb: usize, beta: [f32; 2], c: &mut [[f32; 2]], ldc: usize) {
    let _timer = crate::monitor::enter("cgemm");
    gemm3m(crate::gemm_f32, C32_DOT, &S32, [f32::MAX / 8.0, k as f32], 0, None, layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// ztrtri's C = -A B, A and B tight, B explicitly zero below its n x n upper triangle.
/// Never omit a multiplication by zero for nonfinite A. The normal full range
/// decision below also rules out overflow of A's sum plane before skipping zeros.
pub(crate) fn neg_upper(m: usize, n: usize, a: &[[f64; 2]], b: &[[f64; 2]], c: &mut [[f64; 2]], ldc: usize) {
    let width = if cfg!(target_arch = "x86_64") && n > 384 && n <= 2048 && crate::pool::threads() == 1 && a[..m * n].iter().fold(true, |ok, v| ok & v[0].is_finite() & v[1].is_finite()) {
        n.div_ceil(n.div_ceil(384)) // balanced reduction depth of blis::avx2_f64
    } else { 0 };
    gemm3m(crate::gemm_f64, None, &S64, [f64::MAX / 8.0, n as f64], width, None, Layout::ColMajor,
        CTranspose::NoTrans, CTranspose::NoTrans, m, n, n, [-1., 0.], a, m, b, n, [0.; 2], c, ldc)
}
const TILE: usize = 2048;

enum FromC { Rows(usize, usize), Upper }
/// Compute -U12 U22 in the U12 rows. All reads finish before writeback.
/// Larger blocks still use copies, since tiled reductions revisit the inputs.
pub(crate) fn inplace_upper(m: usize, n: usize, c: &mut [[f64;2]], ld: usize) -> bool {
    if m.max(n) > TILE { return false }
    assert!(ld >= m+n);
    // A nonfinite U12 can change the product even where U22 contains zeros.
    // Keep the full reduction in that case. Finite planes can omit trailing zeros.
    let width = if n > 384 && (crate::pool::threads() == 1 || m*n*n >= 1<<24)
        && crate::avx2_fma() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let finite = AtomicBool::new(true);
        each(crate::pool::threads() > 1, c.chunks(ld * 8).take(n.div_ceil(8)), |q, cols| {
            for x in cols.chunks(ld).take(n - q * 8) {
                if !x[..m].iter().fold(true, |v, z| v & z[0].is_finite() & z[1].is_finite()) {
                    finite.store(false, Relaxed);
                    break
                }
            }
        });
        if finite.into_inner() { n.div_ceil(n.div_ceil(384)) } else { 0 }
    } else { 0 };
    // Only the unsplit plane route can pass a whole upper factor to the real driver.
    #[cfg(target_arch = "x86_64")]
    let parallel = width != 0 && m*n*n >= 1<<24 && crate::pool::threads() > 1;
    #[cfg(target_arch = "x86_64")]
    let real: Real<f64> = if parallel { crate::blis::upper_f64 } else { crate::gemm_f64 };
    #[cfg(not(target_arch = "x86_64"))]
    let (parallel, real): (bool, Real<f64>) = (false, crate::gemm_f64);
    gemm3m(real, None, &S64, [f64::MAX / 8.0, n as f64], if parallel { 0 } else { width }, Some(FromC::Upper), Layout::ColMajor,
        CTranspose::NoTrans, CTranspose::NoTrans, m, n, n, [-1.,0.], &[], ld, &[], ld, [0.;2], c, ld);
    true
}

/// In-place complex LU update: subtract op(A) times rows src..src+k from
/// rows dst..dst+m in each column. The row ranges must be disjoint.
/// Set bounded only for LU multipliers already proved finite and below 1e150 in magnitude.
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_rows(copy: &mut Vec<[f64;2]>, ta: CTranspose, m: usize, n: usize, k: usize,
                          a: &[[f64;2]], lda: usize, src: usize, dst: usize, b: &mut [[f64;2]], ld: usize, bounded: bool) {
    assert!((src+k <= dst || dst+m <= src) && (src+k).max(dst+m) <= ld);
    let (neg,one) = ([-1.,0.], [1.,0.]);
    #[cfg(target_arch = "x86_64")]
    if ta == CTranspose::NoTrans && dst == k && src == 0 {
        if packed3m(m,n,k,a,lda,b,ld,bounded) || narrow(copy,m,n,k,a,lda,b,ld,bounded) { return }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = bounded;
    if m.max(n).max(k) > TILE {
        // Tiled reductions can revisit the source during writeback. Keep the
        // existing compact copy for this path, bounded by the solved panel.
        copy.clear(); copy.reserve(k*n);
        for col in b.chunks(ld).take(n) { copy.extend_from_slice(&col[src..src+k]) }
        zgemm(Layout::ColMajor, ta, CTranspose::NoTrans, m, n, k, neg, a, lda, copy, k, one, &mut b[dst..], ld);
    } else {
        gemm3m(crate::gemm_f64, C64_DOT, &S64, [f64::MAX / 8.0, k as f64], 0, Some(FromC::Rows(src,dst)), Layout::ColMajor,
            ta, CTranspose::NoTrans, m, n, k, neg, a, lda, &[], ld, one, b, ld)
    }
}
/// C[k..k+m] -= A C[..k] for LU and Schur shapes on several workers. Requires k in 40..=256,
/// k%8 == 0, k <= min(m,n) < k+16, min(m,n) >= 48 and max(m,n) <= TILE. Pass one packs the
/// three planes of A (8-row panels, real zero rows from m up to a multiple of 8) and of
/// C[..k] (columns, zero columns from n up to a multiple of 16) and reduces separate peaks
/// over live entries only. Pass two gives each H x 16 tile all three products and
/// recombines its live entries once. Reduction boundaries match the real path for the
/// original shape: blocks of 64 and k-64 only where it runs direct with 65 <= k <= 128
/// (m%8 == 0, n%4 == 0, n <= m), else one block. Returns false, C untouched, to decline.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn packed3m(m: usize, n: usize, k: usize, a: &[[f64;2]], lda: usize, c: &mut [[f64;2]], ld: usize, bounded: bool) -> bool {
    if !(40..=256).contains(&k) || k%8 != 0 || m.min(n) < 48 || m.max(n) > 4096
        || crate::pool::threads() < 2 || !crate::avx2_fma()
        || lda < m || ld < k+m
        || (k-1).checked_mul(lda).and_then(|x| x.checked_add(m)).is_none_or(|x| x > a.len())
        || (n-1).checked_mul(ld).and_then(|x| x.checked_add(k+m)).is_none_or(|x| x > c.len()) { return false }
    let (m8, n16) = (m.next_multiple_of(8), n.next_multiple_of(16));
    let (sa, sb, h) = (m8*k, n16*k, if m*n < 32768 { 16 } else { 32 });
    crate::pool::with_scratch(&S64, |s| {
        if s.len() < 3*(sa+sb) { crate::extend(s, 3*(sa+sb), 0.) }
        let (pa, pb) = s[..3*(sa+sb)].split_at_mut(3*sa);
        // Planes re, im, re+im: A panel P holds (i, l) at 8l+i, B column j holds l at jk+l.
        let mut it: Vec<_> = pa.chunks_mut(sa).chain(pb.chunks_mut(sb)).map(|p| p.chunks_mut(8*k)).collect();
        let jobs = (0..m8/8+n16/8).map(move |q| { let o = if q < m8/8 { 0 } else { 3 };
            std::array::from_fn::<_, 3, _>(|p| it[o+p].next().unwrap()) });
        let mut peaks = vec![0.; (m8+n16)/8];
        let src = &*c;
        each(true, jobs.zip(peaks.iter_mut()), |q, ([re, im, sum], peak)| {
            // A supplies eight rows (live ones below m) at a time, B eight columns (live below n)
            // of k rows. Dead B groups form no source offset.
            let j0 = q.saturating_sub(m8/8)*8;
            let (x, rows, pitch, live, cols) = if q < m8/8 { (&a[q*8..], 8, lda, (m-q*8).min(8), k) }
                else { (if j0 < n { &src[j0*ld..] } else { &[] }, k, ld, k, n.saturating_sub(j0).min(8)) };
            // Prechecked LU multipliers have |re| + |im| <= 2e150.
            let known = bounded && q < m8/8;
            let mut pk = [0.; 4];
            let put = |[vr,vi]: [f64;2], pk: &mut f64| {
                if !known {
                    let mag = vr.abs()+vi.abs();
                    // Any nonfinite input must force fallback, even when the other operand is zero.
                    let mag = if mag <= f64::MAX { mag } else { f64::INFINITY };
                    if mag > *pk { *pk = mag }
                }
                (vr,vi,vr+vi)
            };
            for (j, ((re,im),sum)) in re.chunks_mut(rows).zip(im.chunks_mut(rows)).zip(sum.chunks_mut(rows)).enumerate() {
                let col = if j < cols { &x[j*pitch..][..live] } else { &[] };
                // Reused scratch: padding is rewritten with real zeros on every call.
                for p in [&mut *re, &mut *im, &mut *sum] { p[col.len()..].fill(0.) }
                let (v4, vt) = col.as_chunks::<4>();
                for (((r,i),s),v) in re.as_chunks_mut::<4>().0.iter_mut().zip(im.as_chunks_mut::<4>().0)
                    .zip(sum.as_chunks_mut::<4>().0).zip(v4) {
                    for l in 0..4 { (r[l],i[l],s[l]) = put(v[l], &mut pk[l]) }
                }
                for (o, &v) in (4*v4.len()..).zip(vt) { (re[o],im[o],sum[o]) = put(v, &mut pk[0]) }
            }
            *peak = if known { 2e150 } else { IntoIterator::into_iter(pk).fold(0., f64::max) };
        });
        let (aa,bb) = peaks.split_at(m8/8);
        let max = |x: &[f64]| x.iter().copied().fold(0., f64::max);
        // Release the scratch borrow before the ordinary path takes over.
        if !((max(aa)*max(bb))*(k as f64) <= f64::MAX/8.) { return false }
        // All source rows are staged. Rows k..k+m of every live column, 16-column bands.
        let mut cols = c.chunks_mut(ld).take(n).map(|x| x[k..k+m].chunks_mut(h));
        let bands: Vec<_> = (0..n16/16).map(|_| Mutex::new((0, std::array::from_fn::<_, 16, _>(|_| cols.next())))).collect();
        let (ticket, pa, pb, tiles) = (std::sync::atomic::AtomicUsize::new(0), &*pa, &*pb, m.div_ceil(h));
        // The original real path's k chunks: blis direct splits at 64 for 65..=128 terms.
        let kc = if (65..=128).contains(&k) && m%8 == 0 && n%4 == 0 && n <= m { 64 } else { k };
        crate::pool::run(crate::pool::threads(), &|| {
            let mut tmp = [0f64; 3*32*16];
            loop {
                // Each band receives exactly ceil(m/h) tickets, so every ticket finds a tile.
                let q = ticket.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if q >= n16/16*tiles { break }
                let jb = q % (n16/16);
                let (r, out) = { let mut g = bands[jb].lock().unwrap(); g.0 += h;
                    (g.0-h, g.1.each_mut().map(|x| x.as_mut().and_then(Iterator::next))) };
                let tmp = &mut tmp[..3*h*16];
                // Panels stop at m8: the last tile computes only its (padded) live panels.
                for (p, tp) in tmp.chunks_mut(h*16).enumerate() { for i in (0..h.min(m8-r)).step_by(8) {
                    for (j, w) in [(0, 6), (6, 6), (12, 4)] { for p0 in (0..k).step_by(kc) {
                        let kk = kc.min(k-p0);
                        let ap = &pa[p*sa+(r+i)*k+8*p0..][..8*kk];
                        let bp = &pb[p*sb+(16*jb+j)*k+p0..][..(w-1)*k+kk];
                        let cp = &mut tp[j*h+i..][..(w-1)*h+8];
                        let f = if w == 6 { crate::ukr::bismuth_ukr_f64_8x6_direct as unsafe fn(_, _, _, _, _, _, _, _, _) }
                            else { crate::ukr::bismuth_ukr_f64_8x4_direct::<false> };
                        // SAFETY: AVX2 and FMA detected. The kernel reads ap[8p..8p+8] and
                        // bp[jj*k+p] for p < kk, jj < w, and writes cp[jj*h..jj*h+8]: all
                        // inside the checked slices above. cp is private initialized storage.
                        unsafe { f(kk, ap.as_ptr(), 8, bp.as_ptr(), k, cp.as_mut_ptr(), h, 1., if p0 == 0 { 0. } else { 1. }) }
                    } }
                } }
                // Only live rows and columns are written; pad columns trail in the last band.
                for (j, col) in IntoIterator::into_iter(out).flatten().enumerate() { for (l, x) in col.iter_mut().enumerate() {
                    let (p1, p2, p3) = (tmp[j*h+l], tmp[16*h+j*h+l], tmp[32*h+j*h+l]);
                    let (re, im) = (p1 - p2, p3 - p1 - p2);
                    *x = [x[0] + (-1. * re - 0. * im), x[1] + (-1. * im + 0. * re)];
                } }
            }
        });
        true
    })
}
/// A narrow LU update. Bound all inputs before the first write, retaining
/// the scalar range fallback and the exact operation order of all three sums.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn narrow(copy: &mut Vec<[f64;2]>, m: usize, n: usize, k: usize, a: &[[f64;2]],
          lda: usize, c: &mut [[f64;2]], ldc: usize, bounded: bool) -> bool {
    if m < 64 || !(4..=32).contains(&n) || n%2 != 0 || !(1..=32).contains(&k)
        || !crate::avx2_fma() { return false }
    assert!(a.len() >= (k-1)*lda+m);
    let size = 3*k*(n/2);
    if copy.len() < size { copy.resize(size,[0.;2]); }
    let packed = copy[..size].as_flattened_mut().as_chunks_mut::<6>().0;
    for j in 0..n {
        for (z,&[r,i]) in packed[(j/2)*k..].iter_mut().zip(&c[j*ldc..][..k]) {
            if !(r.abs() <= 1e150 && i.abs() <= 1e150) { return false }
            let t = (j%2)*3;
            z[t..t+3].copy_from_slice(&[r,i,r+i]);
        }
    }
    if !bounded {
        for p in 0..k {
            let mut safe = true;
            for &[r,i] in &a[p*lda..][..m] { safe &= r.abs() <= 1e150 && i.abs() <= 1e150; }
            if !safe { return false }
        }
    }
    // All k source rows are staged before writing the disjoint m rows.
    let jobs = c[k..].chunks_mut(2*ldc).take(n/2).enumerate().flat_map(|(j, cols)| {
        let (x,y) = cols.split_at_mut(ldc);
        x[..m].chunks_mut(256).zip(y[..m].chunks_mut(256)).enumerate().map(move |(q,(x,y))| (q,j,x,y))
    });
    let pieces = std::sync::Mutex::new(jobs);
    let nt = if m*n*k >= 1<<16 { crate::pool::threads().min(m.div_ceil(256)*(n/2)) } else { 1 };
    crate::pool::run(nt,&|| loop {
        let Some((q,j,x,y)) = pieces.lock().unwrap().next() else { break };
        let rhs = &packed[j*k..][..k];
        let full = x.len() / 4 * 4;
        // SAFETY: AVX2 and FMA detected. Each of the k columns has m rows.
        // These disjoint equal-length strips use only complete groups of four.
        unsafe { bismuth_ukr_c64_4x2_sub(&a[q*256..],lda,rhs,&mut x[..full],&mut y[..full]) }
        if full < x.len() {
            // Only the last strip has a tail. Reuse the last four live A
            // rows and commit only the 1..3 new results from private scratch.
            let (mut u,mut v) = ([[0.;2];4],[[0.;2];4]);
            let i = 4 - (x.len()-full);
            u[i..].copy_from_slice(&x[full..]);
            v[i..].copy_from_slice(&y[full..]);
            // SAFETY: same ISA check, m >= 64, four live rows per input column.
            unsafe { bismuth_ukr_c64_4x2_sub(&a[m-4..],lda,rhs,&mut u,&mut v) }
            x[full..].copy_from_slice(&u[i..]);
            y[full..].copy_from_slice(&v[i..]);
        }
    });
    true
}

/// Subtract two columns of a short 3M product, four rows at a time.
/// # Safety
/// Caller detected AVX2/FMA, x and y have m entries (m a multiple of 4),
/// and A has m rows in each of b.len() columns at stride lda.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_c64_4x2_sub(a: &[[f64;2]], lda: usize, b: &[[f64;6]],
                                            x: &mut [[f64;2]], y: &mut [[f64;2]]) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    for i in (0..x.len()).step_by(4) {
        let mut acc = [[zero; 3]; 2];
        for (p, z) in b.iter().enumerate() {
            // SAFETY: p selects a live A column, i..i+4 lies in its m rows.
            let (lo, hi) = unsafe {
                let v = a.as_ptr().add(p*lda+i);
                (_mm256_loadu_pd(v.cast()), _mm256_loadu_pd(v.add(2).cast()))
            };
            // Both vectors have row order 0,2,1,3. Unpack again at writeback.
            let r = _mm256_unpacklo_pd(lo,hi);
            let d = _mm256_unpackhi_pd(lo,hi);
            let s = _mm256_add_pd(r,d);
            for j in 0..2 {
                acc[j][0] = _mm256_fmadd_pd(r,_mm256_set1_pd(z[3*j]),acc[j][0]);
                acc[j][1] = _mm256_fmadd_pd(d,_mm256_set1_pd(z[3*j+1]),acc[j][1]);
                acc[j][2] = _mm256_fmadd_pd(s,_mm256_set1_pd(z[3*j+2]),acc[j][2]);
            }
        }
        for ([r,d,s], c) in IntoIterator::into_iter(acc).zip([x.as_mut_ptr(),y.as_mut_ptr()]) {
            let re = _mm256_sub_pd(r,d);
            let im = _mm256_sub_pd(_mm256_sub_pd(s,r),d);
            let neg = _mm256_set1_pd(-1.);
            let u = _mm256_sub_pd(_mm256_mul_pd(neg,re),_mm256_mul_pd(zero,im));
            let v = _mm256_add_pd(_mm256_mul_pd(neg,im),_mm256_mul_pd(zero,re));
            // SAFETY: x,y are disjoint columns with m live entries each.
            unsafe {
                for (j,val) in IntoIterator::into_iter([_mm256_unpacklo_pd(u,v), _mm256_unpackhi_pd(u,v)]).enumerate() {
                    let out = c.add(i+2*j).cast();
                    _mm256_storeu_pd(out,_mm256_add_pd(_mm256_loadu_pd(out),val));
                }
            }
        }
    }
}
/// Split `cols` columns of `rows` complex entries at pitch `ld` into tight re, im, re+im planes.
/// Returns max(|re|+|im|) from +0, ignoring NaN and keeping infinity, as in `split`.
/// # Safety
/// Caller detected AVX2/FMA. T is f64. The asserts below bound every access.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_c64_4x1_split<T: Copy + 'static>(x: &[[T;2]], ld: usize, rows: usize, planes: &mut [T]) -> T {
    use core::arch::x86_64::*;
    assert_eq!(std::any::TypeId::of::<T>(), std::any::TypeId::of::<f64>());
    let cols = planes.len() / (3*rows);
    assert!(rows%4 == 0 && cols > 0 && 3*rows*cols == planes.len() && ld >= rows && (cols-1)*ld+rows <= x.len());
    let (x, p, sign) = (x.as_ptr().cast::<f64>(), planes.as_mut_ptr().cast::<f64>(), _mm256_set1_pd(-0.));
    let mut peak = _mm256_setzero_pd();
    for j in 0..cols { for i in (0..rows).step_by(4) {
        // SAFETY: T is f64. Entries j*ld+i..+4 lie in x, and plane offsets o < rows*cols per the asserts.
        unsafe {
            let (v, o) = (x.add(2*(j*ld+i)), j*rows+i);
            let (lo, hi) = (_mm256_loadu_pd(v), _mm256_loadu_pd(v.add(4)));
            // Unpacking yields rows 0,2,1,3; 0xd8 restores natural order.
            let r = _mm256_permute4x64_pd::<0xd8>(_mm256_unpacklo_pd(lo, hi));
            let d = _mm256_permute4x64_pd::<0xd8>(_mm256_unpackhi_pd(lo, hi));
            _mm256_storeu_pd(p.add(o), r);
            _mm256_storeu_pd(p.add(rows*cols+o), d);
            _mm256_storeu_pd(p.add(2*rows*cols+o), _mm256_add_pd(r, d));
            // Old value second: NaN magnitudes and ties retain it.
            peak = _mm256_max_pd(_mm256_add_pd(_mm256_andnot_pd(sign, r), _mm256_andnot_pd(sign, d)), peak);
        }
    } }
    let h = _mm_max_pd(_mm256_extractf128_pd::<1>(peak), _mm256_castpd256_pd128(peak));
    let high = _mm_cvtsd_f64(_mm_max_sd(_mm_unpackhi_pd(h, h), h));
    *(&high as &dyn std::any::Any).downcast_ref::<T>().unwrap()
}
/// C += alpha * (P1-P2, P3-P1-P2) over the three tight planes in `p`, four rows at a time.
/// # Safety
/// Caller detected AVX2/FMA. T is f64. The asserts below bound every access.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_c64_4x1_join<T: 'static>(p: &[T], rows: usize, c: &mut [[T;2]], ld: usize, alpha: [T;2]) {
    use core::arch::x86_64::*;
    let mn = p.len() / 3;
    let cols = mn / rows;
    assert!(rows%4 == 0 && cols > 0 && 3*rows*cols == p.len() && ld >= rows && (cols-1)*ld+rows <= c.len());
    let [ar,ai] = *(&alpha as &dyn std::any::Any).downcast_ref::<[f64;2]>().unwrap();
    let (c, p) = (c.as_mut_ptr().cast::<f64>(), p.as_ptr().cast::<f64>());
    let (ar, ai) = (_mm256_set1_pd(ar), _mm256_set1_pd(ai));
    for j in 0..cols { for i in (0..rows).step_by(4) {
        // SAFETY: the downcast proves T is f64, plane offsets o < mn and T is f64. Entries j*ld+i..+4 lie in c, per the asserts.
        unsafe {
            let o = j*rows+i;
            let (p1, p2, p3) = (_mm256_loadu_pd(p.add(o)), _mm256_loadu_pd(p.add(mn+o)), _mm256_loadu_pd(p.add(2*mn+o)));
            let (r, d) = (_mm256_sub_pd(p1, p2), _mm256_sub_pd(_mm256_sub_pd(p3, p1), p2));
            // Keep even zero products, for signed zeros and nonfinite planes.
            let u = _mm256_permute4x64_pd::<0xd8>(_mm256_sub_pd(_mm256_mul_pd(ar, r), _mm256_mul_pd(ai, d)));
            let v = _mm256_permute4x64_pd::<0xd8>(_mm256_add_pd(_mm256_mul_pd(ar, d), _mm256_mul_pd(ai, r)));
            let x = c.add(2*(j*ld+i));
            _mm256_storeu_pd(x, _mm256_add_pd(_mm256_loadu_pd(x), _mm256_unpacklo_pd(u, v)));
            _mm256_storeu_pd(x.add(4), _mm256_add_pd(_mm256_loadu_pd(x.add(4)), _mm256_unpackhi_pd(u, v)));
        }
    } }
}

/// What a direct product keeps for one element of C: the sums over k of ar br, ai bi, ar bi and ai br.
type Sums<T> = [T; 4];
type Dot<T> = unsafe fn(usize, [*const [T; 2]; 2], [*const [T; 2]; 2], &mut [[Sums<T>; 2]; 2]);
/// The k terms per element that a direct product packs and adds at a time.
const TERMS: usize = 256;
#[cfg(target_arch = "x86_64")]
const C64_DOT: Option<Dot<f64>> = Some(bismuth_ukr_c64_2x2_dot);
#[cfg(target_arch = "x86_64")]
const C32_DOT: Option<Dot<f32>> = Some(bismuth_ukr_c32_2x2_dot);
#[cfg(not(target_arch = "x86_64"))]
const C64_DOT: Option<Dot<f64>> = None;
#[cfg(not(target_arch = "x86_64"))]
const C32_DOT: Option<Dot<f32>> = None;
macro_rules! dot_kernel { ($name:ident, $t:ty, $w:literal, $zero:ident, $fma:ident, $load:ident, $part:ident, $swap:expr, $sum:expr) => {
    /// Adds to `out[j][i]` the four sums of `a[i][l] b[j][l]` over l < k. A last short vector is loaded under a mask.
    /// # Safety
    /// AVX2 and FMA, and k readable complex numbers behind each pointer.
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn $name(k: usize, a: [*const [$t; 2]; 2], b: [*const [$t; 2]; 2], out: &mut [[Sums<$t>; 2]; 2]) {
        use core::arch::x86_64::*;
        static MASK: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut acc = [[[$zero(); 2]; 2]; 2];
        let mut step = |a: [_; 2], b: [_; 2]| for j in 0..2 {
            let turned = $swap(b[j]);
            for i in 0..2 {
                acc[j][i][0] = $fma(a[i], b[j], acc[j][i][0]);
                acc[j][i][1] = $fma(a[i], turned, acc[j][i][1]);
            }
        };
        let (full, rest) = (k / $w, k % $w);
        // SAFETY: vector p < full holds numbers p*w..p*w+w <= k. The mask lets through the rest numbers after them.
        unsafe {
            for p in 0..full { step(a.map(|x| $load(x.add(p * $w).cast())), b.map(|x| $load(x.add(p * $w).cast()))) }
            if rest > 0 {
                let mask = _mm256_loadu_si256(MASK.as_ptr().add(8 - rest * 8 / $w).cast());
                step(a.map(|x| $part(x.add(full * $w).cast(), mask)), b.map(|x| $part(x.add(full * $w).cast(), mask)))
            }
        }
        for (out, acc) in out.iter_mut().flatten().zip(acc.as_flattened()) { $sum(acc[0], acc[1], out) }
    }
} }
dot_kernel!(bismuth_ukr_c64_2x2_dot, f64, 2, _mm256_setzero_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_maskload_pd, |v| _mm256_permute_pd::<5>(v), |x, y, out: &mut Sums<f64>| {
    let s = _mm256_add_pd(_mm256_permute2f128_pd::<0x20>(x, y), _mm256_permute2f128_pd::<0x31>(x, y));
    // SAFETY: out holds four numbers.
    unsafe { _mm256_storeu_pd(out.as_mut_ptr(), _mm256_add_pd(_mm256_loadu_pd(out.as_ptr()), s)) }
});
dot_kernel!(bismuth_ukr_c32_2x2_dot, f32, 4, _mm256_setzero_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_maskload_ps, |v| _mm256_permute_ps::<0xb1>(v), |x, y, out: &mut Sums<f32>| {
    let s = _mm256_add_ps(_mm256_permute2f128_ps::<0x20>(x, y), _mm256_permute2f128_ps::<0x31>(x, y));
    let (x, y) = (_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    // SAFETY: out holds four numbers.
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), _mm_add_ps(_mm_loadu_ps(out.as_ptr()), _mm_add_ps(_mm_movelh_ps(x, y), _mm_movehl_ps(y, x)))) }
});

/// Runs `f(index, piece)` for every piece: serially, or when `big` on the pool, the disjoint `&mut` pieces handed out by a Mutex.
fn each<P: Send>(big: bool, pieces: impl Iterator<Item = P> + Send, f: impl Fn(usize, P) + Sync) {
    if !big { return pieces.enumerate().for_each(|(q, p)| f(q, p)); }
    let it = Mutex::new(pieces.enumerate());
    crate::pool::run(crate::pool::threads(), &|| loop { let Some((q, p)) = it.lock().unwrap().next() else { break }; f(q, p) });
}
/// Splits the stored `rows x cols` operand `x` (leading dimension `ld`) into three tight column-major planes
/// re, im, re + im (ld = rows) in `planes`, column chunks of `cw`; `conj` negates im (so the sum becomes re - im);
/// returns max(|re| + |im|) over `x` (NaN ignored, inf kept).
#[allow(clippy::too_many_arguments)]
fn split<T>(big: bool, cw: usize, x: &[[T; 2]], ld: usize, rows: usize, cols: usize, conj: bool, upper: bool, planes: &mut [T]) -> T
    where T: Copy + PartialOrd + From<i8> + Add<Output = T> + Neg<Output = T> + Send + Sync {
    let (re, rest) = planes.split_at_mut(rows * cols);
    let (im, sum) = rest.split_at_mut(rows * cols);
    let (w, amax, abs) = (rows * cw, Mutex::new(T::from(0)), |v: T| if v < T::from(0) { -v } else { v });
    each(big, re.chunks_mut(w).zip(im.chunks_mut(w)).zip(sum.chunks_mut(w)), |q, ((re, im), sum)| {
        // Independent maxima keep the loop vectorizable. Each comparison ignores
        // NaNs exactly as in the final reduction. No rounding across elements.
        let mut peaks = [T::from(0); 4];
        for (j, ((re, im), sum)) in re.chunks_mut(rows).zip(im.chunks_mut(rows)).zip(sum.chunks_mut(rows)).enumerate() {
            let col = &x[(q * cw + j) * ld..][..rows];
            let (re, im, sum, col) = if upper {
                // The lower triangle contains unrelated LU multipliers.
                let d = q*cw + j + 1;
                for p in [&mut *re, &mut *im, &mut *sum] { p[d..].fill(T::from(0)); }
                (&mut re[..d], &mut im[..d], &mut sum[..d], &col[..d])
            } else { (re, im, sum, col) };
            let (r4, rt) = re.as_chunks_mut::<4>();
            let (i4, it) = im.as_chunks_mut::<4>();
            let (s4, st) = sum.as_chunks_mut::<4>();
            let (v4, vt) = col.as_chunks::<4>();
            for (((r, i), s), v) in r4.iter_mut().zip(i4).zip(s4).zip(v4) {
                for l in 0..4 {
                    let [vr, vi] = v[l];
                    let vi = if conj { -vi } else { vi };
                    (r[l], i[l], s[l]) = (vr, vi, vr + vi);
                    let mag = abs(vr) + abs(vi);
                    if mag > peaks[l] { peaks[l] = mag; }
                }
            }
            for (((r, i), s), &[vr, vi]) in rt.iter_mut().zip(it).zip(st).zip(vt) {
                let vi = if conj { -vi } else { vi };
                (*r, *i, *s) = (vr, vi, vr + vi);
                let mag = abs(vr) + abs(vi);
                if mag > peaks[0] { peaks[0] = mag; }
            }
        }
        let mx = IntoIterator::into_iter(peaks).fold(T::from(0), |x, y| if x > y { x } else { y });
        let mut g = amax.lock().unwrap(); if mx > *g { *g = mx; }
    });
    amax.into_inner().unwrap()
}
/// The 3M core for T = f64 / f32 over the real GEMM `real` (crate::gemm_f64 / gemm_f32); `[lim, kf]` = [MAX / 8, k] in T.
#[allow(clippy::too_many_arguments)]
fn gemm3m<T>(real: Real<T>, dot: Option<Dot<T>>, scratch: &'static std::thread::LocalKey<RefCell<Vec<T>>>, [lim, kf]: [T; 2], upper_width: usize, sources: Option<FromC>, layout: Layout,
             transa: CTranspose, transb: CTranspose, m: usize, n: usize, k: usize, alpha: [T; 2], a: &[[T; 2]], lda: usize,
             b: &[[T; 2]], ldb: usize, beta: [T; 2], c: &mut [[T; 2]], ldc: usize)
    where T: Copy + PartialOrd + From<i8> + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T> + Send + Sync {
    let rt = |t: CTranspose| if t == CTranspose::NoTrans { Transpose::NoTrans } else { Transpose::Trans };
    let upper = matches!(sources, Some(FromC::Upper));
    let shared = sources.map(|s| match s { FromC::Rows(i,j) => (i,j), FromC::Upper => (m,0) });
    let alen = if upper { c.len() } else { a.len() };
    let (blen, out) = shared.map_or((b.len(), 0), |(src,dst)| (c.len()-src, dst));
    crate::check(layout, rt(transa), rt(transb), m, n, k, alen, lda, blen, ldb, c.len()-out, ldc);
    // Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T; each operand keeps its own flag (ConjTrans too).
    let (ta, tb, m, n, a, lda, b, ldb) = match layout {
        Layout::ColMajor => (transa, transb, m, n, a, lda, b, ldb),
        Layout::RowMajor => (transb, transa, n, m, b, ldb, a, lda),
    };
    let (zero, one, prod) = (T::from(0), T::from(1), alpha != [T::from(0); 2] && k > 0);
    if m == 0 || n == 0 || (!prod && beta == [one, zero]) { return; }
    let ax = |t: [T; 2], re: T, im: T| [t[0] + (alpha[0] * re - alpha[1] * im), t[1] + (alpha[0] * im + alpha[1] * re)];
    let prior = |x: &[T; 2]| if beta == [zero; 2] { [zero; 2] } else if beta == [one, zero] { *x } // beta C first, then + alpha AB
                        else { [beta[0] * x[0] - beta[1] * x[1], beta[0] * x[1] + beta[1] * x[0]] };
    let (ar, ac) = if ta == CTranspose::NoTrans { (m, k) } else { (k, m) };
    let (br, bc) = if tb == CTranspose::NoTrans { (k, n) } else { (n, k) };
    let at = |i: usize, l: usize| if ta == CTranspose::NoTrans { i + l * lda } else { l + i * lda };
    let bt = |l: usize, j: usize| if tb == CTranspose::NoTrans { l + j * ldb } else { j + l * ldb };
    // Range-sensitive products need one continuous scalar sum across all reduction blocks.
    // One such number anywhere sends the whole product here, so the columns are shared among the threads.
    let scalar = |dst: &mut [[T; 2]]| {
        let cj = |t, v: [T; 2]| if t == CTranspose::ConjTrans { [v[0], -v[1]] } else { v };
        // op(A) column by column. It may lie in C, which the sums read until the last one is written.
        let packed: Vec<_> = (0..k).flat_map(|l| (0..m).map(move |i| (i, l)))
            .map(|(i, l)| if upper { dst[i + l * ldc] } else { cj(ta, a[at(i, l)]) }).collect();
        let par = m.saturating_mul(n).saturating_mul(k) >= 1 << 16 && crate::pool::threads() > 1;
        each(par, dst.chunks_mut(ldc).take(n), |j, col| for i in (0..m).step_by(64) {
            let (mut sums, h) = ([[zero; 2]; 64], (m - i).min(64));
            for l in 0..k {
                let y = cj(tb, match shared {
                    Some(_) if upper && l > j => [zero; 2],
                    Some((src, _)) => col[src + l], None => b[bt(l, j)] });
                for (s, x) in sums.iter_mut().zip(&packed[l * m + i..][..h]) {
                    *s = [s[0] + (x[0] * y[0] - x[1] * y[1]), s[1] + (x[0] * y[1] + x[1] * y[0])];
                }
            }
            for (x, s) in col[out + i..][..h].iter_mut().zip(&sums) { *x = ax(prior(x), s[0], s[1]); }
        });
    };
    // For few numbers the sums cost less than the planes. This choice depends on the shape alone, never on the threads. Left out:
    // whole tiles of a NoTrans A, which the real products read in place, the shapes in which `trace_with` repeats their bits, and
    // long shapes that the real products share among the threads.
    let (mb, nb, long) = (m.min(32), n.min(32), m.max(n) > 32);
    let most = if ta == CTranspose::NoTrans && tb == ta { 1 << 16 } else { 1 << 18 };
    let few = prod && mb * nb <= 4 * k + if long { 32 } else { 64 } && k <= (1 << 24) / (mb * nb)
        && (!long || mb * nb <= 8 * k && m.min(n) < 8 && m * n <= most / k)
        && if ta == CTranspose::NoTrans { m < 8 || !long && m % 8 != 0 && n > 1 }
            else { m.min(n) < 8 || ta == CTranspose::ConjTrans || tb != CTranspose::NoTrans || std::mem::size_of::<T>() == 4 };
    if let Some(dot) = dot.filter(|_| few && crate::avx2_fma()) {
        if long {
            for j in (0..n).step_by(32) { for i in (0..m).step_by(32) {
                gemm3m(real, Some(dot), scratch, [lim, kf], 0, shared.map(|(src, dst)| FromC::Rows(src, dst + i)), Layout::ColMajor, ta, tb,
                    mb.min(m - i), nb.min(n - j), k, alpha, &a[at(i, 0)..], lda, b.get(bt(0, j)..).unwrap_or(b), ldb, beta,
                    &mut c[j * ldc + if shared.is_some() { 0 } else { i }..], ldc);
            } }
            return;
        }
        let done = crate::pool::with_scratch(scratch, |s| {
            let (high, tiles, pack) = (m.div_ceil(2), m.div_ceil(2) * n.div_ceil(2), 2 * TERMS * (m + n));
            if s.len() < pack + 16 * tiles { crate::extend(s, pack + 16 * tiles, zero) }
            let (pack, sums) = s[..pack + 16 * tiles].split_at_mut(pack);
            let (pa, pb) = pack.as_chunks_mut::<2>().0.split_at_mut(m * TERMS);
            let sums = sums.as_chunks_mut::<4>().0.as_chunks_mut::<2>().0.as_chunks_mut::<2>().0;
            sums.fill([[[zero; 4]; 2]; 2]);
            let b = shared.map_or(b, |(src, _)| &c[src..]);
            for p in (0..k).step_by(TERMS) {
                let h = TERMS.min(k - p);
                // Rows of op(A) and columns of op(B) that are not contiguous are copied.
                if ta == CTranspose::NoTrans { for (i, x) in pa.chunks_mut(TERMS).enumerate() { for (l, x) in x[..h].iter_mut().enumerate() { *x = a[i + (p + l) * lda] } } }
                if tb != CTranspose::NoTrans { for (j, x) in pb.chunks_mut(TERMS).enumerate() { for (l, x) in x[..h].iter_mut().enumerate() { *x = b[j + (p + l) * ldb] } } }
                let row = |i: usize| if ta == CTranspose::NoTrans { pa[i * TERMS..][..h].as_ptr() } else { a[i * lda + p..][..h].as_ptr() };
                let col = |j: usize| if tb == CTranspose::NoTrans { b[j * ldb + p..][..h].as_ptr() } else { pb[j * TERMS..][..h].as_ptr() };
                for (t, sums) in sums.iter_mut().enumerate() {
                    let (i, j) = (t % high * 2, t / high * 2);
                    // SAFETY: AVX2 and FMA were detected, and each pointer comes from a slice of h numbers. An odd last row or
                    // column is taken twice.
                    unsafe { dot(h, [row(i), row((i + 1).min(m - 1))], [col(j), col((j + 1).min(n - 1))], sums) }
                }
            }
            // An overflow, infinity or NaN shows in the sums. C is still untouched then, and the product goes the way of all others.
            if !sums.as_flattened().as_flattened().as_flattened().iter().all(|&v| v - v == zero) { return false }
            let (ca, cb) = (ta == CTranspose::ConjTrans, tb == CTranspose::ConjTrans);
            for (j, col) in c[out..].chunks_mut(ldc).take(n).enumerate() { for (i, x) in col[..m].iter_mut().enumerate() {
                let [rr, ii, ri, ir] = sums[j / 2 * high + i / 2][j % 2][i % 2];
                let im = if cb { zero - ri } else { zero + ri };
                *x = ax(prior(x), if ca == cb { rr - ii } else { rr + ii }, if ca { im - ir } else { im + ir });
            } }
            true
        });
        if done { return }
    }
    // Bound the three planes per matrix. For long reductions accumulate an unscaled output tile
    // before applying alpha and beta once. Full k keeps the range test conservative in each block.
    // A tall rectangle can fit all three original plane budgets. Join its row tiles
    // only when the real backend retains its reduction order: full micro-panels in
    // both precisions, no wide tail, and no long-k skinny dispatch across a work cutoff.
    let tall = m > TILE && m <= TILE * TILE / n.max(k) && m % 16 == 0
        && (m % TILE == 0 || m % TILE >= n) && (n > 32 || k <= 128);
    if prod && !tall && m.max(n).max(k) > TILE {
        let max = |x: &[[T; 2]], ld, r: usize, cols: usize| {
            let abs = |v: T| if v < zero { -v } else { v };
            let par = r * cols >= 32768 && cols > 1 && crate::pool::threads() > 1;
            let w = if par { cols.div_ceil(2 * crate::pool::threads()) } else { cols };
            let peak = Mutex::new(zero);
            each(par, x.chunks(w * ld).take(cols.div_ceil(w)), |q, y| {
                let v = y.chunks(ld).take(w.min(cols - q * w)).flat_map(|col| &col[..r])
                    .map(|v| abs(v[0]) + abs(v[1])).fold(zero, |mx, v| if v > mx { v } else { mx });
                let mut g = peak.lock().unwrap();
                if v > *g { *g = v; }
            });
            peak.into_inner().unwrap()
        };
        if !(max(a, lda, ar, ac) * max(b, ldb, br, bc) * kf <= lim) { return scalar(c) }
        let mut tmp = if k > TILE { vec![[zero; 2]; m.min(TILE) * n.min(TILE)] } else { Vec::new() };
        for jc in (0..n).step_by(TILE) { for ic in (0..m).step_by(TILE) {
            let (mb, nb, dst) = (TILE.min(m - ic), TILE.min(n - jc), &mut c[ic + jc * ldc..]);
            let block = |pc: usize, al, be, x: &mut [[T; 2]], ld| gemm3m(real, None, scratch, [lim, kf], 0, None, Layout::ColMajor,
                ta, tb, mb, nb, TILE.min(k - pc), al, &a[at(ic, pc)..], lda, &b[bt(pc, jc)..], ldb, be, x, ld);
            if k <= TILE { block(0, alpha, beta, dst, ldc); continue }
            for pc in (0..k).step_by(TILE) {
                block(pc, [one, zero], if pc == 0 { [zero; 2] } else { [one, zero] }, &mut tmp, mb);
            }
            let par = mb * nb >= 32768 && crate::pool::threads() > 1;
            let w = if par { nb.div_ceil(2 * crate::pool::threads()) } else { nb };
            each(par, dst.chunks_mut(w * ldc).take(nb.div_ceil(w)), |q, y| {
                for (j, col) in y.chunks_mut(ldc).take(w.min(nb - q * w)).enumerate() {
                    for (x, &[re, im]) in col[..mb].iter_mut().zip(&tmp[(q * w + j) * mb..]) {
                        *x = ax(prior(x), re, im);
                    }
                }
            });
        } }
        return;
    }
    let work = m.saturating_mul(n).saturating_mul(k);
    // The real NN direct path is serial, as are sub-threshold packed products. Queue
    // independent column ranges of all three planes *after* the full range check.
    let by_rows = k <= 128 && n <= 64 && m >= 512 && m % 64 == 0;
    let by_cols = k <= 64 && m <= 128 && n >= 256;
    let spread = prod && ta == CTranspose::NoTrans && tb == CTranspose::NoTrans && (n % 4 == 0 || n >= 36 && (k <= 64 || k > 128 || n > m))
        && (work >= 1 << 18 || ((by_rows || by_cols) && work >= 1 << 16))
        && (k <= 128 || work < 1 << 24) && crate::pool::threads() > 1;
    let big = (work >= 1 << 24 || spread) && crate::pool::threads() > 1;
    let cw = |cols: usize, len: usize| if big && len >= 16384 { cols.div_ceil(4 * crate::pool::threads()) } else { cols }; // columns per chunk
    let (sa, sb, mn, cn) = (ar * ac, br * bc, m * n, cw(n, m * n));
    let len = if prod { 3 * (sa + sb + mn) } else { 0 };
    // Give buffers back if the memory for the planes is missing, and halve the product if that is not enough. The real
    // products pack at most a third of the planes, into a buffer that doubles when it grows.
    let tight = || !crate::room::<T>(2 * len);
    let small = len >= 1 << 17 && scratch.try_with(|s| s.borrow().len() < len).unwrap_or(true) && tight() && {
        crate::blis::trim_local();
        crate::blis::trim_shared();
        tight()
    };
    if small && m.max(n) > 64 && shared.is_none() && upper_width == 0 {
        let (i, j) = if m >= n { ((m / 2).next_multiple_of(16), 0) } else { (0, (n / 2).next_multiple_of(16)) };
        for (i, j, m, n) in [(0, 0, if j == 0 { i } else { m }, if j == 0 { n } else { j }), (i, j, m - i, n - j)] {
            gemm3m(real, None, scratch, [lim, kf], 0, None, Layout::ColMajor, ta, tb, m, n, k, alpha, &a[at(i, 0)..], lda,
                &b[bt(0, j)..], ldb, beta, &mut c[i + j * ldc..], ldc);
        }
        return;
    }
    crate::pool::with_scratch(scratch, |s| {
        if s.len() < len { crate::extend(s, len, zero); }
        let (pa, rest) = s[..len].split_at_mut(3 * sa.min(len));
        let (pb, pc) = rest.split_at_mut(3 * sb.min(len));
        // A single worker converts four interleaved complex entries per step.
        // Leave the global range test and all three real products in this driver.
        #[cfg(target_arch = "x86_64")]
        let vector = prod && !upper && beta == [one, zero] && ta == CTranspose::NoTrans && tb == ta
            && m%4 == 0 && k%4 == 0 && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
            && crate::pool::threads() == 1 && crate::avx2_fma();
        #[cfg(target_arch = "x86_64")]
        let simd_peaks = if vector {
            let b = shared.map_or(b, |(src,_)| &c[src..]);
            // SAFETY: checked f64 type and ISA. Staging reads both full sources before writing C.
            let (ma,mb) = unsafe { (bismuth_ukr_c64_4x1_split(a,lda,m,pa), bismuth_ukr_c64_4x1_split(b,ldb,k,pb)) };
            Some(ma * mb)
        } else { None };
        #[cfg(not(target_arch = "x86_64"))]
        let simd_peaks: Option<T> = None;
        let slow = if let Some(peaks) = simd_peaks { !(peaks * kf <= lim) } else { prod && !(split(big && sa >= 16384, cw(ac, sa), if upper { c } else { a }, lda, ar, ac, ta == CTranspose::ConjTrans, false, pa)
            * split(big && sb >= 16384, cw(bc, sb), shared.map_or(b, |(src,_)| &c[src..]), ldb, br, bc, tb == CTranspose::ConjTrans, upper, pb) * kf <= lim) };
        if slow { return scalar(c) }
        // Every RHS read is complete before we take the writable row slice.
        let c = &mut c[out..];
        if spread && (by_rows || by_cols) {
            // Own all three products of one output rectangle and combine immediately.
            // A 64-row rectangle always stays at least as tall as n. Column pieces
            // have k <= 64, so either direct loop uses one continuous reduction.
            let product = |r: usize, j: usize, h: usize, w: usize, tmp: &mut [T]| {
                for (p, plane) in tmp.chunks_mut(h * w).enumerate() {
                    real(Layout::ColMajor, rt(ta), rt(tb), h, w, k, one, &pa[p * sa + r..][..(k - 1) * ar + h], ar,
                        &pb[p * sb + j * br..][..w * br], br, zero, plane, h);
                }
            };
            let combine = |col: &mut [[T; 2]], j: usize, tmp: &[T]| {
                let (off, len, h) = (j * col.len(), tmp.len() / 3, col.len());
                let (r, i, s) = (&tmp[off..][..h], &tmp[len + off..][..h], &tmp[2 * len + off..][..h]);
                for (((x, &r), &i), &s) in col.iter_mut().zip(r).zip(i).zip(s) { *x = ax(prior(x), r - i, s - r - i) }
            };
            if by_rows {
                let mut cols: Vec<_> = c.chunks_mut(ldc).take(n).map(|col| col[..m].chunks_mut(64)).collect();
                let jobs = pc.chunks_mut(3 * 64 * n).map(move |tmp| {
                    let rows = std::array::from_fn::<_, 64, _>(|j| cols.get_mut(j).and_then(Iterator::next).unwrap_or_default());
                    (tmp, rows)
                });
                each(true, jobs, |q, (tmp, rows)| {
                    product(q * 64, 0, 64, n, tmp);
                    for (j, col) in IntoIterator::into_iter(rows).take(n).enumerate() { combine(col, j, tmp) }
                });
            } else {
                let w = n.div_ceil(crate::pool::threads()).next_multiple_of(4);
                each(true, pc.chunks_mut(3 * m * w).zip(c.chunks_mut(w * ldc)), |q, (tmp, out)| {
                    let width = tmp.len() / (3 * m);
                    product(0, q * w, m, width, tmp);
                    for (j, col) in out.chunks_mut(ldc).take(width).enumerate() { combine(&mut col[..m], j, tmp) }
                });
            }
            return;
        }
        // A wide NN product with 65..128 terms must stay wider than tall
        // to retain its single reduction. If column strips would leave workers
        // idle, keep all columns and distribute whole row tiles of each plane.
        const H: usize = 16;
        if spread && (65..=128).contains(&k) && n > m && m >= 64 && m%H == 0
            && 3*(n/(m+4)) < crate::pool::threads() {
            each(true, pc.chunks_mut(H*n), |q, tile| {
                let (p,r) = (q/(m/H), (q%(m/H))*H);
                real(Layout::ColMajor, rt(ta), rt(tb), H, n, k, one, &pa[p*sa+r..][..(k-1)*ar+H], ar,
                    &pb[p*sb..][..sb], br, zero, tile, H);
            });
            each(true, c.chunks_mut(cn*ldc).take(n.div_ceil(cn)), |q, cols| {
                for (j,col) in cols.chunks_mut(ldc).take(cn.min(n-q*cn)).enumerate() {
                    for (t,x) in col[..m].chunks_mut(H).enumerate() {
                        let j0 = (t*n+q*cn+j)*H;
                        for (l,v) in x.iter_mut().enumerate() {
                            let i = j0+l;
                            let (r,d) = (pc[i],pc[mn+i]);
                            *v = ax(prior(v),r-d,pc[2*mn+i]-r-d);
                        }
                    }
                }
            });
            return
        }
        if spread {
            // Preserve blis::gemm's reduction boundaries. For k=65..128 a wide direct
            // product must stay wider than m (otherwise direct uses 64-term chunks).
            // For k>128 never shrink a packed call to the n<=32 direct path. All pieces
            // except the last have widths divisible by four. Incomplete row tiles rule out the direct path.
            let min = if k > 128 { if m % 8 == 0 { 36 } else { 8 } } else if k > 64 && n > m { (m / 4 + 1) * 4 } else { 4 };
            let parts = (n / min).clamp(1, crate::pool::threads().div_ceil(3));
            let w = n / parts / 4 * 4;
            let jobs = pc.chunks_mut(mn).enumerate().flat_map(|(p, plane)| {
                let (head, tail) = plane.split_at_mut((parts - 1) * w * m);
                head.chunks_mut(w * m).chain(std::iter::once(tail)).enumerate().map(move |(j, x)| (p, j * w, x))
            });
            each(true, jobs, |_, (p, j, x)| real(Layout::ColMajor, rt(ta), rt(tb), m, x.len() / m, k, one,
                &pa[p * sa..][..sa], ar, &pb[p * sb + j * br..][..x.len() / m * br], br, zero, x, m));
        } else if upper_width != 0 {
            // Column group j..j+w needs only the first j+w rows of B. Stop at
            // an original packed k boundary. With q=ceil(k/384), b=ceil(k/q),
            // (p-1)*384 < p*b <= p*384 for 1<=p<=q, so each p*b prefix still
            // has p blocks of depth b. The final group uses all k. Widths and
            // depths exceed 128, never invoking the real skinny direct path.
            for p in 0..3 {
                for j in (0..n).step_by(upper_width) {
                    let w = upper_width.min(n - j);
                    real(Layout::ColMajor, rt(ta), rt(tb), m, w, j + w, one, &pa[p * sa..][..sa], ar,
                        &pb[p * sb + j * br..][..w * br], br, zero, &mut pc[p * mn + j * m..][..w * m], m);
                }
            }
        } else if prod {
            for p in 0..3 { real(Layout::ColMajor, rt(ta), rt(tb), m, n, k, one, &pa[p * sa..][..sa], ar,
                &pb[p * sb..][..sb], br, zero, &mut pc[p * mn..][..mn], m) }
        }
        #[cfg(target_arch = "x86_64")]
        if vector {
            // SAFETY: vector requires AVX2/FMA and T=f64. All three m*n planes have been initialized.
            return unsafe { bismuth_ukr_c64_4x1_join(pc,m,c,ldc,alpha) }
        }
        each(big && mn >= 16384, c.chunks_mut(cn * ldc).take(n.div_ceil(cn)), |q, cc| for jj in 0..cn.min(n - q * cn) {
            let col = &mut cc[jj * ldc..][..m];
            if !prod { for x in col { *x = prior(x) } continue }
            let o = (q * cn + jj) * m;
            let (r, i, s) = (&pc[o..][..m], &pc[mn + o..][..m], &pc[2 * mn + o..][..m]);
            for (((x, &r), &i), &s) in col.iter_mut().zip(r).zip(i).zip(s) {
                *x = ax(prior(x), r - i, s - r - i);
            }
        });
    });
}

/// One meson operator acting on two equal blocks of spin and spatial modes, of total dimension `n = 2h`.
#[derive(Clone, Copy, Debug)]
pub enum MesonOp<'a> {
    /// The `n` real entries of `diag(d)`.
    Diagonal(&'a [f64]),
    /// `[[H, 0], [0, H]]` with `H` complex `h x h` column-major (`h * h` entries).
    Paired(&'a [[f64; 2]]),
    /// `[[0, H], [-H, 0]]` with `H` as in `Paired`.
    Cross(&'a [[f64; 2]]),
}
const CHUNK: usize = 4096; // trace-index elements per final-stage product
#[cfg(target_arch = "x86_64")]
const KS: usize = 1152;
#[cfg(target_arch = "x86_64")]
const GP: usize = 2;
#[cfg(target_arch = "x86_64")]
const NB: usize = 16; // max K slab (3*384), 8-row panels per IC job, operators per batch
#[inline(always)] fn fmax(a: f64, b: f64) -> f64 { if a > b { a } else { b } }
#[inline(always)] fn imbal_pair(re: f64, im: f64) -> bool {
    let (a, b) = (re.abs(), im.abs()); a != 0. && b != 0. && (a > 1e9 * b || b > 1e9 * a)
}
#[inline(always)] fn imbal_slice(xs: &[[f64; 2]]) -> bool {
    let (mr, mi, sw) = xs.iter().fold((0f64, 0f64, false), |(r, i, s), &[a, b]| (fmax(r, a.abs()), fmax(i, b.abs()), s || imbal_pair(a, b)));
    sw || (mr > 0. && mi > 0. && (mr > 1e6 * mi || mi > 1e6 * mr))
}
#[cfg(target_arch = "x86_64")]
#[cold]
#[allow(clippy::too_many_arguments)]
fn meson_fast_4m_job(ap: &[f64], bp: &[f64], spn: usize, ks: usize, kg: usize, rows: usize, m_g: usize, w: usize,
                     sunk: bool, cross: bool, ks0: usize, vw: &mut [&mut [[f64; 2]]]) {
    let mut tile = [0.; GP * 96];
    for blk in 0..2 {
        let (src, a) = if cross { (1 - blk, if blk == 0 { 1. } else { -1. }) } else { (blk, 1.) };
        let b = &bp[src * spn * 18 * ks..];
        for jp in 0..spn {
            for x in 0..rows {
                for (slot, pa_p, pb_p, al, first0) in [(0, 0, 0, 1., true), (0, 1, 1, -1., false), (48, 0, 1, 1., true), (48, 1, 0, 1., false)] {
                    for k0 in (0..ks).step_by(kg) {
                        let kk = kg.min(ks - k0);
                        let (pa, pb) = (&ap[(x * 3 + pa_p) * 8 * ks + 8 * k0..][..8 * kk], &b[(jp * 3 + pb_p) * 6 * ks + 6 * k0..][..6 * kk]);
                        // SAFETY: AVX2/FMA detected; pa has 8kk, pb 6kk doubles; tile[x*96+slot..][..48] is an exclusive 8x6 tile.
                        unsafe { crate::ukr::bismuth_ukr_f64_8x6(kk, pa.as_ptr(), pb.as_ptr(), tile[x * 96 + slot..].as_mut_ptr(), 8, al, (!(first0 && k0 == 0)) as u8 as f64) }
                    }
                }
            }
            let cw = 6.min(w - 6 * jp);
            for (x, v) in tile.chunks_exact(96).enumerate().take(rows) {
                let mr = 8.min(m_g - 8 * x);
                let put = |d: &mut [f64; 2], e: usize| { let val = [a * v[e], a * v[48 + e]]; if ks0 == 0 { *d = val } else { d[0] += val[0]; d[1] += val[1] } };
                if sunk { for jj in 0..cw { for (i, d) in vw[(6 * jp + jj) * 2 + blk][8 * x..][..mr].iter_mut().enumerate() { put(d, 8 * jj + i) } } }
                else { for i in 0..mr { for (jj, d) in vw[blk * m_g + 8 * x + i][6 * jp..][..cw].iter_mut().enumerate() { put(d, 8 * jj + i) } } }
            }
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn zgemm4m(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f64, a: &[[f64; 2]], lda: usize, b: &[[f64; 2]], ldb: usize, c: &mut [[f64; 2]], ldc: usize) {
    let split = |x: &[[f64; 2]], ld: usize, rows: usize, cols: usize| {
        let (mut r, mut i) = (Vec::with_capacity(rows * cols), Vec::with_capacity(rows * cols));
        for col in x.chunks(ld).take(cols) { for &[re, im] in &col[..rows] { r.push(re); i.push(im) } }
        (r, i)
    };
    let ((ar, ai), (br, bi)) = (split(a, lda, if ta { k } else { m }, if ta { m } else { k }), split(b, ldb, if tb { n } else { k }, if tb { k } else { n }));
    let (ta_r, tb_r, la, lb) = (if ta { Transpose::Trans } else { Transpose::NoTrans }, if tb { Transpose::Trans } else { Transpose::NoTrans }, if ta { k } else { m }, if tb { n } else { k });
    let (mut cr, mut ci) = (vec![0.; m * n], vec![0.; m * n]);
    crate::gemm_f64(Layout::ColMajor, ta_r, tb_r, m, n, k, alpha, &ar, la, &br, lb, 0., &mut cr, m);
    crate::gemm_f64(Layout::ColMajor, ta_r, tb_r, m, n, k, -alpha, &ai, la, &bi, lb, 1., &mut cr, m);
    crate::gemm_f64(Layout::ColMajor, ta_r, tb_r, m, n, k, alpha, &ar, la, &bi, lb, 0., &mut ci, m);
    crate::gemm_f64(Layout::ColMajor, ta_r, tb_r, m, n, k, alpha, &ai, la, &br, lb, 1., &mut ci, m);
    for j in 0..n { for i in 0..m { c[j * ldc + i] = [cr[j * m + i], ci[j * m + i]] } }
}
/// Fast stage 1 (private), BLIS order per batch of at most NB `Paired`/`Cross` operators: JC slabs of NC columns, one PC block of the
/// whole depth h, shared 3M B planes of both banks packed once per JC slab, then IC jobs per (operator, 16 rows of H) pack A once at
/// depth h and run JR/IR over both row blocks. Each output tile runs the real driver's balanced K groups (at most 384, beta 0, then 1)
/// in ascending k into a small job-local tile array and the same job combines it at once, storing into its own disjoint slices of the
/// operator's `dst` (`U = op F` for sinks, `W = (op R)^T` for sources), so no large partial-product scratch exists and no separate
/// scatter pass runs over cold memory: bit for bit what two serial [`zgemm`] calls give. Returns false, `ops` unspecified, if any
/// entry read is NaN or above 1e100 (the caller reruns MC1; only uncommitted workspace is touched early, `dst` is rewritten there).
/// Batches never mix sides (sinks, then sources, original order kept), so each packs only its own bank into two sets of `bp`. With
/// dense operators on one side only it returns false (general path). Caller: AVX2/FMA and h >= 64; a last panel of fewer than 8 rows
/// is filled with zeros. The shared `bp` (at most 11 MiB, excluding views) is freed on return. Each job uses at most 432 KiB of A
/// planes and a 2.3 KB tile array. The shared thread-local S64 buffer can retain more.
#[cfg(target_arch = "x86_64")]
fn meson_fast(h: usize, n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
              ops: &mut [[f64; 2]]) -> bool {
    use {std::sync::atomic::{AtomicBool, Ordering::Relaxed}, self::MesonOp::{Cross, Paired}};
    let (s, np, bad) = (sink.len(), h.div_ceil(8), AtomicBool::new(false));
    let (ng, ks_max) = (np.div_ceil(GP), h.min(KS));
    let nc = n.div_ceil(n.div_ceil(((11 << 20) / (48 * ks_max)).clamp(120, 408) / 6 * 6)).div_ceil(6) * 6;
    let (mut meta, mut dsts) = (vec![], vec![]);
    for (q, d) in ops.chunks_mut(n * n).enumerate() { // sinks first, then sources
        let op = if q < s { sink[q] } else { source[q - s] };
        if let Paired(m) | Cross(m) = op { meta.push((q < s, matches!(op, Cross(_)), m)); dsts.push(d) }
    }
    let split = meta.partition_point(|m| m.0); // sinks first: batches never mix sides, so each packs one bank
    if split == 0 || split == meta.len() { return false } // one side only: the general path checks both propagators
    let mut bp = vec![0.; 2 * (nc / 6) * 18 * ks_max]; // set half of the batch's side, panel jp, plane, (l, jj) at 6l + jj
    let (dl, dr) = dsts.split_at_mut(split);
    for (meta, dsts) in meta[..split].chunks(NB).zip(dl.chunks_mut(NB)).chain(meta[split..].chunks(NB).zip(dr.chunks_mut(NB))) {
        let bank = if meta[0].0 { forward } else { reverse };
        for (ks0, j0) in (0..h).step_by(KS).flat_map(|ks0| (0..n).step_by(nc).map(move |j0| (ks0, j0))) {
            let (ks, w, spn) = (KS.min(h - ks0), nc.min(n - j0), nc.min(n - j0).div_ceil(6));
            let kg = ks.div_ceil(ks.div_ceil(384));
            // Per IC job, its exclusive part of this slab of dst: sink [2 * column + block] = its rows, source [m_g * block + row] = the slab columns.
            let mut views: Vec<Vec<&mut [[f64; 2]]>> = (0..meta.len() * ng)
                .map(|q| Vec::with_capacity(if meta[q / ng].0 { 2 * w } else { 2 * (8 * GP).min(h - q % ng * 8 * GP) })).collect();
            for (o, d) in dsts.iter_mut().enumerate() {
                if meta[o].0 { for col in d[j0 * n..][..w * n].chunks_mut(n) { for blk in col.chunks_mut(h) {
                    for (g, band) in blk.chunks_mut(8 * GP).enumerate() { views[o * ng + g].push(band) }
                } } } else { for (i, col) in d.chunks_mut(n).enumerate() { views[o * ng + i % h / (8 * GP)].push(&mut col[j0..][..w]) } }
            }
            let mut bmax = vec![(0f64, 0f64, false); 2 * spn];
            each(true, bp[..2 * spn * 18 * ks].chunks_mut(18 * ks).zip(&mut bmax), |q, (pan, bm)| { // pack B for this slab
                let (m, r0, jp) = (bank, q / spn * h + ks0, q % spn);
                for jj in 0..6 { for l in 0..ks { // missing columns of the last panel are zero
                    let [re, im] = if j0 + 6 * jp + jj < n { m[r0 + l + n * (j0 + 6 * jp + jj)] } else { [0.; 2] };
                    if !(re.abs() <= 1e100 && im.abs() <= 1e100) { bad.store(true, Relaxed) }
                    (pan[6 * l + jj], pan[6 * ks + 6 * l + jj], pan[12 * ks + 6 * l + jj]) = (re, im, re + im);
                } }
                let (mut mr, mut mi, mut sw) = (0f64, 0f64, false);
                for (&r, &im) in pan[..6 * ks].iter().zip(&pan[6 * ks..12 * ks]) {
                    mr = fmax(mr, r.abs()); mi = fmax(mi, im.abs()); sw |= imbal_pair(r, im);
                }
                *bm = (mr, mi, sw);
            });
            if bad.load(Relaxed) { return false } // a miss: stop before any dst store
            let bp = &bp[..2 * spn * 18 * ks];
            let (bmr, bmi, bsw) = bmax.iter().fold((0f64, 0f64, false), |(r, i, s), &(a, b, w)| (fmax(r, a), fmax(i, b), s || w));
            let use4m_b = bsw || (bmr > 0. && bmi > 0. && (bmr > 1e6 * bmi || bmi > 1e6 * bmr));
            each(true, views.iter_mut(), |q, vw| { // IC job: operator q / ng, rows g * 16.. of H
                let ((sunk, cross, hm), g) = (meta[q / ng], q % ng);
                let (rows, m_g) = (GP.min(np - g * GP), (8 * GP).min(h - g * 8 * GP));
                crate::pool::with_scratch(&S64, |ap| {
                    let mut ok = true; // A planes: panel x, plane p, (l, i) at (x * 3 + p) * 8ks + 8l + i
                    if ap.len() < 24 * GP * ks { ap.resize(24 * GP * ks, 0.) }
                    for x in 0..rows {
                        let mr = 8.min(m_g - 8 * x);
                        for l in 0..ks {
                            let o = x * 24 * ks + 8 * l;
                            for (i, &[re, im]) in hm[(ks0 + l) * h + g * 8 * GP + 8 * x..][..mr].iter().enumerate() {
                                ok &= re.abs() <= 1e100 && im.abs() <= 1e100;
                                (ap[o + i], ap[o + 8 * ks + i], ap[o + 16 * ks + i]) = (re, im, re + im);
                            }
                            for i in mr..8 { (ap[o + i], ap[o + 8 * ks + i], ap[o + 16 * ks + i]) = (0., 0., 0.) }
                        }
                    }
                    bad.fetch_or(!ok, Relaxed);
                    if !ok { return } // nothing of this job is stored
                    let use4m = use4m_b || {
                        let (mut mr, mut mi, mut sw) = (0f64, 0f64, false);
                        for x in 0..rows {
                            for (&r, &im) in ap[x * 24 * ks..][..8 * ks].iter().zip(&ap[x * 24 * ks + 8 * ks..][..8 * ks]) {
                                mr = fmax(mr, r.abs()); mi = fmax(mi, im.abs()); sw |= imbal_pair(r, im);
                            }
                        }
                        sw || (mr > 0. && mi > 0. && (mr > 1e6 * mi || mi > 1e6 * mr))
                    };
                    if use4m { meson_fast_4m_job(&ap, bp, spn, ks, kg, rows, m_g, w, sunk, cross, ks0, vw); return }
                    let mut tile = [0.; GP * 144]; // panel jp: x, plane p, 8 x 6 tile at (x * 3 + p) * 48; every tile is written (beta 0) before it is read
                    for blk in 0..2 { // Cross swaps the two row blocks and negates the second one
                        let (src, a) = if cross { (1 - blk, if blk == 0 { 1. } else { -1. }) } else { (blk, 1.) };
                        let b = &bp[src * spn * 18 * ks..];
                        for jp in 0..spn {
                            for p in 0..3 { for x in 0..rows { for k0 in (0..ks).step_by(kg) {
                                let kk = kg.min(ks - k0);
                                let (pa, pb) = (&ap[(x * 3 + p) * 8 * ks + 8 * k0..][..8 * kk], &b[(jp * 3 + p) * 6 * ks + 6 * k0..][..6 * kk]);
                                let t = &mut tile[(x * 3 + p) * 48..][..48];
                                // SAFETY: AVX2/FMA detected by the caller. pa holds 8kk and pb 6kk doubles (checked slices), t is an
                                // exclusive 8x6 block with ldc 8. k0 > 0 accumulates onto the first group; beta 0 never reads it.
                                unsafe { crate::ukr::bismuth_ukr_f64_8x6(kk, pa.as_ptr(), pb.as_ptr(), t.as_mut_ptr(), 8, 1., (k0 > 0) as u8 as f64) }
                            } } }
                            let cw = 6.min(w - 6 * jp); // the last panel of a slab can hold fewer than 6 real columns
                            for (x, v) in tile.chunks_exact(144).enumerate().take(rows) {
                                let mr = 8.min(m_g - 8 * x);
                                let z = |e: usize| { // planes (p1, p2, p3) -> (re, im), stored straight to dst
                                    let (re, im) = (v[e] - v[48 + e], v[96 + e] - v[e] - v[48 + e]);
                                    [0. + (a * re - 0. * im), 0. + (a * im + 0. * re)]
                                };
                                let put = |d: &mut [f64; 2], e: usize| { let val = z(e); if ks0 == 0 { *d = val } else { d[0] += val[0]; d[1] += val[1] } };
                                if sunk { for jj in 0..cw { for (i, d) in vw[(6 * jp + jj) * 2 + blk][8 * x..][..mr].iter_mut().enumerate() { put(d, 8 * jj + i) } } }
                                else { for i in 0..mr { for (jj, d) in vw[blk * m_g + 8 * x + i][6 * jp..][..cw].iter_mut().enumerate() { put(d, 8 * jj + i) } } }
                            }
                        }
                    }
                });
            });
        }
    }
    !bad.into_inner()
}
/// MC3 (private) trace product `p[i + s * j] = sum over x < len of u[x + ld * i] * w[x + ld * j]`, bit for bit the serial Trans/NoTrans
/// [`zgemm`] (alpha 1, beta 0) on finite data: K in TILE parts, in each the real driver's balanced K groups (at most 384), 3M planes of
/// 8-row (U) and 6-column (W) panels packed straight from the banks, absent lanes zero, private 8 x 6 tiles kept across the groups
/// (beta 0, then 1), one recombination per part onto +0 sums and, for two parts, zgemm's unit epilogue. Returns false, `p` untouched,
/// off its shape (AVX2/FMA, s and t in 8..=32, len in 256..=CHUNK) or if a component read is NaN or above 1e145 in magnitude: accepted
/// plane products stay below 4e290 * 4096 < MAX / 8, where zgemm takes this route too. Scratch is S64, released before returning.
#[cfg(target_arch = "x86_64")]
fn meson_trace(s: usize, t: usize, len: usize, u: &[[f64; 2]], w: &[[f64; 2]], ld: usize, p: &mut [[f64; 2]]) -> bool {
    trace_with(s, t, len, u, w, ld, p, None, None)
}
#[cfg(target_arch = "x86_64")]
struct Lead<'a, 'b> { n: usize, c0: usize, sink: &'a [MesonOp<'b>], source: &'a [MesonOp<'b>], forward: &'a [[f64; 2]], reverse: &'a [[f64; 2]] }
/// Fills lane `k` of `dg` (384 apart) with trace entries `xs..xs + kk` of the block `ops[k]` stores on the dense path, the same
/// products: `U = d[x % n] F[x]` (`sunk`), `W = d[x / n] R[x % n * n + x / n]`. Runs down one column at a time, one division per call.
#[cfg(target_arch = "x86_64")]
fn diag_lanes(sunk: bool, ops: &[MesonOp<'_>], m: &[[f64; 2]], n: usize, xs: usize, kk: usize, dg: &mut [[f64; 2]]) {
    let (mut col, mut row, mut l) = (xs / n, xs % n, 0);
    while l < kk {
        let run = (kk - l).min(n - row);
        for (op, lane) in ops.iter().zip(dg.chunks_mut(384)) {
            let MesonOp::Diagonal(d) = *op else { unreachable!("only leading Diagonal operators are generated") };
            let lane = &mut lane[l..][..run];
            if sunk { for ((o, x), w) in lane.iter_mut().zip(&m[col * n + row..][..run]).zip(&d[row..][..run]) { *o = [w * x[0], w * x[1]] } }
            else { for (o, x) in lane.iter_mut().zip(m[row * n + col..].iter().step_by(n)) { *o = [d[col] * x[0], d[col] * x[1]] } }
        }
        (l, row, col) = (l + run, 0, col + 1);
    }
}
/// With a leading diagonal group, `u` and `w` begin at the first stored operator. Every sum keeps its original order.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn trace_with(s: usize, t: usize, len: usize, u: &[[f64; 2]], w: &[[f64; 2]], ld: usize, p: &mut [[f64; 2]], lead: Option<&Lead>, norms: Option<&Mutex<Vec<[f64; 4]>>>) -> bool {
    static Z: [[f64; 2]; 384] = [[0.; 2]; 384]; // what the lanes past the last operator read
    let min_len = if lead.is_some() { 1 } else { 256 };
    if !((8..=32).contains(&s) && (8..=32).contains(&t) && (min_len..=CHUNK).contains(&len)
        && crate::avx2_fma()) { return false }
    let (sp, tp, (ds, dt), mut loc) = (s.div_ceil(8), t.div_ceil(6), lead.map_or((0, 0), |e| (e.sink.len(), e.source.len())), [[0f64; 4]; 64]);
    crate::pool::with_scratch(&S64, |sc| {
        let need = 1152 * (8 * sp + 6 * tp) + 240 * sp * tp + if lead.is_some() { 6144 } else { 0 }; // one K group of U and W planes, per tile 3 planes and (re, im) sums, 8 lanes
        if sc.len() < need { sc.resize(need, 0.) }
        let (ap, rest) = sc[..need].split_at_mut(9216 * sp);
        let (bp, rest) = rest.split_at_mut(6912 * tp);
        let (tiles, dg) = rest.split_at_mut(240 * sp * tp);
        let (tiles, dg, mut ok) = (tiles.as_chunks_mut::<240>().0, dg.as_chunks_mut::<2>().0, true);
        for part in (0..len).step_by(TILE) {
            let kp = TILE.min(len - part);
            let kg = kp.div_ceil(kp.div_ceil(384));
            for k0 in (0..kp).step_by(kg) {
                let (kk, x0) = (kg.min(kp - k0), part + k0);
                for (q, pan) in bp[..18 * kk * tp].chunks_mut(18 * kk).enumerate() { // panel q, plane c, (l, j) at 6 * (c * kk + l) + j
                    if let Some(e) = lead.filter(|_| 6 * q < dt) { diag_lanes(false, &e.source[6 * q..dt.min(6 * q + 6)], e.reverse, e.n, e.c0 + x0, kk, dg) }
                    let ln: [&[[f64; 2]]; 6] = std::array::from_fn(|j| if 6 * q + j < dt { &dg[384 * j..][..kk] }
                        else if 6 * q + j < t { &w[x0 + ld * (6 * q + j - dt)..][..kk] } else { &Z[..kk] });
                    let (re, rest) = pan.as_chunks_mut::<6>().0.split_at_mut(kk);
                    let (im, sum) = rest.split_at_mut(kk);
                    for (l, ((re, im), sum)) in re.iter_mut().zip(&mut *im).zip(sum).enumerate() {
                        let v: [[f64; 2]; 6] = std::array::from_fn(|j| ln[j][l]);
                        for j in 0..6 { ok &= (v[j][0].abs() <= 1e145) & (v[j][1].abs() <= 1e145); (re[j], im[j], sum[j]) = (v[j][0], v[j][1], v[j][0] + v[j][1]) }
                    }
                    if norms.is_some() {
                        let (mut rl, mut rm, mut il, mut im_) = ([0f64; 6], [0f64; 6], [0f64; 6], [0f64; 6]);
                        for (r, imv) in re.iter().zip(im.iter()) {
                            for j in 0..6 { let (ar, ai) = (r[j].abs(), imv[j].abs()); rl[j] += ar; rm[j] = fmax(rm[j], ar); il[j] += ai; im_[j] = fmax(im_[j], ai); }
                        }
                        for j in 0..6.min(t - 6 * q) { let m = &mut loc[s + 6 * q + j]; m[0] += rl[j]; m[1] = fmax(m[1], rm[j]); m[2] += il[j]; m[3] = fmax(m[3], im_[j]); }
                    }
                }
                for (q, pan) in ap[..24 * kk * sp].chunks_mut(24 * kk).enumerate() { // panel q, plane c, (l, i) at 8 * (c * kk + l) + i
                    if let Some(e) = lead.filter(|_| 8 * q < ds) { diag_lanes(true, &e.sink[8 * q..ds.min(8 * q + 8)], e.forward, e.n, e.c0 + x0, kk, dg) }
                    let ln: [&[[f64; 2]]; 8] = std::array::from_fn(|i| if 8 * q + i < ds { &dg[384 * i..][..kk] }
                        else if 8 * q + i < s { &u[x0 + ld * (8 * q + i - ds)..][..kk] } else { &Z[..kk] });
                    let (re, rest) = pan.as_chunks_mut::<8>().0.split_at_mut(kk);
                    let (im, sum) = rest.split_at_mut(kk);
                    for (l, ((re, im), sum)) in re.iter_mut().zip(&mut *im).zip(sum).enumerate() {
                        let v: [[f64; 2]; 8] = std::array::from_fn(|i| ln[i][l]);
                        for i in 0..8 { ok &= (v[i][0].abs() <= 1e145) & (v[i][1].abs() <= 1e145); (re[i], im[i], sum[i]) = (v[i][0], v[i][1], v[i][0] + v[i][1]) }
                    }
                    if norms.is_some() {
                        let (mut rl, mut rm, mut il, mut im_) = ([0f64; 8], [0f64; 8], [0f64; 8], [0f64; 8]);
                        for (r, imv) in re.iter().zip(im.iter()) {
                            for i in 0..8 { let (ar, ai) = (r[i].abs(), imv[i].abs()); rl[i] += ar; rm[i] = fmax(rm[i], ar); il[i] += ai; im_[i] = fmax(im_[i], ai); }
                        }
                        for i in 0..8.min(s - 8 * q) { let m = &mut loc[8 * q + i]; m[0] += rl[i]; m[1] = fmax(m[1], rm[i]); m[2] += il[i]; m[3] = fmax(m[3], im_[i]); }
                    }
                }
                if !ok { return false } // out of range: nothing was published
                for c in 0..3 { for (q, tile) in tiles.iter_mut().enumerate() { // plane c, tile q: W panel q / sp (JR), U panel q % sp (IR)
                    let (pa, pb) = (&ap[(q % sp * 3 + c) * 8 * kk..][..8 * kk], &bp[(q / sp * 3 + c) * 6 * kk..][..6 * kk]);
                    // SAFETY: AVX2/FMA detected above. pa holds 8kk and pb 6kk packed doubles (checked slices), and tile[48c..][..48] is
                    // an exclusive 8x6 block with ldc 8. k0 > 0 accumulates onto this part's earlier groups; beta 0 never reads it.
                    unsafe { crate::ukr::bismuth_ukr_f64_8x6(kk, pa.as_ptr(), pb.as_ptr(), tile[48 * c..][..48].as_mut_ptr(), 8, 1., (k0 > 0) as u8 as f64) }
                } }
            }
            for v in tiles.iter_mut() { for e in 0..48 { // this part's planes (p1, p2, p3) join the (re, im) sums, +0 before the first
                let (re, im, old) = (v[e] - v[48 + e], v[96 + e] - v[e] - v[48 + e], if part == 0 { [0.; 2] } else { [v[144 + e], v[192 + e]] });
                (v[144 + e], v[192 + e]) = (old[0] + (1. * re - 0. * im), old[1] + (1. * im + 0. * re));
            } }
        }
        for (x, o) in p[..s * t].iter_mut().enumerate() { // publish only the live cells; two parts take zgemm's epilogue
            let (v, e) = (&tiles[x / s / 6 * sp + x % s / 8], x / s % 6 * 8 + x % s % 8);
            *o = if len > TILE { [0. + (1. * v[144 + e] - 0. * v[192 + e]), 0. + (1. * v[192 + e] + 0. * v[144 + e])] } else { [v[144 + e], v[192 + e]] };
        }
        if let Some(nm) = norms { let mut g = nm.lock().unwrap(); for (d, a) in g.iter_mut().zip(&loc[..s + t]) { d[0] += a[0]; d[1] = fmax(d[1], a[1]); d[2] += a[2]; d[3] = fmax(d[3], a[3]); } }
        true
    })
}
/// Compute the connected meson table `out[i + sink.len() * j] = -Tr((sink[i] * forward) * (source[j] * reverse))` for every sink `i`
/// and source `j`, full complex (no conjugation, no factor 2). `forward` and `reverse` are `n x n` complex column-major.
/// Each operator is applied once (`U_i = sink_i F`, `W_j = (source_j R)^T`, using [`zgemm`] or row scaling), then
/// every pair is one dot over the `n^2` trace index in chunks of at most 4096 elements,
/// summed in increasing chunk order. Floating-point results can differ from a single continuous dot.
///
/// For multiple analyses of the same checked output, see [`MesonTable`].
///
/// Entries that cancel severely against their norm bounds are summed again exactly over the rounded products
/// `U_i` and `W_j`. The imaginary part is exactly zero where finite inputs satisfy `reverse = g forward^H g`
/// entry for entry, with `g` the identity or `diag(1, -1)` on the two blocks, and the operator pair has matching
/// symmetry under `g`. Other entries still have the componentwise rounding limits of three-product complex
/// multiplication.
///
/// `work` is caller-owned scratch, grown only (never shrunk) to at most `(sink.len() + source.len()) * n^2 + ceil(n^2 / 4096) *
/// sink.len() * source.len()` elements (16 bytes each); when the fast path below generates `ds` leading sink and `dt` leading
/// source `Diagonal` operators during the trace instead of storing them, `ds + dt` fewer blocks of `n^2` can suffice. Its contents
/// on entry and return are unspecified. Empty banks still require valid inputs and leave the output untouched.
///
/// The packed path requires AVX2/FMA, 4+ threads, `n >= 128` and at least eight operators per bank.
/// Shared packed panels use at most 11 MiB excluding output views. Each worker uses up to 432 KiB of packed
/// operator planes and a 2.25 KiB tile buffer. Reusable worker scratch can retain more capacity.
///
/// # Panics
/// If `n` is zero or odd, `forward` or `reverse` is not exactly `n * n` long, a `Diagonal` is not `n` long, a `Paired` or
/// `Cross` is not `(n / 2)^2` long, `out.len() != sink.len() * source.len()`, or any size computation overflows `usize`.
pub fn meson_correlators(n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
                         work: &mut Vec<[f64; 2]>, out: &mut [[f64; 2]]) {
    let _timer = crate::monitor::enter("meson_correlators");
    use self::MesonOp::{Cross, Diagonal, Paired};
    assert!(n > 0 && n % 2 == 0, "meson_correlators: n = {} must be even and positive", n);
    let (h, nn, (s, t)) = (n / 2, n.checked_mul(n).expect("n * n overflows"), (sink.len(), source.len()));
    assert!(forward.len() == nn && reverse.len() == nn, "meson_correlators: forward and reverse must hold n * n entries");
    for op in sink.iter().chain(source) {
        let (len, want) = match *op { Diagonal(d) => (d.len(), n), Paired(m) | Cross(m) => (m.len(), h * h) };
        assert!(len == want, "meson_correlators: operator has {} entries, expected {}", len, want);
    }
    let pairs = s.checked_mul(t).filter(|&p| p == out.len()).expect("meson_correlators: out.len() != sink.len() * source.len()");
    let ops = (s + t).checked_mul(nn).expect("operator scratch size overflows");
    let need = nn.div_ceil(CHUNK).checked_mul(pairs).and_then(|p| p.checked_add(ops)).expect("scratch size overflows");
    if pairs == 0 { return; }
    // Packed tiled meson path: >= 4 threads, any h >= 64 (arbitrary even/odd block size), AVX2/FMA.
    #[cfg(target_arch = "x86_64")]
    const COMPACT_THREADS: usize = 4;
    #[cfg(target_arch = "x86_64")]
    const FAST_THREADS: usize = 4;
    #[cfg(target_arch = "x86_64")]
    let (threads, avx) = (crate::pool::threads(), crate::avx2_fma());
    #[cfg(target_arch = "x86_64")]
    let guard = h >= 64 && avx; // shared by both thresholds
    #[cfg(target_arch = "x86_64")]
    let wide = threads >= FAST_THREADS && guard;
    #[cfg(target_arch = "x86_64")]
    if threads >= COMPACT_THREADS && guard && meson_compact(n, sink, source, forward, reverse, work, out) { return } // MC6; on a decline nothing was written to out
    grow_meson(work, need);
    let (ops, parts) = work[..need].split_at_mut(ops);
    let big = s.saturating_add(t).saturating_mul(nn) >= 1 << 14; // below this the pool costs more than it saves
    // MC2b: 4+ threads, both banks >= 8 operators, h >= 64: one packed schedule, any range miss reruns MC1.
    #[cfg(target_arch = "x86_64")]
    let fast = wide && s >= 8 && t >= 8 && meson_fast(h, n, sink, source, forward, reverse, ops);
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;
    let use4m_gen = !fast && (imbal_slice(forward) || imbal_slice(reverse)
        || sink.iter().chain(source).any(|op| match *op { Paired(m) | Cross(m) => imbal_slice(m), Diagonal(_) => false }));
    each(big, ops.chunks_mut(nn), |q, dst| { // sink blocks U_i = A F, then source blocks W_j = (B R)^T, in place
        let (op, sunk) = if q < s { (sink[q], true) } else { (source[q - s], false) };
        match op {
            Diagonal(d) => for (k, o) in dst.iter_mut().enumerate() {
                let (x, w) = if sunk { (forward[k], d[k % n]) } else { (reverse[k % n * n + k / n], d[k / n]) };
                *o = [w * x[0], w * x[1]];
            },
            Paired(_) | Cross(_) if fast => {} // written by meson_fast
            Paired(m) | Cross(m) => for blk in 0..2 { // Cross swaps the two row blocks and negates the second one
                let (src, alpha) = if matches!(op, Cross(_)) { (1 - blk, if blk == 0 { 1. } else { -1. }) } else { (blk, 1.) };
                if use4m_gen {
                    if sunk { zgemm4m(false, false, h, n, h, alpha, m, h, &forward[src * h..], n, &mut dst[blk * h..], n) }
                    else { zgemm4m(true, true, n, h, h, alpha, &reverse[src * h..], n, m, h, &mut dst[blk * n * h..], n) }
                } else if sunk { zgemm(Layout::ColMajor, CTranspose::NoTrans, CTranspose::NoTrans, h, n, h, [alpha, 0.], m, h,
                                &forward[src * h..], n, [0.; 2], &mut dst[blk * h..], n) }
                else { zgemm(Layout::ColMajor, CTranspose::Trans, CTranspose::Trans, n, h, h, [alpha, 0.], &reverse[src * h..], n,
                             m, h, [0.; 2], &mut dst[blk * n * h..], n) }
            },
        }
    });
    let (u, w) = (&*ops).split_at(s * nn);
    each(big, parts.chunks_mut(pairs), |q, p| { // partial[i + s * j] = sum over this chunk of U_i[x] * W_j[x]
        let (c0, len) = (q * CHUNK, CHUNK.min(nn - q * CHUNK));
        #[cfg(target_arch = "x86_64")]
        if n >= 256 && meson_trace(s, t, len, &u[c0..], &w[c0..], nn, p) { return } // MC3; when it declines, p is untouched
        zgemm(Layout::ColMajor, CTranspose::Trans, CTranspose::NoTrans, s, t, len, [1., 0.], &u[c0..], nn, &w[c0..], nn, [0.; 2], p, s);
    });
    fold(parts, out);
    let norms: Vec<[f64; 4]> = ops.chunks(nn).map(|b| b.iter().fold([0.; 4], |mut m, &[r, i]| {
        let (ar, ai) = (r.abs(), i.abs()); m[0] += ar; m[1] = fmax(m[1], ar); m[2] += ai; m[3] = fmax(m[3], ai); m
    })).collect();
    verify_cancelled(n, sink, source, forward, reverse, ops, 0, 0, &norms, out);
}
/// Whether `b[i, j] = sign * conj(a[j, i])` holds exactly for finite `n x n` column-major matrices. `sign` is `same`
/// inside the two diagonal half blocks and `cross` outside them. Stops early once any entry differs.
fn is_signed_adjoint(n: usize, a: &[[f64; 2]], b: &[[f64; 2]], same: f64, cross: f64) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    const BAND: usize = 16;
    let holds = AtomicBool::new(true);
    let big = n * n >= 1 << 14 && crate::pool::threads() > 1;
    each(big, (0..n).step_by(BAND), |_, start| {
        for i in 0..n {
            if !holds.load(Relaxed) {
                return;
            }
            for j in start..(start + BAND).min(n) {
                let sign = if (i < n / 2) == (j < n / 2) {
                    same
                } else {
                    cross
                };
                let ([re, im], y) = (a[j + n * i], b[i + n * j]);
                if !(re.is_finite() && im.is_finite() && y == [sign * re, -sign * im]) {
                    return holds.store(false, Relaxed);
                }
            }
        }
    });
    holds.into_inner()
}

/// Marks the pairs `i + s * j` whose trace `T = Tr(A F B R)` is proven real by exact symmetry of the inputs.
///
/// Let `R = g F^H g` with `g = I` or `g = diag(1, -1)` on the two blocks (gamma5 in the chiral basis). Then
/// `conj(T) = Tr(R^H B^H F^H A^H) = Tr((g A^H g) F (g B^H g) R)`. If `g A^H g = c A` and `g B^H g = c B` for the
/// same `c = 1` or `c = -1`, then `conj(T) = T`. Equality is tested on every entry, without any tolerance.
fn proven_real(
    n: usize,
    sink: &[MesonOp<'_>],
    source: &[MesonOp<'_>],
    forward: &[[f64; 2]],
    reverse: &[[f64; 2]],
) -> Vec<bool> {
    let (s, h) = (sink.len(), n / 2);
    let mut real = vec![false; s * source.len()];
    let [plain, gamma5] = [1., -1.].map(|cross| is_signed_adjoint(n, forward, reverse, 1., cross));
    if !plain && !gamma5 {
        return real;
    }
    // For each operator: is its diagonal or block H exactly [Hermitian, anti-Hermitian]?
    let symmetry: Vec<[bool; 2]> = sink
        .iter()
        .chain(source)
        .map(|op| match *op {
            MesonOp::Diagonal(d) => [d.iter().all(|x| x.is_finite()), false],
            MesonOp::Paired(m) | MesonOp::Cross(m) => {
                [1., -1.].map(|c| is_signed_adjoint(h, m, m, c, c))
            }
        })
        .collect();
    // Cross = [[0, H], [-H, 0]] has g A^H g = c A when H^H = c H under gamma5, but when H^H = -c H under I.
    let class = |q: usize, g5: bool| {
        let op = if q < s { &sink[q] } else { &source[q - s] };
        let [hermitian, anti] = symmetry[q];
        if matches!(op, MesonOp::Cross(_)) && !g5 {
            [anti, hermitian]
        } else {
            [hermitian, anti]
        }
    };
    for (x, proven) in real.iter_mut().enumerate() {
        *proven = IntoIterator::into_iter([(plain, false), (gamma5, true)])
            .any(|(holds, g5)| {
                let (a, b) = (class(x % s, g5), class(s + x / s, g5));
                holds && (a[0] && b[0] || a[1] && b[1])
            });
    }
    real
}

/// Structural cancellation verifier: checks every (sink, source) pair against overflow-free (L1, max) bounds for Re, Im,
/// and 3M cross-talk. Any entry whose Re or Im cancelled below 1e-11 of its bound is recomputed via exact Kulisch `inverse_dot`
/// over the 4M-safe `U_i, W_j` (on-the-fly for leading compact `Diagonal` ops, stored in `ops` for all others).
/// Both components are recomputed once the complex magnitude drops to `cbrt(eps)` of the bound, where ordinary
/// summation may keep only about two thirds of the digits. [`proven_real`] entries get an exact zero instead of a sum.
#[allow(clippy::too_many_arguments)]
fn verify_cancelled(n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
                    ops: &[[f64; 2]], ds: usize, dt: usize, norms: &[[f64; 4]], out: &mut [[f64; 2]]) {
    let (s, nn) = (sink.len(), n * n);
    let get = |sunk: bool, idx: usize, k: usize| -> [f64; 2] {
        let (op, lead, base) = if sunk { (sink[idx], ds, 0) } else { (source[idx], dt, s - ds) };
        if idx < lead {
            let MesonOp::Diagonal(d) = op else { unreachable!() };
            let (x, w) = if sunk { (forward[k], d[k % n]) } else { (reverse[k % n * n + k / n], d[k / n]) };
            [w * x[0], w * x[1]]
        } else { ops[(base + idx - lead) * nn + k] }
    };
    let (real, severe_ratio) = (proven_real(n, sink, source, forward, reverse), f64::EPSILON.cbrt());
    // Entries are independent. Each exact sum still consumes its products in the original order on one thread.
    let big = nn >= CHUNK && out.len() > 1 && crate::pool::threads() > 1;
    each(big, out.iter_mut(), |x, o| {
        let (i, j) = (x % s, x / s);
        let ([url, urm, uil, uim], [wrl, wrm, wil, wim]) = (norms[i], norms[s + j]);
        let bre = (url * wrm).min(urm * wrl) + (uil * wim).min(uim * wil);
        let bim = (url * wim).min(urm * wil) + (uil * wrm).min(uim * wrl);
        let b3 = fmax(bre, bim);
        if real[x] && o[1].is_finite() {
            o[1] = 0.;
        }
        let severe = o[0].hypot(o[1]) <= severe_ratio * b3;
        if o[0].is_finite() && bre > 0. && (severe || o[0].abs() <= 1e-11 * bre) {
            let re = crate::cholesky::inverse_dot((0..nn).flat_map(|k| { let (u, w) = (get(true, i, k), get(false, j, k)); [(u[0], w[0]), (-u[1], w[1])] }), 1.0);
            if re.is_finite() && (re != 0. || o[0] != 0.) { o[0] = re }
        }
        if !real[x]
            && o[1].is_finite()
            && bim > 0.
            && (severe || o[1].abs() <= 1e-11 * bim || o[1].abs() <= 1e-11 * b3)
        {
            let im = crate::cholesky::inverse_dot((0..nn).flat_map(|k| { let (u, w) = (get(true, i, k), get(false, j, k)); [(u[0], w[1]), (u[1], w[0])] }), 1.0);
            if im.is_finite() && (im != 0. || o[1] != 0.) { o[1] = im }
        }
    });
}
fn grow_meson(work: &mut Vec<[f64; 2]>, need: usize) {
    if work.capacity() < need { // MC7: free the old scratch, then a zeroed vec (calloc) leaves first touch to the parallel jobs
        *work = Vec::new();
        *work = vec![[0.; 2]; need];
    } else if work.len() < need { work.resize(need, [0.; 2]); }
}

fn fold(parts: &[[f64; 2]], out: &mut [[f64; 2]]) {
    let pairs = out.len();
    for (x, o) in out.iter_mut().enumerate() {
        let (mut s, mut c, mut fin) = ([0.; 2], [0.; 2], [true; 2]);
        for p in parts.chunks(pairs) {
            for k in 0..2 {
                let (v, t) = (p[x][k], s[k] + p[x][k]);
                fin[k] &= v.is_finite();
                c[k] += if s[k].abs() >= v.abs() { (s[k] - t) + v } else { (v - t) + s[k] };
                s[k] = t;
            }
        }
        for k in 0..2 {
            let sum = s[k] + c[k];
            o[k] = if !sum.is_finite() && fin[k] { crate::cholesky::inverse_dot(parts.chunks(pairs).map(|p| (p[x][k], 1.0)), 1.0) } else { -sum };
        }
    }
}
/// Generate up to eight leading diagonal operators on each side inside the trace. Store only the dense suffix.
/// On an unsupported layout or range, leave `out` untouched and let the caller retry with full storage.
#[cfg(target_arch = "x86_64")]
fn meson_compact(n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
                 work: &mut Vec<[f64; 2]>, out: &mut [[f64; 2]]) -> bool {
    use {std::sync::atomic::{AtomicBool, Ordering::Relaxed}, self::MesonOp::Diagonal};
    let lead = |b: &[MesonOp<'_>]| b.iter().position(|op| !matches!(op, Diagonal(_))).unwrap_or(b.len());
    let (nn, s, t, ds, dt) = (n * n, sink.len(), source.len(), lead(sink), lead(source));
    if !((8..=32).contains(&s) && (8..=32).contains(&t) && (1..=8).contains(&ds) && (1..=8).contains(&dt) && ds < s && dt < t
        && !sink[ds..].iter().chain(&source[dt..]).any(|op| matches!(op, Diagonal(_)))) { return false }
    let (ops, pairs, declined, norms) = ((s - ds + t - dt) * nn, s * t, AtomicBool::new(false), Mutex::new(vec![[0.; 4]; s + t]));
    let need = ops + nn.div_ceil(CHUNK) * pairs; // below the checked dense size
    grow_meson(work, need);
    let (ops, parts) = work[..need].split_at_mut(ops);
    if !meson_fast(n / 2, n, &sink[ds..], &source[dt..], forward, reverse, ops) { return false }
    let (u, w) = (&*ops).split_at((s - ds) * nn);
    each(true, parts.chunks_mut(pairs), |q, p| {
        let c0 = q * CHUNK;
        let e = Lead { n, c0, sink: &sink[..ds], source: &source[..dt], forward, reverse };
        if !trace_with(s, t, CHUNK.min(nn - c0), &u[c0..], &w[c0..], nn, p, Some(&e), Some(&norms)) { declined.store(true, Relaxed) }
    });
    if declined.into_inner() { return false } // joined above: the caller reruns the stored path
    fold(parts, out);
    verify_cancelled(n, sink, source, forward, reverse, ops, ds, dt, &norms.into_inner().unwrap(), out);
    true
}

#[test]
fn upper_product_preserves_range_and_packed_boundaries() {
    use CTranspose::NoTrans;
    for (m, n) in [(392, 393), (9, 769), (9, 1921)] {
        let a: Vec<_> = (0..m*n).map(|i| [(i % 19) as f64 / 11., (i % 41) as f64 / -17.]).collect();
        let mut b = vec![[0., 0.]; n*n];
        for (j, col) in b.chunks_mut(n).enumerate() {
            for (i, v) in col[..=j].iter_mut().enumerate() { *v = [(i % 29) as f64 / 13., (j % 23) as f64 / 9.] }
        }
        let mut x = vec![[1., 2.]; n*(m+1)-1];
        let mut y = x.clone();
        neg_upper(m, n, &a, &b, &mut x, m+1);
        zgemm(Layout::ColMajor, NoTrans, NoTrans, m, n, n, [-1., 0.], &a, m, &b, n, [0.; 2], &mut y, m+1);
        assert!(x == y, "n={n}");
    }
    let n = 385;
    let e = 2f64.powi(-55);
    let mut a = vec![[0., 0.]; n];
    let mut b = vec![[0., 0.]; n*n];
    let mut c = vec![[f64::NAN; 2]; n];
    a[0] = [1., e]; b[0][0] = 1.; b[n*n-1][0] = f64::MAX / 4.;
    neg_upper(1, n, &a, &b, &mut c, 1);
    assert_eq!(c[0], [-1., -e]);
    a[n-1][0] = f64::NAN; b[n*n-1][0] = 1.;
    neg_upper(1, n, &a, &b, &mut c, 1);
    assert!(c[0].iter().all(|v| v.is_nan()));
}

#[test]
fn tile_cancellation_before_scaling() {
    use CTranspose::NoTrans;
    let mut a = vec![[1., 0.]; 4096];
    a[2048..].fill([-1., 0.]);
    let b = vec![[1., 0.]; 4096];
    let mut c = [[f64::NAN; 2]];
    zgemm(Layout::ColMajor, NoTrans, NoTrans, 1, 1, 4096, [f64::MAX, 0.], &a, 1, &b, 4096, [0.; 2], &mut c, 1);
    assert_eq!(c, [[0.; 2]]);
    a.fill([0.; 2]);
    a[0][0] = -f64::MAX;
    a[2048..2050].fill([f64::MAX, 0.]);
    zgemm(Layout::ColMajor, NoTrans, NoTrans, 1, 1, 4096, [1., 0.], &a, 1, &b, 4096, [0.; 2], &mut c, 1);
    assert_eq!(c, [[f64::MAX, 0.]]);
}

#[test]
fn full_range_and_real_reduction_boundaries() {
    use CTranspose::NoTrans;
    // A partial last slab, two 64-wide partials versus a continuous sum, and a
    // packed product that must not turn into the n <= 32 direct case.
    for (m, n, k) in [(128, 136, 128), (128, 524, 128), (256, 124, 128), (128, 132, 256),
                       (129, 260, 96), (576, 60, 128)] {
        let a: Vec<_> = (0..m*k).map(|p| [1. + (p%m) as f64, 0.]).collect();
        let mut b = vec![[0., 0.]; n * k];
        for (j, col) in b.chunks_mut(k).enumerate() {
            let h = 2f64.powi(55);
            (col[0][0], col[64][0], col[65][0]) = if j % 2 == 0 { (h, -h, 1.) } else { (1., h, -h) };
        }
        let eval = || {
            let mut c = vec![[7., 8.]; (m + 3) * n - 3];
            zgemm(Layout::ColMajor, NoTrans, NoTrans, m, n, k, [1., 0.], &a, m, &b, k, [0.; 2], &mut c, m + 3);
            c
        };
        let result = eval();
        crate::pool::run(1, &|| assert!(eval() == result, "different sums at {m}x{n}x{k}"));
    }
    let (m, n, k) = (64, 132, 64);
    let mut b = vec![[0., 0.]; k * n];
    let e = 2f64.powi(-55);
    b[0] = [1., e];
    b[k * (n - 1)] = [f64::MAX / 4., 0.];
    let mut c = vec![[0., 0.]; m * n];
    zgemm(Layout::ColMajor, NoTrans, NoTrans, m, n, k, [-1., 0.],
        &vec![[1., 0.]; m * k], m, &b, k, [1., 0.], &mut c, m);
    assert_eq!(c[0], [-1., -e]);
}

#[test]
fn tall_updates_and_tiled_range() {
    use CTranspose::NoTrans;
    // 64-row remainder just wide enough to retain tall mode, then too narrow.
    for (m, n, k) in [(2112, 64, 128), (2112, 128, 128), (2112, 24, 512)] {
        let mut b = vec![[0., 0.]; n * k];
        for col in b.chunks_mut(k) {
            (col[0][0], col[64][0], col[65][0]) = (2f64.powi(55), -2f64.powi(55), 1.);
        }
        let eval = |rows| {
            let mut c = vec![[f64::NAN; 2]; rows * n];
            zgemm(Layout::ColMajor, NoTrans, NoTrans, rows, n, k, [1., 0.], &vec![[1., 0.]; rows * k],
                rows, &b, k, [0.; 2], &mut c, rows);
            c
        };
        let (all, top, tail) = (eval(m), eval(2048), eval(m - 2048));
        assert_eq!(all[0], top[0]);
        assert_eq!(all[m - 1], tail[m - 2049]);
    }
    let (m, n, k) = (513, 65, 2049);
    let mut b = vec![[0., 0.]; n * k];
    let e = 2f64.powi(-55);
    b[0] = [1., e];
    b[k * n - 1] = [f64::MAX / 4., 0.];
    let mut c = vec![[0., 0.]; (m + 1) * n - 1];
    let a = vec![[1., 0.]; m * k];
    zgemm(Layout::ColMajor, NoTrans, NoTrans, 1, n, k, [1., 0.], &a, 1, &b, k, [0.; 2], &mut c, m + 1);
    assert_eq!(c[0], [1., e]);
    b[k * n - 1] = [2., 0.];
    c.fill([f64::NAN; 2]);
    zgemm(Layout::ColMajor, NoTrans, NoTrans, m, n, k, [2., 0.], &a, m, &b, k, [0.; 2], &mut c, m + 1);
    assert_eq!(c[c.len() - 1], [4., 0.]);
    assert!(c[m][0].is_nan());
}

#[test]
fn split_peak_covers_each_lane_and_tail() {
    for rows in 1..=13 {
        let (cols, ld) = (3, rows + 1);
        let mut x = vec![[1f64, -2.]; cols * ld - 1];
        x[rows] = [f64::INFINITY, 0.];
        x[ld] = [f64::NAN, 1.];
        for i in 0..rows {
            let mut y = vec![0.; 3 * cols * rows];
            x[ld * 2 + i] = [-10., -4.];
            assert_eq!(split(true, 2, &x, ld, rows, cols, true, false, &mut y), 14.);
            assert_eq!(y[2 * rows + i + 2 * cols * rows], -6.);
            x[ld * 2 + i] = [1., -2.];
        }
    }
}

#[test]
fn short_wide_update_with_a_final_partial_job() {
    use CTranspose::NoTrans;
    let (m, n, k) = (32, 548, 16);
    let b: Vec<_> = (0..n * k).map(|i| [i as f64, 0.125]).collect();
    let eval = || {
        let mut c = vec![[1., 2.]; n * (m + 3) - 3];
        zgemm(Layout::ColMajor, NoTrans, NoTrans, m, n, k, [-1., 0.],
            &vec![[1., -2.]; m * k], m, &b, k, [1., 0.], &mut c, m + 3);
        c
    };
    let result = eval();
    crate::pool::run(1, &|| assert!(eval() == result));
}

#[test]
fn shared_rows_match_disjoint_complex_updates() {
    use CTranspose::{NoTrans, Trans, ConjTrans};
    for (m,n,k) in [(19,7,17), (3,70,17), (70,3,17), (8,2048,13), (8,2049,13)] {
        let ld = m+k+3;
        for ta in [NoTrans,Trans,ConjTrans] {
            let lda = if ta == NoTrans { m } else { k };
            let a: Vec<_> = (0..m*k).map(|p| {
                let (i,q) = (p%lda,p/lda);
                [((i+3*q)%13) as f64/16.-0.25, ((3*i+q)%11) as f64/16.-0.5]
            }).collect();
            for (src,dst) in [(0,k),(m,0)] { for scale in [1., 1e307] {
                let mut x = vec![[f64::NAN;2]; (n-1)*ld + m+k];
                for j in 0..n {
                    x[j*ld+dst..][..m].fill([3., 2.]);
                    x[j*ld+src..][..k].fill([0.25, -0.5]);
                    x[j*ld+src+j%k] = [scale,-scale];
                }
                let mut expect = x.clone();
                zgemm(Layout::ColMajor, ta, NoTrans, m,n,k, [-1.,0.], &a,lda,&x[src..],ld,
                      [1.,0.], &mut expect[dst..],ld);
                update_rows(&mut Vec::new(),ta,m,n,k,&a,lda,src,dst,&mut x,ld,false);
                for (u,v) in x.iter().zip(&expect) { assert_eq!(u.map(f64::to_bits),v.map(f64::to_bits)); }
                for col in x.chunks(ld) { assert!(col[dst..][..m].iter().flatten().all(|v| v.is_finite())); }
            } }
        }
    }
}

#[test]
fn shared_upper_keeps_multipliers_out_of_the_product() {
    let poison = [f64::from_bits(0x7ff0000000000007), -0.];
    for (m,n) in [(16,16), (24,17), (72,128), (256,257), (48,396), (72,769)] {
        for extreme in [false,true] {
            if extreme && (m == 256 || n == 769) { continue }
            let check = || {
                let ld = m+n+3;
                let mut r = vec![poison; ld*(n-1)+m+n];
                let mut a = vec![[0.;2]; m*n];
                let mut b = vec![[0.;2]; n*n];
                for j in 0..n {
                    for i in 0..m { a[j*m+i] = [(i+3*j) as f64/19., (2*i+j) as f64/11.]; }
                    for i in 0..=j { b[j*n+i] = [(i+5*j) as f64/13., -(j as f64)/17.]; }
                    if extreme {
                        // Large magnitudes in different K positions force the scalar path.
                        if j == 0 { a[0] = [1e200,0.]; }
                        if j == 1 { b[n+1] = [0.,1e200]; }
                    }
                    r[j*ld..][..m].copy_from_slice(&a[j*m..][..m]);
                    r[j*ld+m..][..=j].copy_from_slice(&b[j*n..][..=j]);
                }
                let mut want = r.clone();
                neg_upper(m,n,&a,&b,&mut want,ld);
                assert!(inplace_upper(m,n,&mut r,ld));
                for (i,(x,y)) in r.iter().zip(want).enumerate() {
                    if i%ld < m { assert!(x.iter().all(|v| v.is_finite())); }
                    assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits), "{m} by {n} at {i}");
                }
            };
            if n == 396 && !extreme { crate::pool::run(1, &check) } else { check() }
        }
    }
    assert!(!inplace_upper(16,TILE+1,&mut [],TILE+17));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn narrow_update_and_range() {
    if !crate::avx2_fma() { return }
    for (m,n,k) in [(520,12,17),(257,10,7),(258,8,7),(515,30,31),(516,6,9)] {
        let ld = m + k + 5;
        let mut a: Vec<_> = (0..ld*(k-1)+m).map(|p| [((p%257) as f64-119.)/837., (p%29) as f64/31.]).collect();
        let mut c: Vec<_> = (0..ld*(n-1)+k+m).map(|p| [(p%53) as f64/47., -((p%31) as f64)/57.]).collect();
        let mut expected = c.clone();
        zgemm(Layout::ColMajor,CTranspose::NoTrans,CTranspose::NoTrans,m,n,k,
            [-1.,0.],&a,ld,&c,ld,[1.,0.],&mut expected[k..],ld);
        assert!(narrow(&mut Vec::new(),m,n,k,&a,ld,&mut c,ld,false));
        assert_eq!(c,expected);
        *a.last_mut().unwrap() = [f64::MAX,0.];
        assert!(!narrow(&mut Vec::new(),m,n,k,&a,ld,&mut c,ld,false));
        assert_eq!(c,expected);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn shared_complex_update_groups_and_range() {
    if crate::pool::threads()<2 || !crate::avx2_fma() { return }
    for (m,n,k) in [(192,64,64),(128,128,128),(192,128,128),(128,192,128),(256,256,256),(88,84,80),(83,81,80),(263,257,256)] {
        let (lda,ld) = (m+3,k+m+5);
        let mut a = vec![[0.;2];(k-1)*lda+m];
        let mut c = vec![[0.;2];(n-1)*ld+k+m];
        for i in 1..m { a[7*lda+i] = [i as f64,1.] }
        if k>64 { for (p,v) in [(0,2f64.powi(54)),(64,-2f64.powi(54)),(65,1.)] { a[p*lda] = [v,0.] } }
        for (j,col) in c.chunks_mut(ld).enumerate() {
            col[7]=[j as f64,-1.];
            if k>64 { for p in [0,64,65] { col[p]=[1.,0.] } }
            col[k+m..].fill([f64::NAN,-0.]);
        }
        let mut want = c.clone();
        for (j,col) in want.chunks_mut(ld).enumerate() {
            if k>64 && !(k<=128 && m%8==0 && n%4==0 && n<=m) { col[k][0] = -1. }
            for i in 1..m { col[k+i]=[-((i*j+1) as f64),i as f64-j as f64] }
        }
        assert!(packed3m(m,n,k,&a,lda,&mut c,ld,k==128));
        for (i,(x,y)) in c.iter().zip(&want).enumerate() {
            if i%ld>=k && i%ld<k+m { assert_eq!(x,y) } else { assert_eq!(x.map(f64::to_bits),y.map(f64::to_bits)) }
        }
        // The global peaks are in different K positions and never multiply one another.
        a[lda+m-1]=[2f64.powi(600),0.]; c[(n-1)*ld+2]=[2f64.powi(500),0.];
        let before = c.clone();
        assert!(!packed3m(m,n,k,&a,lda,&mut c,ld,false));
        for (x,y) in c.iter().zip(before) { assert_eq!(x.map(f64::to_bits),y.map(f64::to_bits)) }
    }
}

#[test]
fn one_worker_plane_lanes_and_range() {
    crate::pool::run(1, &|| {
        use CTranspose::NoTrans;
        let (m,n,k,la,lb,lc)=(12,5,4,15,7,17);
        let mut a=vec![[f64::NAN;2];(k-1)*la+m];
        let mut b=vec![[f64::NAN;2];(n-1)*lb+k];
        let mut c=vec![[f64::NAN;2];(n-1)*lc+m];
        for p in 0..k { for i in 0..m { a[p*la+i]=[i as f64-3.,p as f64+0.5]; } }
        for j in 0..n {
            for p in 0..k { b[j*lb+p]=[p as f64-1.,j as f64+0.25]; }
            c[j*lc..j*lc+m].fill([1.,-2.]);
        }
        zgemm(Layout::ColMajor,NoTrans,NoTrans,m,n,k,[-0.75,1.25],&a,la,&b,lb,[1.,0.],&mut c,lc);
        for (j,col) in c.chunks(lc).enumerate() {
            for (i,&v) in col[..m].iter().enumerate() {
                let (mut r,mut u)=(0.,0.);
                for p in 0..k {
                    let ([x,y],[s,t])=(a[p*la+i],b[j*lb+p]);
                    r+=x*s-y*t; u+=x*t+y*s;
                }
                assert_eq!(v,[1.-0.75*r-1.25*u,-2.-0.75*u+1.25*r]);
            }
            assert!(col[m..].iter().flatten().all(|x| x.is_nan()));
        }
        // Separate peaks force a scalar dot. Three real products would drop the tiny imaginary term.
        let h=2f64.powi(700);
        a.fill([0.;2]); b.fill([0.;2]); c.fill([0.;2]);
        a[0]=[h,0.]; b[0]=[1./h,2f64.powi(-764)]; b[(n-1)*lb+k-1]=[h,0.];
        zgemm(Layout::ColMajor,NoTrans,NoTrans,m,n,k,[-1.,0.],&a,la,&b,lb,[1.,0.],&mut c,lc);
        assert_eq!(c[0],[-1.,-2f64.powi(-64)]);
    });
}
#[test]
fn meson_table_matches_dense_traces() {
    use MesonOp::{Cross, Diagonal, Paired};
    let (n, h) = (66, 33); // n^2 = 4356 > CHUNK: two chunks, the second ragged
    let fill = |len: usize, s: usize| -> Vec<[f64; 2]> { (0..len).map(|i| [((i * 7 + s * 13) % 29) as f64 / 14. - 1., ((i * 11 + s * 5) % 31) as f64 / 15. - 1.]).collect() };
    let (f, r, d, d2) = (fill(n * n, 1), fill(n * n, 2), fill(n, 3).iter().map(|v| v[0]).collect::<Vec<_>>(), fill(n, 4).iter().map(|v| v[1]).collect::<Vec<_>>());
    let (p, c, e) = (fill(h * h, 5), fill(h * h, 6), fill(h * h, 7));
    let (sink, source) = ([Diagonal(&d), Paired(&p), Cross(&c)], [Cross(&e), Diagonal(&d2)]);
    let dense = |op: &MesonOp| { // naive dense n x n operator
        let mut m = vec![[0.; 2]; n * n];
        match *op {
            Diagonal(d) => for i in 0..n { m[i * (n + 1)] = [d[i], 0.] },
            Paired(x) | Cross(x) => for (k, v) in x.iter().enumerate() {
                let (i, j) = (k % h, k / h);
                if matches!(op, Paired(_)) { m[i + n * j] = *v; m[h + i + n * (h + j)] = *v }
                else { m[i + n * (h + j)] = *v; m[h + i + n * j] = [-v[0], -v[1]] }
            },
        }
        m
    };
    let mul = |a: &[[f64; 2]], b: &[[f64; 2]]| {
        let mut c = vec![[0.; 2]; n * n];
        for j in 0..n { for k in 0..n { for i in 0..n {
            let (x, y) = (a[i + n * k], b[k + n * j]);
            c[i + n * j][0] += x[0] * y[0] - x[1] * y[1]; c[i + n * j][1] += x[0] * y[1] + x[1] * y[0];
        } } }
        c
    };
    let u: Vec<_> = sink.iter().map(|o| mul(&dense(o), &f)).collect();
    let v: Vec<_> = source.iter().map(|o| mul(&dense(o), &r)).collect();
    let (mut work, mut got, mut again) = (vec![[f64::NAN; 2]; 3], vec![[0.; 2]; 6], vec![[1.; 2]; 6]);
    meson_correlators(n, &sink, &source, &f, &r, &mut work, &mut got);
    let len = work.len();
    meson_correlators(n, &sink, &source, &f, &r, &mut work, &mut again); // dirty, reused scratch
    assert!(work.len() == len && got == again);
    for (j, v) in v.iter().enumerate() { for (i, u) in u.iter().enumerate() {
        let mut want = [0.; 2];
        for q in 0..n { for p in 0..n {
            let (x, y) = (u[p + n * q], v[q + n * p]);
            want[0] -= x[0] * y[0] - x[1] * y[1]; want[1] -= x[0] * y[1] + x[1] * y[0];
        } }
        let g = got[i + 3 * j];
        assert!((g[0] - want[0]).abs() + (g[1] - want[1]).abs() < 1e-9 * (1. + want[0].abs() + want[1].abs()), "{i},{j}: {g:?} vs {want:?}");
    } }
    meson_correlators(n, &sink, &[], &f, &r, &mut work, &mut []); // empty bank: no-op
}
#[cfg(target_arch = "x86_64")]
#[test]
fn meson_fast_stage_matches_zgemm_bitwise() {
    use MesonOp::{Cross, Diagonal, Paired};
    if !crate::avx2_fma() { return }
    let (h, n, nn) = (400, 800, 640000); // two k groups, 25 full 16-row IC groups, a 188-column last slab ending in a 2-column panel
    let fill = |len: usize, s: usize| -> Vec<[f64; 2]> { (0..len).map(|i| if i % h % 7 == s { [0., -0.] } // exact zero rows
        else { [((i * 7 + s * 13) % 29) as f64 / 14. - 1., ((i * 11 + s * 5) % 31) as f64 / 15. - 1.] }).collect() };
    let (f, r, d, m) = (fill(nn, 1), fill(nn, 2), vec![2.; n], [3, 4, 5, 6].map(|s| fill(h * h, s)));
    let (sink, source, mut got) = ([Paired(&m[0]), Diagonal(&d), Cross(&m[1])], [Cross(&m[2]), Paired(&m[3])], vec![[9.; 2]; 5 * nn]);
    let want = Mutex::new(vec![[0.; 2]; 5 * nn]);
    assert!(meson_fast(h, n, &sink, &source, &f, &r, &mut got));
    crate::pool::run(1, &|| { // one worker: zgemm takes the route it has inside a meson job
        let mut want = want.lock().unwrap();
        for (q, op) in sink.iter().chain(&source).enumerate() {
            let (sunk, cross, x) = match *op { Paired(x) => (q < 3, false, x), Cross(x) => (q < 3, true, x), Diagonal(_) => continue };
            for blk in 0..2 {
                let (src, alpha) = if cross { (1 - blk, if blk == 0 { 1. } else { -1. }) } else { (blk, 1.) };
                let c = &mut want[q * nn..][..nn];
                if sunk { zgemm(Layout::ColMajor, CTranspose::NoTrans, CTranspose::NoTrans, h, n, h, [alpha, 0.], x, h, &f[src * h..], n, [0.; 2], &mut c[blk * h..], n) }
                else { zgemm(Layout::ColMajor, CTranspose::Trans, CTranspose::Trans, n, h, h, [alpha, 0.], &r[src * h..], n, x, h, [0.; 2], &mut c[blk * n * h..], n) }
            }
        }
    });
    let want = want.into_inner().unwrap();
    for q in [0, 2, 3, 4] { assert!((q * nn..(q + 1) * nn).all(|x| (0..2).all(|k| got[x][k].to_bits() == want[x][k].to_bits())), "operator {q}") } // bits, so signed zeros count
    let (mut big, mut nan) = (f.clone(), m[0].clone()); (big[7][0], nan[5][1]) = (2e100, f64::NAN);
    assert!(!meson_fast(h, n, &sink, &source, &big, &r, &mut got)); // bank out of range
    assert!(!meson_fast(h, n, &[Paired(&nan), Diagonal(&d), Cross(&m[1])], &source, &f, &r, &mut got)); // operator out of range
}
#[cfg(target_arch = "x86_64")]
#[test]
fn meson_trace_matches_zgemm_bitwise() {
    use {CTranspose::{NoTrans, Trans}, Layout::ColMajor};
    if !crate::avx2_fma() { return }
    let same = |a: &[[f64; 2]], b: &[[f64; 2]]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (0..2).all(|k| x[k].to_bits() == y[k].to_bits()));
    let fill = |ld: usize, cols: usize, len: usize, m: usize| -> Vec<[f64; 2]> { (0..cols * ld).map(|i| if i % ld >= len { [f64::NAN; 2] } // never read
        else if i % 13 == m { [0., -0.] } // exact zeros, then im spread over 2^-18..2^18
        else { [((i * 7 + m * 13) % 29) as f64 / 14. - 1., (((i * 11 + m * 5) % 31) as f64 / 15. - 1.) * 2f64.powi((i % 5 * 9) as i32 - 18)] }).collect() };
    // One group, six groups, then tails of one and three groups. The last case has two full parts and two live columns in its last W panel.
    crate::pool::run(1, &|| for (s, t, len) in [(8, 8, 256), (16, 12, 2048), (13, 11, 2049), (9, 31, 2830), (32, 32, 4096)] {
        let (ld, h) = (len + 3, 2f64.powi(400));
        let (mut u, mut w, mut want, mut got) = (fill(ld, s, len, 1), fill(ld, t, len, 2), vec![[f64::NAN; 2]; s * t], vec![[f64::NAN; 2]; s * t]);
        if len > TILE { // both parts hold terms near 2^800 that cancel across the cut at 2048, and inside the first part
            (u[3 * ld + TILE - 1], u[3 * ld + TILE], w[2 * ld + TILE - 1], w[2 * ld + TILE]) = ([h, h], [-h, -h], [h, -h], [h, -h]);
            (u[5 * ld + 7], u[5 * ld + 400], w[4 * ld + 7], w[4 * ld + 400]) = ([h, 0.], [0., h], [-h, h], [h, h]);
        }
        zgemm(ColMajor, Trans, NoTrans, s, t, len, [1., 0.], &u, ld, &w, ld, [0.; 2], &mut want, s);
        S64.with_borrow_mut(|sc| sc.fill(f64::NAN)); // dirty scratch and output
        assert!(meson_trace(s, t, len, &u, &w, ld, &mut got) && same(&got, &want), "{s} x {t}, len {len}");
        for (side, bad) in [(0, 1.1e145), (1, -1.1e145), (0, f64::NAN), (1, f64::NAN)] { // a miss in the last group: declined before any write
            let (mut u, mut w) = (u.clone(), w.clone());
            if side == 0 { u[(s - 1) * ld + len - 1][1] = bad } else { w[(t - 1) * ld + len - 1][0] = bad }
            assert!(!meson_trace(s, t, len, &u, &w, ld, &mut got) && same(&got, &want), "{s} x {t}, len {len}: {bad}");
        }
        assert!(!meson_trace(7, t, len, &u, &w, ld, &mut got) && !meson_trace(s, t, 255, &u, &w, ld, &mut got) && same(&got, &want)); // off shape
    });
    // The call site: 16 full chunks and a ragged one of 1028, each partial left in `work` against zgemm on that chunk of the stored banks.
    let (n, nn) = (258, 258 * 258);
    let d: Vec<Vec<f64>> = (0..16).map(|q| (0..n).map(|i| ((i * 3 + q * 7) % 11) as f64 / 4. - 1.25).collect()).collect();
    let (ops, f, mut work, mut out) = (d.iter().map(|d| MesonOp::Diagonal(d)).collect::<Vec<_>>(), fill(nn, 1, nn, 3), vec![], vec![[0.; 2]; 64]);
    meson_correlators(n, &ops[..8], &ops[8..], &f, &f, &mut work, &mut out);
    let (uw, parts) = work.split_at(16 * nn);
    crate::pool::run(1, &|| for (q, p) in parts.chunks(64).enumerate() {
        let (c0, mut want) = (q * CHUNK, vec![[0.; 2]; 64]);
        zgemm(ColMajor, Trans, NoTrans, 8, 8, CHUNK.min(nn - c0), [1., 0.], &uw[c0..], nn, &uw[8 * nn + c0..], nn, [0.; 2], &mut want, 8);
        assert!(same(p, &want), "chunk {q}");
    });
}
#[cfg(target_arch = "x86_64")]
#[test]
fn meson_compact_matches_stored_path_bitwise() {
    use MesonOp::{Cross, Diagonal, Paired};
    if !crate::avx2_fma() { return }
    let (n, h, nn) = (528, 264, 528 * 528); // 68 chunks, origins mid-column, and one of 256; generated lanes fill U panel 0, span W panels 0 and 1
    let same = |a: &[[f64; 2]], b: &[[f64; 2]]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (0..2).all(|k| x[k].to_bits() == y[k].to_bits()));
    let fill = |len: usize, s: usize| -> Vec<[f64; 2]> { (0..len).map(|i| if i % 13 == s { [0., -0.] }
        else { [((i * 7 + s * 13) % 29) as f64 / 14. - 1., ((i * 11 + s * 5) % 31) as f64 / 15. - 1.] }).collect() };
    let (f, r, m) = (fill(nn, 1), fill(nn, 2), [3, 4].map(|s| fill(h * h, s)));
    let d: Vec<Vec<f64>> = (0..15).map(|q| (0..n).map(|i| if (i + q) % 9 == 0 { -0. } else { ((i * 3 + q * 7) % 11) as f64 / 4. - 1.25 }).collect()).collect();
    let sink: Vec<_> = d[..8].iter().map(|d| Diagonal(d)).chain([Paired(&m[0])]).collect(); // ds = 8 of 9
    let source: Vec<_> = d[8..].iter().map(|d| Diagonal(d)).chain([Cross(&m[1]), Paired(&m[0]), Cross(&m[0])]).collect(); // dt = 7 of 10
    let want = Mutex::new((vec![], vec![[0.; 2]; 90]));
    crate::pool::run(1, &|| { let (w, o) = &mut *want.lock().unwrap(); meson_correlators(n, &sink, &source, &f, &r, w, o) }); // stored path
    let ((mut dirty, want), mut fresh, mut got) = (want.into_inner().unwrap(), vec![], vec![[f64::NAN; 2]; 90]);
    assert!(meson_compact(n, &sink, &source, &f, &r, &mut fresh, &mut got) && same(&got, &want) && fresh.len() == 4 * nn + 69 * 90);
    (dirty.fill([f64::NAN; 2]), got.fill([f64::NAN; 2]));
    assert!(meson_compact(n, &sink, &source, &f, &r, &mut dirty, &mut got) && same(&got, &want)); // dirty, larger scratch reused
    let untouched = |g: &[[f64; 2]]| g.iter().all(|v| v[0].is_nan() && v[1].is_nan());
    let (mut big, mut fb) = (d[0].clone(), f.clone());
    (big[n - 1], fb[nn - 1]) = (1e100, [0., 1e50]); // the last entry: a generated U entry of 1e150, F itself in range
    #[cfg(target_arch = "x86_64")]
    let wide: Vec<_> = [Diagonal(&big)].into_iter().chain(sink[1..].iter().copied()).collect();
    let (late, long) = ([&source[..], &[Diagonal(&d[0])]].concat(), [&sink[..8], &[Diagonal(&d[8])], &sink[8..]].concat());
    for (a, b, f) in [(&wide[..], &source[..], &fb), (&sink[..8], &source[..], &f), (&sink[..], &late[..], &f), (&long[..], &source[..], &f)] {
        got.fill([f64::NAN; 2]); // declines: trace range, no later sink, a Diagonal after the run, a run of 9
        assert!(!meson_compact(n, a, b, f, &r, &mut fresh, &mut got) && untouched(&got));
    }
}
#[test]
fn cancelled_imag_is_restored_for_diagonal_pairs() {
    use MesonOp::{Diagonal, Paired};
    let (big, n) = (2f64.powi(60), 2);
    let (a, b, e, z) = ([1., 1.], [2., 1.], [4., 1.], [0., 0.]);
    let (sink, source) = ([Diagonal(&a), Diagonal(&b), Paired(&[[1., 0.]])], [Diagonal(&e), Diagonal(&z)]);
    let (mut f, mut r) = (vec![[0.; 2]; 4], vec![[0.; 2]; 4]);
    (f[0], f[3], r[0], r[3]) = ([big, 1.], [-8. * big, 0.], [1., 0.], [1., 0.]); // F component 1 is swallowed next to 2^60
    for reverse in [false, true] {
        if reverse { (f[0], f[3], r[0], r[3]) = ([1., 0.], [1., 0.], [big, 1.], [-8. * big, 0.]) }
        let mut out = vec![[f64::NAN; 2]; 6];
        meson_correlators(n, &sink, &source, &f, &r, &mut vec![], &mut out); // Diagonal + Paired pairs
        assert_eq!(out.iter().map(|o| o[1]).collect::<Vec<_>>(), [-4., -8., -4., 0., 0., 0.], "reverse = {reverse}");
    }
}
#[test]
fn exact_symmetry_proves_real_traces_until_one_bit_differs() {
    use MesonOp::{Cross, Diagonal, Paired};
    let (n, h) = (130, 65);
    let flip = |x: &mut f64| *x = f64::from_bits(x.to_bits() ^ 1);
    let fill = |len: usize, s: usize| -> Vec<[f64; 2]> {
        let part = |a: usize, p: usize| (a % p) as f64 / p as f64 - 0.45;
        (0..len)
            .map(|i| [part(i * 7 + s * 13, 101), part(i * 11 + s * 5, 103)])
            .collect()
    };
    // Exactly Hermitian (c = 1) or anti-Hermitian (c = -1) dense blocks.
    let block = |s: usize, c: f64| -> Vec<[f64; 2]> {
        let m = fill(h * h, s);
        (0..h * h)
            .map(|k| {
                let (x, y) = (m[k], m[k / h + h * (k % h)]);
                [x[0] + c * y[0], x[1] - c * y[1]]
            })
            .collect()
    };
    let blocks = [(3, 1.), (4, -1.), (5, 1.), (6, -1.)].map(|(s, c)| block(s, c));
    let d: Vec<f64> = fill(n, 7).iter().map(|v| v[0]).collect();
    let ones = vec![1.; n];
    let bank = [
        Diagonal(&ones),
        Diagonal(&d),
        Paired(&blocks[0]),
        Paired(&blocks[1]),
        Cross(&blocks[2]),
        Cross(&blocks[3]),
    ];
    let f = fill(n * n, 1);
    let table = |r: &[[f64; 2]]| {
        let mut out = vec![[f64::NAN; 2]; 36];
        meson_correlators(n, &bank, &bank, &f, r, &mut vec![], &mut out);
        out
    };
    // The class c of each operator under g = I, then under gamma5. Only the Cross classes change.
    for (cross, class) in [(1., [1, 1, 1, -1, -1, 1]), (-1., [1, 1, 1, -1, 1, -1])] {
        let mut r: Vec<[f64; 2]> = (0..n * n)
            .map(|k| {
                let (i, j) = (k % n, k / n);
                let (sign, x) = (if (i < h) == (j < h) { 1. } else { cross }, f[j + n * i]);
                [sign * x[0], -sign * x[1]]
            })
            .collect();
        let exact = table(&r);
        let (p, q) = (3, 70);
        let before = r[p + n * q][1];
        flip(&mut r[p + n * q][1]);
        assert!(!proven_real(n, &bank, &bank, &f, &r).contains(&true));
        let summed = table(&r);
        // Only the changed product survives in the pair of unit diagonals.
        assert_eq!(summed[0][1], -(r[p + n * q][1] - before) * f[q + n * p][0]);
        for x in 0..36 {
            let (e, o) = (exact[x], summed[x]);
            assert!(
                (e[0] - o[0]).hypot(e[1] - o[1]) < 1e-7,
                "cross = {cross}, pair {x}: {e:?} vs {o:?}"
            );
            if class[x % 6] == class[x / 6] {
                assert_eq!(e[1], 0., "cross = {cross}, pair {x}");
            } else {
                assert!(e[1].abs() > 1e-4, "cross = {cross}, pair {x}: {e:?}");
            }
        }
    }
    // With F = R = I the results are -2 Tr(H G) for Paired and 2 Tr(H G) for Cross. One operator bit must survive.
    // The off-diagonal entries of H are imaginary, so the re + im plane of the 3M product U = H F keeps that bit.
    let mut id = vec![[0.; 2]; 16];
    (0..4).for_each(|i| id[5 * i] = [1., 0.]);
    let (mut hm, g) = ([[1., 0.], [0., -0.25], [0., 0.25], [1., 0.]], [[1., 0.]; 4]);
    let pairs = |hm: &[[f64; 2]]| {
        let mut out = [[f64::NAN; 2]; 2];
        for (o, (a, b)) in out
            .iter_mut()
            .zip([(Paired(hm), Paired(&g)), (Cross(hm), Cross(&g))])
        {
            meson_correlators(
                4,
                &[a],
                &[b],
                &id,
                &id,
                &mut vec![],
                std::slice::from_mut(o),
            );
        }
        out
    };
    assert_eq!(pairs(&hm), [[-4., 0.], [4., 0.]]);
    flip(&mut hm[2][1]);
    let change = 2. * (hm[2][1] - 0.25);
    assert_eq!(pairs(&hm), [[-4., -change], [4., change]]);
}
#[test]
fn severe_complex_cancellation_replays_both_components() {
    // The trace is -(e, -e), about 1e-6 of its bound: far above the 1e-11 limits of the single components.
    let (d, e) = ([1.; 2], 2f64.powi(-20));
    let bank = [MesonOp::Diagonal(&d)];
    let forward = [[1., 1.], [0.; 2], [0.; 2], [e - 1., -1. - e]];
    let reverse = [[1., 0.], [0.; 2], [0.; 2], [1., 0.]];
    let norms = [[2. - e, 1., 2. + e, 1. + e], [2., 1., 0., 0.]];
    let mut out = [[-e * (1. + 1e-10), e * (1. - 1e-10)]];
    verify_cancelled(
        2,
        &bank,
        &bank,
        &forward,
        &reverse,
        &[],
        1,
        1,
        &norms,
        &mut out,
    );
    assert_eq!(out, [[-e, e]]);
}

/// Small whole numbers have exact sums, so every shape, flag, order and scale must give them, whichever route it takes.
#[test]
fn few_rows_and_columns_match_exact_sums() {
    use CTranspose::{ConjTrans, NoTrans, Trans};
    let times = |x: [f64; 2], y: [f64; 2]| [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]];
    let sizes = [(1, 1), (2, 2), (3, 2), (1, 5), (7, 4), (9, 9), (16, 15), (17, 3), (3, 70), (65, 2)];
    for (q, &k) in [1, 2, 3, 5, 8, 255, 256, 257, 515].iter().enumerate() { for &(m, n) in &sizes {
        for ta in [NoTrans, Trans, ConjTrans] { for tb in [NoTrans, Trans, ConjTrans] { for layout in [Layout::ColMajor, Layout::RowMajor] {
            // One row or column of NaN beside each matrix, which nothing may read, and nothing behind the last number.
            let swap = |t: CTranspose| (t != NoTrans) != (layout == Layout::RowMajor);
            let shape = |swap: bool, r: usize, c: usize| if swap { (c, r) } else { (r, c) };
            let ((ar, ac), (br, bc), (cr, cc)) = (shape(swap(ta), m, k), shape(swap(tb), k, n), shape(layout == Layout::RowMajor, m, n));
            let fill = |r: usize, c: usize, f: usize| -> Vec<[f64; 2]> { (0..(r + 1) * c - 1)
                .map(|i| if i % (r + 1) == r { [f64::NAN; 2] } else { [((i * f) % 7) as f64 - 3., ((i * i + f) % 5) as f64 - 2.] }).collect() };
            let (a, b, c0) = (fill(ar, ac, 5), fill(br, bc, 3), fill(cr, cc, 2));
            let get = |x: &[[f64; 2]], r: usize, t: CTranspose, i: usize, j: usize| {
                let (i, j) = shape(swap(t), i, j);
                let v = x[i + j * (r + 1)];
                if t == ConjTrans { [v[0], -v[1]] } else { v }
            };
            for (alpha, beta) in [([1., 0.], [0., 0.]), ([-1., 0.], [1., 0.]), ([0.5, -2.], [2., 1.])] {
                let (mut z, blank) = (c0.clone(), beta == [0.; 2]);
                if blank { z.fill([f64::NAN; 2]) }
                let single = |x: &[[f64; 2]]| x.iter().map(|v| v.map(|v| v as f32)).collect::<Vec<_>>();
                let mut c = single(&z);
                zgemm(layout, ta, tb, m, n, k, alpha, &a, ar + 1, &b, br + 1, beta, &mut z, cr + 1);
                cgemm(layout, ta, tb, m, n, k, single(&[alpha])[0], &single(&a), ar + 1, &single(&b), br + 1, single(&[beta])[0], &mut c, cr + 1);
                for i in 0..m { for j in 0..n {
                    let sum = (0..k).map(|l| times(get(&a, ar, ta, i, l), get(&b, br, tb, l, j))).fold([0.; 2], |s, v| [s[0] + v[0], s[1] + v[1]]);
                    let (sum, old) = (times(alpha, sum), if blank { [0.; 2] } else { times(beta, get(&c0, cr, NoTrans, i, j)) });
                    let (at, want) = (shape(layout == Layout::RowMajor, i, j), [sum[0] + old[0], sum[1] + old[1]]);
                    let at = at.0 + at.1 * (cr + 1);
                    assert!(z[at] == want && c[at].map(f64::from) == want, "{m}x{n}x{k} {ta:?} {tb:?} {layout:?} case {q}: {:?} {want:?}", z[at]);
                } }
                assert!(z.iter().skip(cr).step_by(cr + 1).flatten().all(|v| v.is_nan()));
            }
        } } }
    } }
}

/// An infinity, a NaN or a partial sum beyond the largest number leaves the result to the sum in order.
#[test]
fn few_rows_and_columns_keep_exceptional_results() {
    use CTranspose::{ConjTrans, NoTrans};
    let (h, inf, nan) = (f64::MAX, f64::INFINITY, f64::NAN);
    let mut a = vec![[0.; 2]; 3 * 300];
    let b = vec![[1., 0.]; 300];
    let mut run = |put: &[(usize, [f64; 2])]| {
        a.fill([0.; 2]);
        for &(l, v) in put { a[300 + l] = v }
        let mut c = [[1., 1.]; 3];
        zgemm(Layout::ColMajor, ConjTrans, NoTrans, 3, 1, 300, [1., 0.], &a, 300, &b, 300, [0.; 2], &mut c, 3);
        assert_eq!([c[0], c[2]], [[0.; 2]; 2]);
        c[1]
    };
    // The last two overflow together, but not one after the other.
    assert_eq!(run(&[(0, [-h, 0.]), (1, [h, 0.]), (3, [h, 0.])]), [h, 0.]);
    assert_eq!(run(&[(299, [h, h])]), [h, -h]);
    assert!(!run(&[(299, [inf, 0.])])[0].is_finite());
    assert!(run(&[(1, [inf, 0.]), (298, [-inf, 0.])])[0].is_nan());
    assert!(run(&[(256, [nan, 0.])])[0].is_nan());
}
