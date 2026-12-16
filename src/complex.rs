//! Complex GEMM (`zgemm` / `cgemm`, drop-in for CBLAS) by Gauss's 3M method: three real GEMMs on split planes.
//! With A = Ar + i Ai, B = Br + i Bi: P1 = Ar Br, P2 = Ai Bi, P3 = (Ar + Ai)(Br + Bi), AB = (P1 - P2) + i (P3 - P1 - P2).
//! 3M is normwise stable (error bounded by eps * k * |A| |B| like 4M) but its imaginary part is less accurate componentwise
//! when |Re| >> |Im| (Higham, Accuracy and Stability, 23.2.4). If max(|re| + |im|) of A times that of B times k exceeds
//! MAX / 8, 3M's planes could overflow on a finite product, so the reference sum runs instead: for range, not accuracy.
//! That path is slow (scalar) and only taken for inputs within ~k^-1/2 of the overflow threshold.
use crate::{Layout, Transpose};
use std::cell::RefCell;
use std::ops::{Add, Mul, Neg, Sub};
use std::sync::Mutex;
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
    S64.with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 8; *g = Vec::new(); });
    S32.with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 4; *g = Vec::new(); });
    b
}
type Real<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
/// Double-complex GEMM, drop-in for `cblas_zgemm`: `C <- alpha * op(A) * op(B) + beta * C` on interleaved `[re, im]`
/// pairs. `C` is `m x n`, `op(A)` is `m x k`, `op(B)` is `k x n`; leading dimensions count complex elements.
/// `beta == 0` never reads `C`; `alpha == 0` or `k == 0` never reads `A` or `B`; slices need only the minimal BLAS length.
///
/// # Panics
/// Like [`crate::gemm_f64`]: on a leading dimension smaller than the stored row (or column) length, or a short slice.
#[allow(clippy::too_many_arguments)]
pub fn zgemm(layout: Layout, transa: CTranspose, transb: CTranspose, m: usize, n: usize, k: usize, alpha: [f64; 2],
             a: &[[f64; 2]], lda: usize, b: &[[f64; 2]], ldb: usize, beta: [f64; 2], c: &mut [[f64; 2]], ldc: usize) {
    #[cfg(target_arch="x86_64")]
    if layout == Layout::ColMajor && transa == CTranspose::ConjTrans && transb == CTranspose::NoTrans
        && (32..=TILE).contains(&m) && (1..=8).contains(&n) && k > TILE && alpha == [1.,0.] && beta == [0.;2] && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        crate::check(layout, Transpose::Trans, Transpose::NoTrans, m,n,k,a.len(),lda,b.len(),ldb,c.len(),ldc);
        if project(m,n,k,a,lda,b,ldb,c,ldc) { return }
    }
    gemm3m(crate::gemm_f64, &S64, [f64::MAX / 8.0, k as f64], 0, None, layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Stream tall left columns from the caller. Only the narrow operand is packed.
/// Scratch is private until all range checks pass, including the last tile.
#[cfg(target_arch="x86_64")]
#[allow(clippy::too_many_arguments)]
fn project(m: usize, n: usize, k: usize, a: &[[f64;2]], lda: usize, b: &[[f64;2]], ldb: usize,
           c: &mut [[f64;2]], ldc: usize) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let mut rows = vec![[0.;2];m*n];
    let groups = n.div_ceil(4);
    let mut pack = vec![[[0.;4];3];TILE*groups];
    let bad = AtomicBool::new(false);
    for start in (0..k).step_by(TILE) {
        let len = TILE.min(k-start);
        let kb = len.div_ceil(len.div_ceil(384));
        for j in 0..n { for (entry, &[r,d]) in pack[j/4*len..][..len].iter_mut().zip(&b[j*ldb+start..]) {
            if !(r.abs() <= 1e135 && d.abs() <= 1e135) { return false }
            [entry[0][j%4],entry[1][j%4],entry[2][j%4]] = [r,d,r+d];
        }}
        each(crate::pool::threads() > 1, rows.chunks_mut(3*n), |q, dst| {
            let base = (3*q).min(m-3);
            let col = &a[base*lda+start..];
            let mut ok = true;
            for i in 0..3 { for &x in col[i*lda..][..len].as_flattened() { ok &= x.abs() <= 1e135; } }
            if !ok { bad.store(true,Relaxed); return }
            for (g,tile) in pack[..len*groups].chunks_exact(len).enumerate() {
                let mut sums = [[[0.;4];3];3];
                for (p,depth) in tile.chunks(kb).enumerate() {
                    // SAFETY: CPU features, three columns and all depth entries are checked above.
                    unsafe { bismuth_ukr_c64_3x4_projection(&col[p*kb..],lda,depth,&mut sums); }
                }
                for (row,[x,y,z]) in dst.chunks_exact_mut(n).zip(&sums[3*q-base..]) {
                    for (j,a) in row[4*g..].iter_mut().take(4).enumerate() {
                        a[0] += x[j]-y[j]; a[1] += z[j]-x[j]-y[j];
                    }
                }
            }
        });
        if bad.load(Relaxed) { return false }
    }
    for j in 0..n { for i in 0..m { c[j*ldc+i] = rows[i*n+j]; } }
    true
}
/// Three columns of A against four lanes of packed B. Match the packed f64
/// driver's balanced 384-deep blocks, including the final short block.
#[cfg(target_arch="x86_64")]
#[inline(never)]
#[target_feature(enable="avx2,fma")]
unsafe fn bismuth_ukr_c64_3x4_projection(a: &[[f64;2]], ld: usize, b: &[[[f64;4];3]], sums: &mut [[[f64;4];3];3]) {
    use core::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_pd();3];3];
    for (p, z) in b.iter().enumerate() {
        // SAFETY: z contains three complete vectors. Caller validated three A columns.
        unsafe {
            let [u,v,w] = z.each_ref().map(|x| _mm256_loadu_pd(x.as_ptr()));
            for i in 0..3 {
                let [r,d] = *a.get_unchecked(i*ld+p);
                acc[i][0] = _mm256_fmadd_pd(_mm256_set1_pd(r),u,acc[i][0]);
                acc[i][1] = _mm256_fmadd_pd(_mm256_set1_pd(-d),v,acc[i][1]);
                acc[i][2] = _mm256_fmadd_pd(_mm256_set1_pd(r-d),w,acc[i][2]);
            }
        }
    }
    for (row, dst) in acc.into_iter().zip(sums) { for (x,y) in row.into_iter().zip(dst) {
        // SAFETY: every y contains four live doubles, possibly unaligned.
        unsafe { _mm256_storeu_pd(y.as_mut_ptr(),_mm256_add_pd(_mm256_loadu_pd(y.as_ptr()),x)); }
    }}
}
/// Single-complex GEMM, drop-in for `cblas_cgemm`. Same contract as [`zgemm`].
#[allow(clippy::too_many_arguments)]
pub fn cgemm(layout: Layout, transa: CTranspose, transb: CTranspose, m: usize, n: usize, k: usize, alpha: [f32; 2],
             a: &[[f32; 2]], lda: usize, b: &[[f32; 2]], ldb: usize, beta: [f32; 2], c: &mut [[f32; 2]], ldc: usize) {
    gemm3m(crate::gemm_f32, &S32, [f32::MAX / 8.0, k as f32], 0, None, layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// ztrtri's C = -A B, A and B tight, B explicitly zero below its n x n upper triangle.
/// Never omit a multiplication by zero for nonfinite A. The normal full range
/// decision below also rules out overflow of A's sum plane before skipping zeros.
pub(crate) fn neg_upper(m: usize, n: usize, a: &[[f64; 2]], b: &[[f64; 2]], c: &mut [[f64; 2]], ldc: usize) {
    let width = if n > 384 && n <= 2048 && crate::pool::threads() == 1 && a[..m * n].iter().fold(true, |ok, v| ok & v[0].is_finite() & v[1].is_finite()) {
        n.div_ceil(n.div_ceil(384)) // balanced reduction depth of blis::avx2_f64
    } else { 0 };
    gemm3m(crate::gemm_f64, &S64, [f64::MAX / 8.0, n as f64], width, None, Layout::ColMajor,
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
        && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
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
    let parallel = width != 0 && m*n*n >= 1<<24 && crate::pool::threads() > 1;
    let real: Real<f64> = if parallel { crate::blis::upper_f64 } else { crate::gemm_f64 };
    gemm3m(real, &S64, [f64::MAX / 8.0, n as f64], if parallel { 0 } else { width }, Some(FromC::Upper), Layout::ColMajor,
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
    if ta == CTranspose::NoTrans && dst == k && src == 0 && packed3m(m,n,k,a,lda,b,ld,bounded) { return }
    if ta == CTranspose::NoTrans && dst == k && src == 0 &&
        narrow(copy,m,n,k,a,lda,b,ld,bounded) { return }
    if m.max(n).max(k) > TILE {
        // Tiled reductions can revisit the source during writeback. Keep the
        // existing compact copy for this path, bounded by the solved panel.
        copy.clear(); copy.reserve(k*n);
        for col in b.chunks(ld).take(n) { copy.extend_from_slice(&col[src..src+k]) }
        zgemm(Layout::ColMajor, ta, CTranspose::NoTrans, m, n, k, neg, a, lda, copy, k, one, &mut b[dst..], ld);
    } else {
        gemm3m(crate::gemm_f64, &S64, [f64::MAX / 8.0, k as f64], 0, Some(FromC::Rows(src,dst)), Layout::ColMajor,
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
#[allow(clippy::too_many_arguments)]
fn packed3m(m: usize, n: usize, k: usize, a: &[[f64;2]], lda: usize, c: &mut [[f64;2]], ld: usize, bounded: bool) -> bool {
    if !(40..=256).contains(&k) || k%8 != 0 || m.min(n) < 48 || m.max(n) > 4096
        || crate::pool::threads() < 2 || !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
        || lda < m || ld < k+m
        || (k-1).checked_mul(lda).and_then(|x| x.checked_add(m)).is_none_or(|x| x > a.len())
        || (n-1).checked_mul(ld).and_then(|x| x.checked_add(k+m)).is_none_or(|x| x > c.len()) { return false }
    let (m8, n16) = (m.next_multiple_of(8), n.next_multiple_of(16));
    let (sa, sb, h) = (m8*k, n16*k, if m*n < 32768 { 16 } else { 32 });
    S64.with_borrow_mut(|s| {
        if s.len() < 3*(sa+sb) { s.resize(3*(sa+sb), 0.) }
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
            *peak = if known { 2e150 } else { pk.into_iter().fold(0., f64::max) };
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
                for (j, col) in out.into_iter().flatten().enumerate() { for (l, x) in col.iter_mut().enumerate() {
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
#[allow(clippy::too_many_arguments)]
fn narrow(copy: &mut Vec<[f64;2]>, m: usize, n: usize, k: usize, a: &[[f64;2]],
          lda: usize, c: &mut [[f64;2]], ldc: usize, bounded: bool) -> bool {
    if m < 64 || !(4..=32).contains(&n) || n%2 != 0 || !(1..=32).contains(&k)
        || !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return false }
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
        for ([r,d,s], c) in acc.into_iter().zip([x.as_mut_ptr(),y.as_mut_ptr()]) {
            let re = _mm256_sub_pd(r,d);
            let im = _mm256_sub_pd(_mm256_sub_pd(s,r),d);
            let neg = _mm256_set1_pd(-1.);
            let u = _mm256_sub_pd(_mm256_mul_pd(neg,re),_mm256_mul_pd(zero,im));
            let v = _mm256_add_pd(_mm256_mul_pd(neg,im),_mm256_mul_pd(zero,re));
            // SAFETY: x,y are disjoint columns with m live entries each.
            unsafe {
                for (j,val) in [_mm256_unpacklo_pd(u,v), _mm256_unpackhi_pd(u,v)].into_iter().enumerate() {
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
        let mx = peaks.into_iter().fold(T::from(0), |x, y| if x > y { x } else { y });
        let mut g = amax.lock().unwrap(); if mx > *g { *g = mx; }
    });
    amax.into_inner().unwrap()
}
/// The 3M core for T = f64 / f32 over the real GEMM `real` (crate::gemm_f64 / gemm_f32); `[lim, kf]` = [MAX / 8, k] in T.
#[allow(clippy::too_many_arguments)]
fn gemm3m<T>(real: Real<T>, scratch: &'static std::thread::LocalKey<RefCell<Vec<T>>>, [lim, kf]: [T; 2], upper_width: usize, sources: Option<FromC>, layout: Layout,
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
    let scalar = |dst: &mut [[T; 2]]| {
        // Unlike the plane products, scalar dots read A throughout writeback.
        let saved;
        let a = if upper {
            saved = dst.chunks(ldc).take(k).flat_map(|col| &col[..m]).copied().collect::<Vec<_>>();
            &saved[..]
        } else { a };
        let cj = |t, v: [T; 2]| if t == CTranspose::ConjTrans { [v[0], -v[1]] } else { v };
        for j in 0..n { for i in 0..m {
            let mut s = [zero; 2];
            for l in 0..k { let x = cj(ta, a[if upper { i+l*m } else { at(i,l) }]);
                let y = cj(tb, match shared {
                    Some(_) if upper && l > j => [zero;2],
                    Some((src,_)) => dst[src+bt(l,j)], None => b[bt(l,j)] });
                s = [s[0] + (x[0] * y[0] - x[1] * y[1]), s[1] + (x[0] * y[1] + x[1] * y[0])]; }
            let x = &mut dst[out + i + j * ldc];
            *x = ax(prior(x), s[0], s[1]);
        } }
    };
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
            let block = |pc: usize, al, be, x: &mut [[T; 2]], ld| gemm3m(real, scratch, [lim, kf], 0, None, Layout::ColMajor,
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
    scratch.with_borrow_mut(|s| {
        if s.len() < len { s.resize(len, zero); }
        let (pa, rest) = s[..len].split_at_mut(3 * sa.min(len));
        let (pb, pc) = rest.split_at_mut(3 * sb.min(len));
        // A single worker converts four interleaved complex entries per step.
        // Leave the global range test and all three real products in this driver.
        let vector = prod && !upper && beta == [one, zero] && ta == CTranspose::NoTrans && tb == ta
            && m%4 == 0 && k%4 == 0 && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
            && crate::pool::threads() == 1 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let slow = if vector {
            let b = shared.map_or(b, |(src,_)| &c[src..]);
            // SAFETY: checked f64 type and ISA. Staging reads both full sources before writing C.
            let (ma,mb) = unsafe { (bismuth_ukr_c64_4x1_split(a,lda,m,pa), bismuth_ukr_c64_4x1_split(b,ldb,k,pb)) };
            !(ma * mb * kf <= lim)
        } else { prod && !(split(big && sa >= 16384, cw(ac, sa), if upper { c } else { a }, lda, ar, ac, ta == CTranspose::ConjTrans, false, pa)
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
                    for (j, col) in rows.into_iter().take(n).enumerate() { combine(col, j, tmp) }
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
const KS: usize = 1152; const GP: usize = 2; const NB: usize = 16; // max K slab (3*384), 8-row panels per IC job, operators per batch
#[inline(always)] fn fmax(a: f64, b: f64) -> f64 { if a > b { a } else { b } }
#[inline(always)] fn imbal_pair(re: f64, im: f64) -> bool {
    let (a, b) = (re.abs(), im.abs()); a != 0. && b != 0. && (a > 1e9 * b || b > 1e9 * a)
}
#[inline(always)] fn imbal_slice(xs: &[[f64; 2]]) -> bool {
    let (mr, mi, sw) = xs.iter().fold((0f64, 0f64, false), |(r, i, s), &[a, b]| (fmax(r, a.abs()), fmax(i, b.abs()), s || imbal_pair(a, b)));
    sw || (mr > 0. && mi > 0. && (mr > 1e6 * mi || mi > 1e6 * mr))
}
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
                        unsafe { crate::ukr::bismuth_ukr_f64_8x6_auto(kk, pa.as_ptr(), pb.as_ptr(), tile[x * 96 + slot..].as_mut_ptr(), 8, al, (!(first0 && k0 == 0)) as u8 as f64) }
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
/// Two adjacent 8x6 packed products with shared B broadcasts. Each output
/// lane traverses K in the same order as two independent 8x6 calls.
///
/// # Safety
/// AVX-512F+FMA. Each A panel holds 8*K doubles, B holds 6*K, and each
/// destination exposes an 8x6 column-major tile with the supplied stride.
#[inline(never)]
#[target_feature(enable = "avx512f,fma")]
unsafe fn meson_ukr_f64_16x6(k: usize, a0: *const f64, a1: *const f64, b: *const f64,
                             c0: *mut f64, c1: *mut f64, ldc: usize, beta: f64) {
    use core::arch::x86_64::*;
    let (mut x, mut y) = ([_mm512_setzero_pd(); 6], [_mm512_setzero_pd(); 6]);
    for p in 0..k {
        // SAFETY: the caller provides two packed 8-row panels and six B
        // scalars for every K step.
        unsafe {
            let (u, v) = (_mm512_loadu_pd(a0.add(8*p)), _mm512_loadu_pd(a1.add(8*p)));
            for j in 0..6 {
                let w = _mm512_set1_pd(*b.add(6*p+j));
                x[j] = _mm512_fmadd_pd(u,w,x[j]);
                y[j] = _mm512_fmadd_pd(v,w,y[j]);
            }
        }
    }
    for j in 0..6 {
        // SAFETY: both destination columns contain eight writable doubles;
        // beta zero deliberately does not read their previous values.
        unsafe {
            let (u, v) = (c0.add(j*ldc), c1.add(j*ldc));
            if beta == 0. {
                _mm512_storeu_pd(u,x[j]); _mm512_storeu_pd(v,y[j]);
            } else {
                _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
                _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
            }
        }
    }
}
/// Two adjacent 16x6 products that share both packed A panels. Each output
/// lane traverses K in the same order as the independent 16x6 calls.
///
/// # Safety
/// AVX-512F+FMA. Both A panels hold 8*K doubles, both B panels hold 6*K,
/// and all four destinations expose disjoint 8x6 column-major tiles.
#[inline(never)]
#[target_feature(enable = "avx512f,fma")]
unsafe fn meson_ukr_f64_16x12(k: usize, a0: *const f64, a1: *const f64,
                              b0: *const f64, b1: *const f64,
                              c00: *mut f64, c10: *mut f64,
                              c01: *mut f64, c11: *mut f64,
                              ldc: usize, beta: f64) {
    use core::arch::x86_64::*;
    let (mut x0,mut x1,mut x2,mut x3,mut x4,mut x5) = (_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd());
    let (mut x6,mut x7,mut x8,mut x9,mut x10,mut x11) = (_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd());
    let (mut y0,mut y1,mut y2,mut y3,mut y4,mut y5) = (_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd());
    let (mut y6,mut y7,mut y8,mut y9,mut y10,mut y11) = (_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd(),_mm512_setzero_pd());
    for p in 0..k {
        // SAFETY: every packed panel contains its complete K step.
        unsafe {
            let (u, v) = (_mm512_loadu_pd(a0.add(8*p)), _mm512_loadu_pd(a1.add(8*p)));
            macro_rules! step { ($x:ident,$y:ident,$b:expr,$j:expr) => {{
                let w = _mm512_set1_pd(*$b.add(6*p+$j));
                $x = _mm512_fmadd_pd(u,w,$x); $y = _mm512_fmadd_pd(v,w,$y);
            }} }
            step!(x0,y0,b0,0); step!(x1,y1,b0,1); step!(x2,y2,b0,2);
            step!(x3,y3,b0,3); step!(x4,y4,b0,4); step!(x5,y5,b0,5);
            step!(x6,y6,b1,0); step!(x7,y7,b1,1); step!(x8,y8,b1,2);
            step!(x9,y9,b1,3); step!(x10,y10,b1,4); step!(x11,y11,b1,5);
        }
    }
    // SAFETY: every destination column contains eight writable doubles;
    // beta zero deliberately does not read its previous value.
    unsafe {
        macro_rules! store { ($x:ident,$y:ident,$c0:expr,$c1:expr,$j:expr) => {{
            let (u, v) = ($c0.add($j*ldc), $c1.add($j*ldc));
            if beta == 0. {
                _mm512_storeu_pd(u,$x); _mm512_storeu_pd(v,$y);
            } else {
                _mm512_storeu_pd(u,_mm512_add_pd($x,_mm512_loadu_pd(u)));
                _mm512_storeu_pd(v,_mm512_add_pd($y,_mm512_loadu_pd(v)));
            }
        }} }
        store!(x0,y0,c00,c10,0); store!(x1,y1,c00,c10,1); store!(x2,y2,c00,c10,2);
        store!(x3,y3,c00,c10,3); store!(x4,y4,c00,c10,4); store!(x5,y5,c00,c10,5);
        store!(x6,y6,c01,c11,0); store!(x7,y7,c01,c11,1); store!(x8,y8,c01,c11,2);
        store!(x9,y9,c01,c11,3); store!(x10,y10,c01,c11,4); store!(x11,y11,c01,c11,5);
    }
}
/// Three adjacent 8x6 packed products with one set of B broadcasts. This is
/// used only for the final three panels, replacing three independent 8x6
/// calls without reintroducing the rejected adjacent-pair trace route.
///
/// # Safety
/// AVX-512F+FMA. Each A panel holds 8*K doubles, B holds 6*K, and each
/// destination exposes an 8x6 column-major tile with the supplied stride.
#[inline(never)]
#[target_feature(enable = "avx512f,fma")]
unsafe fn meson_ukr_f64_24x6(k: usize, a0: *const f64, a1: *const f64, a2: *const f64, b: *const f64,
                             c0: *mut f64, c1: *mut f64, c2: *mut f64, ldc: usize, beta: f64) {
    use core::arch::x86_64::*;
    let (mut x, mut y, mut z) = ([_mm512_setzero_pd(); 6], [_mm512_setzero_pd(); 6], [_mm512_setzero_pd(); 6]);
    for p in 0..k {
        // SAFETY: the caller provides three packed 8-row panels and six B
        // scalars for every K step.
        unsafe {
            let (u, v, q) = (_mm512_loadu_pd(a0.add(8*p)), _mm512_loadu_pd(a1.add(8*p)), _mm512_loadu_pd(a2.add(8*p)));
            for j in 0..6 {
                let w = _mm512_set1_pd(*b.add(6*p+j));
                x[j] = _mm512_fmadd_pd(u,w,x[j]);
                y[j] = _mm512_fmadd_pd(v,w,y[j]);
                z[j] = _mm512_fmadd_pd(q,w,z[j]);
            }
        }
    }
    for j in 0..6 {
        // SAFETY: all destination columns contain eight writable doubles;
        // beta zero deliberately does not read their previous values.
        unsafe {
            let (u, v, q) = (c0.add(j*ldc), c1.add(j*ldc), c2.add(j*ldc));
            if beta == 0. {
                _mm512_storeu_pd(u,x[j]); _mm512_storeu_pd(v,y[j]); _mm512_storeu_pd(q,z[j]);
            } else {
                _mm512_storeu_pd(u,_mm512_add_pd(x[j],_mm512_loadu_pd(u)));
                _mm512_storeu_pd(v,_mm512_add_pd(y[j],_mm512_loadu_pd(v)));
                _mm512_storeu_pd(q,_mm512_add_pd(z[j],_mm512_loadu_pd(q)));
            }
        }
    }
}
/// Pack one bank at a time in batches of up to NB non-diagonal operators.
/// For each depth slab of up to KS and each column slab, share the two
/// packed propagator halves across the batch. Each job packs up to GP
/// eight-row panels, evaluates both halves in increasing depth order,
/// and stores its disjoint output slices directly. The source bank writes
/// a transpose. An imbalance can select four real products instead of three.
/// Requires AVX2/FMA and h >= 64. If a bank lacks a dense operator or a
/// range check fails, the caller discards any partially written workspace.
fn meson_fast(h: usize, n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
              ops: &mut [[f64; 2]]) -> bool {
    use {std::sync::atomic::{AtomicBool, Ordering::Relaxed}, MesonOp::{Cross, Paired}};
    let (s, np, bad) = (sink.len(), h.div_ceil(8), AtomicBool::new(false));
    let (ng, ks_max) = (np.div_ceil(GP), h.min(KS));
    // Avoid repacking A across column slabs when both packed propagator halves stay within a bounded shared footprint.
    let nc = if n.saturating_mul(h) <= (16 << 20) / 48 { n.div_ceil(6) * 6 } else {
        n.div_ceil(n.div_ceil(((11 << 20) / (48 * ks_max)).clamp(120, 408) / 6 * 6)).div_ceil(6) * 6
    };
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
                S64.with(|cell| {
                    let (mut ap, mut ok) = (cell.borrow_mut(), true); // A planes: panel x, plane p, (l, i) at (x * 3 + p) * 8ks + 8l + i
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
                    // Keep two adjacent B panels together only in the full two-A-panel AVX-512 job.
                    // The second tile half is unused by every fallback and by a final odd B panel.
                    let mut tile = [0.; GP * 288];
                    let avx512 = rows == 2 && is_x86_feature_detected!("avx512f");
                    for blk in 0..2 { // Cross swaps the two row blocks and negates the second one
                        let (src, a) = if cross { (1 - blk, if blk == 0 { 1. } else { -1. }) } else { (blk, 1.) };
                        let b = &bp[src * spn * 18 * ks..];
                        let mut jp = 0;
                        while jp < spn {
                            let paired = avx512 && spn >= 24 && jp + 1 < spn;
                            let panels = if paired { 2 } else { 1 };
                            for p in 0..3 { for k0 in (0..ks).step_by(kg) {
                                let (kk, pb) = (kg.min(ks - k0), &b[(jp * 3 + p) * 6 * ks + 6 * k0..]);
                                if paired {
                                    let pb1 = &b[((jp + 1) * 3 + p) * 6 * ks + 6 * k0..];
                                    let (first, second) = tile.split_at_mut(GP * 144);
                                    let (lo0, hi0) = first.split_at_mut(144);
                                    let (lo1, hi1) = second.split_at_mut(144);
                                    let (pa0, pa1) = (&ap[p * 8 * ks + 8 * k0..], &ap[(3 + p) * 8 * ks + 8 * k0..]);
                                    // SAFETY: both A panels and both adjacent B panels contain kk K steps,
                                    // and all four 8x6 destinations are disjoint.
                                    unsafe { meson_ukr_f64_16x12(kk,pa0.as_ptr(),pa1.as_ptr(),pb.as_ptr(),pb1.as_ptr(),lo0[p*48..].as_mut_ptr(),hi0[p*48..].as_mut_ptr(),lo1[p*48..].as_mut_ptr(),hi1[p*48..].as_mut_ptr(),8,(k0>0) as u8 as f64) }
                                } else if avx512 {
                                    let (lo, hi) = tile[..GP * 144].split_at_mut(144);
                                    let (pa0, pa1) = (&ap[p * 8 * ks + 8 * k0..], &ap[(3 + p) * 8 * ks + 8 * k0..]);
                                    // SAFETY: both A panels have 8*kk entries, B has 6*kk, and the two disjoint tiles are 8x6.
                                    unsafe { meson_ukr_f64_16x6(kk,pa0.as_ptr(),pa1.as_ptr(),pb.as_ptr(),lo[p*48..].as_mut_ptr(),hi[p*48..].as_mut_ptr(),8,(k0>0) as u8 as f64) }
                                } else { for x in 0..rows {
                                    let pa = &ap[(x * 3 + p) * 8 * ks + 8 * k0..];
                                    let t = &mut tile[(x * 3 + p) * 48..][..48];
                                    // SAFETY: AVX2/FMA detected by the caller; panels and destination tile have the required bounds.
                                    unsafe { crate::ukr::bismuth_ukr_f64_8x6_auto(kk,pa.as_ptr(),pb.as_ptr(),t.as_mut_ptr(),8,1.,(k0>0) as u8 as f64) }
                                } }
                            } }
                            for offset in 0..panels {
                                let panel = jp + offset;
                                let current = &tile[offset * GP * 144..][..GP * 144];
                                let cw = 6.min(w - 6 * panel); // the last panel of a slab can hold fewer than 6 real columns
                                for (x, v) in current.chunks_exact(144).enumerate().take(rows) {
                                    let mr = 8.min(m_g - 8 * x);
                                    let z = |e: usize| { // planes (p1, p2, p3) -> (re, im), stored straight to dst
                                        let (re, im) = (v[e] - v[48 + e], v[96 + e] - v[e] - v[48 + e]);
                                        [0. + (a * re - 0. * im), 0. + (a * im + 0. * re)]
                                    };
                                    let put = |d: &mut [f64; 2], e: usize| { let val = z(e); if ks0 == 0 { *d = val } else { d[0] += val[0]; d[1] += val[1] } };
                                    if sunk { for jj in 0..cw { for (i, d) in vw[(6 * panel + jj) * 2 + blk][8 * x..][..mr].iter_mut().enumerate() { put(d, 8 * jj + i) } } }
                                    else { for i in 0..mr { for (jj, d) in vw[blk * m_g + 8 * x + i][6 * panel..][..cw].iter_mut().enumerate() { put(d, 8 * jj + i) } } }
                                }
                            }
                            jp += panels;
                        }
                    }
                });
            });
        }
    }
    !bad.into_inner()
}

#[inline(always)]
fn quarter_turn([r, i]: [f64; 2], turn: i8) -> [f64; 2] {
    if turn > 0 { [-i, r] } else { [i, -r] }
}
fn quarter_turn_relation(a: &[[f64; 2]], b: &[[f64; 2]]) -> i8 {
    if a.len() != b.len() { return 0 }
    if a.iter().zip(b).all(|(&x, &y)| x == quarter_turn(y, 1)) { 1 }
    else if a.iter().zip(b).all(|(&x, &y)| x == quarter_turn(y, -1)) { -1 }
    else { 0 }
}
fn quarter_links(sink: &[MesonOp<'_>], source: &[MesonOp<'_>]) -> Vec<(bool, usize, usize, i8)> {
    use MesonOp::{Cross, Paired};
    let s = sink.len();
    let mut links = vec![];
    for (base, bank) in [(0, sink), (s, source)] {
        for (ci, c) in bank.iter().enumerate() { if let Cross(hc) = *c {
            for (pi, p) in bank.iter().enumerate() { if let Paired(hp) = *p {
                if links.iter().any(|&(_, _, q, _)| q == base + pi) { continue }
                let turn = quarter_turn_relation(hc, hp);
                if turn != 0 { links.push((base == 0, base + ci, base + pi, turn)); break }
            } }
        } }
    }
    links
}
/// Share a Paired projection with a Cross operator whose dense block is
/// exactly +/-i times it. Returns None for unrelated banks, leaving the
/// established meson_fast code and arithmetic untouched.
fn meson_fast_related(h: usize, n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
                      ops: &mut [[f64; 2]]) -> Option<bool> {
    use MesonOp::Diagonal;
    let (s, links) = (sink.len(), quarter_links(sink, source));
    if links.is_empty() { return None }
    let (mut ss, mut tt) = (sink.to_vec(), source.to_vec());
    for &(_, q, _, _) in &links {
        if q < s { ss[q] = Diagonal(&[]) } else { tt[q - s] = Diagonal(&[]) }
    }
    if !meson_fast(h, n, &ss, &tt, forward, reverse, ops) { return Some(false) }
    let nn = n * n;
    for (sunk, cq, pq, turn) in links {
        let (cross, pair): (&mut [[f64; 2]], &[[f64; 2]]) = if cq < pq {
            let (lo, hi) = ops.split_at_mut(pq * nn);
            (&mut lo[cq * nn..][..nn], &hi[..nn])
        } else {
            let (lo, hi) = ops.split_at_mut(cq * nn);
            (&mut hi[..nn], &lo[pq * nn..][..nn])
        };
        if sunk { for (c, p) in cross.chunks_mut(n).zip(pair.chunks(n)) {
            let (ct, cb) = c.split_at_mut(h); let (pt, pb) = p.split_at(h);
            for i in 0..h { ct[i] = quarter_turn(pb[i], turn); cb[i] = quarter_turn(pt[i], -turn) }
        } } else {
            let (ct, cb) = cross.split_at_mut(n*h); let (pt, pb) = pair.split_at(n*h);
            for i in 0..n*h { ct[i] = quarter_turn(pb[i], turn); cb[i] = quarter_turn(pt[i], -turn) }
        }
    }
    Some(true)
}
/// MC3 (private) trace product `p[i + s * j] = sum over x < len of u[x + ld * i] * w[x + ld * j]`, bit for bit the serial Trans/NoTrans
/// [`zgemm`] (alpha 1, beta 0) on finite data: K in TILE parts, in each the real driver's balanced K groups (at most 384), 3M planes of
/// 8-row (U) and 6-column (W) panels packed straight from the banks, absent lanes zero, private 8 x 6 tiles kept across the groups
/// (beta 0, then 1), one recombination per part onto +0 sums and, for two parts, zgemm's unit epilogue. Returns false, `p` untouched,
/// off its shape (AVX2/FMA, s and t in 8..=32, len in 256..=CHUNK) or if a component read is NaN or above 1e145 in magnitude: accepted
/// plane products stay below 4e290 * 4096 < MAX / 8, where zgemm takes this route too. Scratch is S64, released before returning.
fn meson_trace(s: usize, t: usize, len: usize, u: &[[f64; 2]], w: &[[f64; 2]], ld: usize, p: &mut [[f64; 2]]) -> bool {
    trace_with(s, t, len, u, w, ld, p, None, None, None)
}
// Dense slots are in sink then source order. A nonzero turn names a virtual
// Cross block. Swap halves exactly as in meson_fast_related, even when a
// trace panel starts mid-half or crosses multiple half boundaries.
fn dense_lane<'a>(n: usize, sunk: bool, (slot, turn): (usize, i8), start: usize,
                  ops: &'a [[f64; 2]], dst: &'a mut [[f64; 2]]) -> &'a [[f64; 2]] {
    let a = &ops[slot*n*n..][..n*n];
    if turn == 0 { return &a[start..][..dst.len()] }
    let half = if sunk { n/2 } else { n*n/2 };
    let mut pos = 0;
    while pos < dst.len() {
        let x = start + pos;
        let size = (half - x%half).min(dst.len()-pos);
        let (from, sign) = if x/half%2 == 0 { (x+half,turn) } else { (x-half,-turn) };
        for (y, &z) in dst[pos..pos+size].iter_mut().zip(&a[from..from+size]) { *y = quarter_turn(z, sign) }
        pos += size;
    }
    dst
}
struct Lead<'a, 'b> { slots: &'a [(usize, i8)], n: usize, c0: usize, sink: &'a [MesonOp<'b>], source: &'a [MesonOp<'b>], forward: &'a [[f64; 2]], reverse: &'a [[f64; 2]] }
/// Fills lane `k` of `dg` (384 apart) with trace entries `xs..xs + kk` of the block `ops[k]` stores on the dense path, the same
/// products: `U = d[x % n] F[x]` (`sunk`), `W = d[x / n] R[x % n * n + x / n]`. Runs down one column at a time, one division per call.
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
#[allow(clippy::too_many_arguments)]
fn trace_with(s: usize, t: usize, len: usize, u: &[[f64; 2]], w: &[[f64; 2]], ld: usize, p: &mut [[f64; 2]], lead: Option<&Lead>,
              norms: Option<&Mutex<Vec<[f64; 4]>>>, phases: Option<&Mutex<Vec<u8>>>) -> bool {
    static Z: [[f64; 2]; 384] = [[0.; 2]; 384]; // what the lanes past the last operator read
    let min_len = if lead.is_some() { 1 } else { 256 };
    if !((8..=32).contains(&s) && (8..=32).contains(&t) && (min_len..=CHUNK).contains(&len)
        && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return false }
    let (sp, tp, (ds, dt), mut loc, mut phase) = (s.div_ceil(8), t.div_ceil(6), lead.map_or((0, 0), |e| (e.sink.len(), e.source.len())), [[0f64; 4]; 64], [3u8; 64]);
    S64.with_borrow_mut(|sc| {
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
                    let mut lanes = dg.chunks_mut(384);
                    let ln: [&[[f64; 2]]; 6] = std::array::from_fn(|j| {
                        let p = 6 * q + j;
                        if let Some(e) = lead {
                            let tmp = &mut lanes.next().unwrap()[..kk];
                            if p < dt { tmp } else if p >= t { &Z[..kk] }
                            else { dense_lane(e.n, false, e.slots[s - ds + p - dt], e.c0 + x0, w, tmp) }
                        } else if p < t { &w[x0 + ld * p..][..kk] } else { &Z[..kk] }
                    });
                    let (re, rest) = pan.as_chunks_mut::<6>().0.split_at_mut(kk);
                    let (im, sum) = rest.split_at_mut(kk);
                    for (l, ((re, im), sum)) in re.iter_mut().zip(&mut *im).zip(sum).enumerate() {
                        let v: [[f64; 2]; 6] = std::array::from_fn(|j| ln[j][l]);
                        for j in 0..6 {
                            ok &= (v[j][0].abs() <= 1e145) & (v[j][1].abs() <= 1e145);
                            (re[j], im[j], sum[j]) = (v[j][0], v[j][1], v[j][0] + v[j][1]);
                            let p = s + 6*q+j;
                            if phases.is_some() && 6*q+j < t && phase[p] != 0 { phase[p] &= (v[j][1] == v[j][0]) as u8 | ((v[j][1] == -v[j][0]) as u8) << 1; }
                        }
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
                    let mut lanes = dg.chunks_mut(384);
                    let ln: [&[[f64; 2]]; 8] = std::array::from_fn(|i| {
                        let p = 8 * q + i;
                        if let Some(e) = lead {
                            let tmp = &mut lanes.next().unwrap()[..kk];
                            if p < ds { tmp } else if p >= s { &Z[..kk] }
                            else { dense_lane(e.n, true, e.slots[p - ds], e.c0 + x0, u, tmp) }
                        } else if p < s { &u[x0 + ld * p..][..kk] } else { &Z[..kk] }
                    });
                    let (re, rest) = pan.as_chunks_mut::<8>().0.split_at_mut(kk);
                    let (im, sum) = rest.split_at_mut(kk);
                    for (l, ((re, im), sum)) in re.iter_mut().zip(&mut *im).zip(sum).enumerate() {
                        let v: [[f64; 2]; 8] = std::array::from_fn(|i| ln[i][l]);
                        for i in 0..8 {
                            ok &= (v[i][0].abs() <= 1e145) & (v[i][1].abs() <= 1e145);
                            (re[i], im[i], sum[i]) = (v[i][0], v[i][1], v[i][0] + v[i][1]);
                            let p = 8*q+i;
                            if phases.is_some() && p < s && phase[p] != 0 { phase[p] &= (v[i][1] == v[i][0]) as u8 | ((v[i][1] == -v[i][0]) as u8) << 1; }
                        }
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
                let avx512 = is_x86_feature_detected!("avx512f");
                for c in 0..3 { for (jp, row) in tiles.chunks_mut(sp).enumerate() { // one W panel, adjacent U panels
                    let pb = &bp[(jp * 3 + c) * 6 * kk..][..6 * kk];
                    let mut ip = 0;
                    while ip < sp {
                        if sp - ip == 3 && avx512 {
                            let (lo, hi) = row.split_at_mut(ip + 2);
                            let (first, second) = lo.split_at_mut(ip + 1);
                            let (a0, a1, a2) = (&ap[(ip * 3 + c) * 8 * kk..][..8 * kk], &ap[((ip + 1) * 3 + c) * 8 * kk..][..8 * kk], &ap[((ip + 2) * 3 + c) * 8 * kk..][..8 * kk]);
                            // SAFETY: the three disjoint tiles expose 8x6 blocks, all packed A panels hold 8kk doubles,
                            // and the shared packed B panel holds 6kk. Each lane keeps the established increasing-K order.
                            unsafe { meson_ukr_f64_24x6(kk, a0.as_ptr(), a1.as_ptr(), a2.as_ptr(), pb.as_ptr(), first[ip][48 * c..].as_mut_ptr(), second[0][48 * c..].as_mut_ptr(), hi[0][48 * c..].as_mut_ptr(), 8, (k0 > 0) as u8 as f64) }
                            ip += 3;
                        } else {
                            let pa = &ap[(ip * 3 + c) * 8 * kk..][..8 * kk];
                            // SAFETY: AVX2/FMA detected above. The packed panels and exclusive 8x6 destination have the required bounds.
                            unsafe { crate::ukr::bismuth_ukr_f64_8x6_auto(kk, pa.as_ptr(), pb.as_ptr(), row[ip][48 * c..].as_mut_ptr(), 8, 1., (k0 > 0) as u8 as f64) }
                            ip += 1;
                        }
                    }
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
        if let Some(ph) = phases { for (d, a) in ph.lock().unwrap().iter_mut().zip(phase) { *d &= a; } }
        true
    })
}
/// Compute the connected meson table `out[i + sink.len() * j] = -Tr((sink[i] * forward) * (source[j] * reverse))` for every sink `i`
/// and source `j`, full complex (no conjugation, no factor 2). `forward` and `reverse` are `n x n` complex column-major.
/// Each operator is applied once (`U_i = sink_i F`, `W_j = (source_j R)^T`, using [`zgemm`] or row scaling), then
/// every pair is one dot over the `n^2` trace index in chunks of at most 4096 elements,
/// summed in increasing chunk order. Floating-point results can differ from a single continuous dot.
///
/// For any operator pair, a sufficiently small finite real or imaginary
/// component relative to the operand norms triggers a separate check.
/// This exactly accumulates products of the **rounded** operator outputs
/// for that component and rounds the trace once. A finite correction
/// replaces the component, preserving its sign if both values are zero.
/// Rounding lost during an operator application can still affect the
/// answer, including a small result produced by cancellation.
///
/// `work` is caller-owned scratch, grown only (never shrunk) to at most `(sink.len() + source.len()) * n^2 + ceil(n^2 / 4096) *
/// sink.len() * source.len()` elements (16 bytes each); when the fast path below generates `ds` leading sink and `dt` leading
/// source `Diagonal` operators during the trace instead of storing them, `ds + dt` fewer blocks of `n^2` can suffice. Its contents
/// on entry and return are unspecified. Empty banks still require valid inputs and leave the output untouched.
///
/// The packed operator path needs AVX2/FMA, at least four workers,
/// `n >= 128` and at least eight operators per bank. Unsupported bank
/// layouts or values fall back to the general path. Packed panels, output
/// views and worker buffers are separate from `work`.
///
/// For many triggered components the vector check may also reserve up to
/// 32 MiB for shared partial sums. Each worker can regenerate up to 16
/// diagonal blocks of 768 complex values (192 KiB) at a time.
/// Unavailable shared storage or unsupported inputs use scalar checks.
///
/// # Panics
/// If `n` is zero or odd, `forward` or `reverse` is not exactly `n * n` long, a `Diagonal` is not `n` long, a `Paired` or
/// `Cross` is not `(n / 2)^2` long, `out.len() != sink.len() * source.len()`, or any size computation overflows `usize`.
pub fn meson_correlators(n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
                         work: &mut Vec<[f64; 2]>, out: &mut [[f64; 2]]) {
    use MesonOp::{Cross, Diagonal, Paired};
    assert!(n > 0 && n % 2 == 0, "meson_correlators: n = {n} must be even and positive");
    let (h, nn, (s, t)) = (n / 2, n.checked_mul(n).expect("n * n overflows"), (sink.len(), source.len()));
    assert!(forward.len() == nn && reverse.len() == nn, "meson_correlators: forward and reverse must hold n * n entries");
    for op in sink.iter().chain(source) {
        let (len, want) = match *op { Diagonal(d) => (d.len(), n), Paired(m) | Cross(m) => (m.len(), h * h) };
        assert!(len == want, "meson_correlators: operator has {len} entries, expected {want}");
    }
    let pairs = s.checked_mul(t).filter(|&p| p == out.len()).expect("meson_correlators: out.len() != sink.len() * source.len()");
    let ops = (s + t).checked_mul(nn).expect("operator scratch size overflows");
    let need = nn.div_ceil(CHUNK).checked_mul(pairs).and_then(|p| p.checked_add(ops)).expect("scratch size overflows");
    if pairs == 0 { return; }
    // Packed tiled meson path: >= 4 threads, any h >= 64 (arbitrary even/odd block size), AVX2/FMA.
    const COMPACT_THREADS: usize = 4;
    const FAST_THREADS: usize = 4;
    let (threads, avx) = (crate::pool::threads(), is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let guard = h >= 64 && avx; // shared by both thresholds
    let wide = threads >= FAST_THREADS && guard;
    if threads >= COMPACT_THREADS && guard && meson_compact(n, sink, source, forward, reverse, work, out) { return } // MC6; on a decline nothing was written to out
    grow_meson(work, need);
    let (ops, parts) = work[..need].split_at_mut(ops);
    let big = s.saturating_add(t).saturating_mul(nn) >= 1 << 14; // below this the pool costs more than it saves
    // MC2b: pack eligible banks. A range miss reruns the general path.
    let fast = wide && s >= 8 && t >= 8 && meson_fast_related(h, n, sink, source, forward, reverse, ops)
        .unwrap_or_else(|| meson_fast(h, n, sink, source, forward, reverse, ops));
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
        if n >= 256 && meson_trace(s, t, len, &u[c0..], &w[c0..], nn, p) { return } // MC3; when it declines, p is untouched
        zgemm(Layout::ColMajor, CTranspose::Trans, CTranspose::NoTrans, s, t, len, [1., 0.], &u[c0..], nn, &w[c0..], nn, [0.; 2], p, s);
    });
    fold(parts, out);
    let norms: Vec<[f64; 4]> = ops.chunks(nn).map(|b| b.iter().fold([0.; 4], |mut m, &[r, i]| {
        let (ar, ai) = (r.abs(), i.abs()); m[0] += ar; m[1] = fmax(m[1], ar); m[2] += ai; m[3] = fmax(m[3], ai); m
    })).collect();
    verify_cancelled(n, sink, source, forward, reverse, ops, &[], 0, 0, &norms, None, out);
}
const TRACE_TILE: usize = 768; // 1536 products, each digit contribution <= 2^52 in magnitude
fn trace_bounds(a: &[[f64; 2]]) -> (i32,i32) {
    let (mut lo, mut hi) = (2047,0);
    for &v in a.as_flattened() {
        let r = v.abs().to_bits();
        let e = (r >> 52) as i32;
        if r != 0 { lo = lo.min(e); }
        hi = hi.max(e);
    }
    if lo == 0 || hi == 2047 { (-4096,4096) } // nonfinite or subnormal, use original products
    else if hi == 0 { (0,0) }
    else { (lo-1023,hi-1023) }
}

/// A tile's exact product sum is sum(d[k] * 2^(e-52*(k+1))).
/// Each signed word splits into two exactly representable binary64 terms.
#[derive(Clone, Copy, Default)]
struct TraceDigits { e: i32, d: [i64; 4] }
impl TraceDigits {
    fn terms(self) -> impl Iterator<Item=(f64,f64)> {
        self.d.into_iter().enumerate().flat_map(move |(k, v)| {
            let p = self.e - 52 * (k as i32 + 1);
            let pow = |b: i32| f64::from_bits(((b + 1023) as u64) << 52);
            [(v as u32 as f64, pow(p)), ((v >> 32) as f64, pow(p + 32))]
        })
    }
}

/// Subtract the center bits modulo 2^64. Each of at most 1536 real
/// products contributes at most 2^52 units to a grid (two half-grid
/// remainders), so the unbiased signed total fits in i64.
///
/// # Safety
/// AVX2/FMA, nearest rounding. Equal even lengths <=768. With e four
/// above the sum of maximum unbiased exponents, the combined spread must
/// be <=48 (<=100 with WIDE). All inputs are normal or zero and -800 <= e <= 900.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f64_4x1_trace<const WIDE:bool>(a: &[[f64;2]], b: &[[f64;2]], e: i32, imag: bool) -> TraceDigits {
    use core::arch::x86_64::*;
    let center = |p: i32| (((p + 1023) as i64) << 52) + (1 << 51);
    let bias = |p: i32| _mm256_set1_pd(f64::from_bits(center(p) as u64));
    let (h,m,l) = (bias(e), bias(e-52), bias(e-104));
    let (mut x,mut y,mut z) = (_mm256_setzero_si256(),_mm256_setzero_si256(),_mm256_setzero_si256());
    let mut bottom = _mm256_setzero_si256();
    let last = bias(e-156);
    for (u,w) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        // SAFETY: two adjacent complex entries hold four doubles each load.
        let (s,t) = unsafe { (_mm256_loadu_pd(u.as_ptr().cast()), _mm256_loadu_pd(w.as_ptr().cast())) };
        let t = if imag { _mm256_permute_pd::<5>(t) } else { _mm256_xor_pd(t,_mm256_set_pd(-0.,0.,-0.,0.)) };
        // Exact xy = p+q. Adding a center rounds to its grid. Subtracting
        // it and the resulting high part is exact (Sterbenz). The tails
        // of p and q lie on the middle and low grids respectively for
        // spread <=48. WIDE adds one grid to each (52 extra bits).
        let p = _mm256_mul_pd(s,t);
        let q = _mm256_fmsub_pd(s,t,p);
        let hi = _mm256_add_pd(h,p);
        let r = _mm256_sub_pd(p,_mm256_sub_pd(hi,h));
        let a1 = _mm256_add_pd(m,r);
        let a2 = _mm256_add_pd(m,q);
        let rem = _mm256_sub_pd(q,_mm256_sub_pd(a2,m));
        let lo = _mm256_add_pd(l,rem);
        if WIDE {
            let lo1 = _mm256_add_pd(l,_mm256_sub_pd(r,_mm256_sub_pd(a1,m)));
            let tail = _mm256_add_pd(last,_mm256_sub_pd(rem,_mm256_sub_pd(lo,l)));
            z = _mm256_add_epi64(z,_mm256_castpd_si256(lo1));
            bottom = _mm256_add_epi64(bottom,_mm256_castpd_si256(tail));
        }
        x = _mm256_add_epi64(x,_mm256_castpd_si256(hi));
        y = _mm256_add_epi64(y,_mm256_add_epi64(_mm256_castpd_si256(a1),_mm256_castpd_si256(a2)));
        z = _mm256_add_epi64(z,_mm256_castpd_si256(lo));
    }
    let sum = |v: __m256i, c: i64| {
        // SAFETY: four integer lanes, no alignment needed for a value cast.
        let lanes = unsafe { core::mem::transmute::<__m256i,[i64;4]>(v) };
        let total = lanes.into_iter().fold(0i64,i64::wrapping_add);
        total.wrapping_sub(c.wrapping_mul(2*a.len() as i64))
    };
    let y = sum(y,center(e-52).wrapping_mul(2));
    let z = sum(z,center(e-104).wrapping_mul(if WIDE {2} else {1}));
    let t = if WIDE { sum(bottom,center(e-156)) } else { 0 };
    TraceDigits { e, d: [sum(x,center(e)),y,z,t] }
}

/// AVX-512 form of the exact trace tile. Integer lane reduction is modulo
/// 2^64, so combining eight rather than four lanes preserves the exact digits.
///
/// # Safety
/// AVX-512F+FMA, nearest rounding. Equal lengths divisible by four and the
/// same exponent bounds as [`bismuth_ukr_f64_4x1_trace`].
#[inline(never)]
#[target_feature(enable = "avx512f,fma")]
unsafe fn bismuth_ukr_f64_8x1_trace<const WIDE:bool>(a: &[[f64;2]], b: &[[f64;2]], e: i32, imag: bool) -> TraceDigits {
    use core::arch::x86_64::*;
    let center = |p: i32| (((p + 1023) as i64) << 52) + (1 << 51);
    let bias = |p: i32| _mm512_set1_pd(f64::from_bits(center(p) as u64));
    let (h,m,l) = (bias(e), bias(e-52), bias(e-104));
    let (mut x,mut y,mut z) = (_mm512_setzero_si512(),_mm512_setzero_si512(),_mm512_setzero_si512());
    let mut bottom = _mm512_setzero_si512();
    let last = bias(e-156);
    for (u,w) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        // SAFETY: four adjacent complex entries hold eight doubles each.
        let (s,t) = unsafe { (_mm512_loadu_pd(u.as_ptr().cast()), _mm512_loadu_pd(w.as_ptr().cast())) };
        let t = if imag { _mm512_permute_pd::<0x55>(t) } else {
            let signs = _mm512_set_epi64(i64::MIN,0,i64::MIN,0,i64::MIN,0,i64::MIN,0);
            _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(t),signs))
        };
        let p = _mm512_mul_pd(s,t);
        let q = _mm512_fmsub_pd(s,t,p);
        let hi = _mm512_add_pd(h,p);
        let r = _mm512_sub_pd(p,_mm512_sub_pd(hi,h));
        let a1 = _mm512_add_pd(m,r);
        let a2 = _mm512_add_pd(m,q);
        let rem = _mm512_sub_pd(q,_mm512_sub_pd(a2,m));
        let lo = _mm512_add_pd(l,rem);
        if WIDE {
            let lo1 = _mm512_add_pd(l,_mm512_sub_pd(r,_mm512_sub_pd(a1,m)));
            let tail = _mm512_add_pd(last,_mm512_sub_pd(rem,_mm512_sub_pd(lo,l)));
            z = _mm512_add_epi64(z,_mm512_castpd_si512(lo1));
            bottom = _mm512_add_epi64(bottom,_mm512_castpd_si512(tail));
        }
        x = _mm512_add_epi64(x,_mm512_castpd_si512(hi));
        y = _mm512_add_epi64(y,_mm512_add_epi64(_mm512_castpd_si512(a1),_mm512_castpd_si512(a2)));
        z = _mm512_add_epi64(z,_mm512_castpd_si512(lo));
    }
    let sum = |v: __m512i, c: i64| {
        // SAFETY: eight integer lanes; addition is deliberately wrapping.
        let lanes = unsafe { core::mem::transmute::<__m512i,[i64;8]>(v) };
        let total = lanes.into_iter().fold(0i64,i64::wrapping_add);
        total.wrapping_sub(c.wrapping_mul(2*a.len() as i64))
    };
    let y = sum(y,center(e-52).wrapping_mul(2));
    let z = sum(z,center(e-104).wrapping_mul(if WIDE {2} else {1}));
    let t = if WIDE { sum(bottom,center(e-156)) } else { 0 };
    TraceDigits { e, d: [sum(x,center(e)),y,z,t] }
}

#[test]
fn trace_bounds_distinguish_zero_and_subnormal() {
    assert_eq!(trace_bounds(&[[-0., 0.]]), (0,0));
    assert_eq!(trace_bounds(&[[1., 0.],[-8., 0.25]]), (-2,3));
    for v in [f64::from_bits(1), f64::NAN, f64::INFINITY] {
        assert_eq!(trace_bounds(&[[0., -v]]), (-4096,4096));
    }
}

#[test]
fn opposite_exact_phases_skip_only_zero_imaginary_repairs() {
    let d = [1., 1.];
    let bank = [MesonOp::Diagonal(&d)];
    let forward = [[1., 1.]; 4];
    let norms = [[4., 1., 4., 1.]; 2];
    let mut out = [[100., -0.]];
    let opposite = [[1., -1.]; 4];
    verify_cancelled(2, &bank, &bank, &forward, &opposite, &[], &[], 1, 1, &norms, Some(&[1, 2]), &mut out);
    assert_eq!(out[0][1].to_bits(), (-0f64).to_bits());
    let same = [[1., 1.]; 4];
    verify_cancelled(2, &bank, &bank, &forward, &same, &[], &[], 1, 1, &norms, Some(&[1, 1]), &mut out);
    assert_eq!(out[0][1], -8.);
}

#[test]
fn mixed_trace_tiles_match_original_products() {
    // Uneven final tile, both compact diagonals, both components, subnormal,
    // a range miss, and a narrow/wide transition. Force both checks with
    // deliberately loose norm bounds. Compare to the original scalar path.
    let n = 70;
    let nn = n*n;
    let d: Vec<_> = (0..n).map(|k| (k as f64 - 28.)/31.).collect();
    let m = vec![[0.;2]; nn/4];
    let bank = [MesonOp::Diagonal(&d), MesonOp::Cross(&m), MesonOp::Paired(&m)];
    let mut state = 1309165u64;
    let mut value = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state as i64 as f64)*2f64.powi(-63)
    };
    let mut ops: Vec<_> = (0..4*nn).map(|_| [value(), value()]).collect();
    for (q,v) in [f64::from_bits(1),2f64.powi(-300),2f64.powi(-56),0.,2f64.powi(200)].into_iter().enumerate() {
        ops[q*TRACE_TILE][0] = v;
    }
    let f = &ops[nn..2*nn];
    let r = &ops[3*nn..];
    let mut out = [[-0.,0.];9];
    verify_cancelled(n,&bank,&bank,f,r,&ops,&[],1,1,&[[1e12;4];6],None,&mut out);
    for (x,o) in out.iter().enumerate() {
        let (i,j) = (x%3,x/3);
        for k in 0..2 {
            let ideal = crate::cholesky::inverse_dot((0..nn).flat_map(|p| {
                let (row,col) = (p%n,p/n);
                let a = if i==0 { f[p].map(|v| d[row]*v) } else { ops[(i-1)*nn+p] };
                let b = if j==0 { r[row*n+col].map(|v| d[col]*v) } else { ops[(1+j)*nn+p] };
                [(a[0],b[k]),(if k==0 { -a[1] } else { a[1] },b[1-k])]
            }),1.);
            assert_eq!(o[k].to_bits(),ideal.to_bits(),"{x} {k}");
        }
    }
}

/// Structural cancellation verifier: checks every (sink, source) pair against overflow-free (L1, max) bounds for Re, Im,
/// and 3M cross-talk. Any entry whose Re or Im cancelled below 1e-11 of its bound is recomputed via exact Kulisch `inverse_dot`
/// over the 4M-safe `U_i, W_j` (on-the-fly for leading compact `Diagonal` ops, stored in `ops` for all others).
#[allow(clippy::too_many_arguments)]
fn verify_cancelled(n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
                    ops: &[[f64; 2]], slots: &[(usize, i8)], ds: usize, dt: usize, norms: &[[f64; 4]], phases: Option<&[u8]>, out: &mut [[f64; 2]]) {
    let (s, nn) = (sink.len(), n * n);
    let get = |sunk: bool, idx: usize, col: usize, row: usize| -> [f64; 2] {
        let k = col*n+row;
        let (op, lead, base) = if sunk { (sink[idx], ds, 0) } else { (source[idx], dt, s - ds) };
        if idx < lead {
            let MesonOp::Diagonal(d) = op else { unreachable!() };
            let (x, w) = if sunk { (forward[k], d[row]) } else { (reverse[row*n+col], d[col]) };
            [w * x[0], w * x[1]]
        } else if slots.is_empty() { ops[(base + idx - lead) * nn + k] }
        else { dense_lane(n, sunk, slots[base + idx - lead], k, ops, &mut [[0.;2]])[0] }
    };
    // Decide from the unmodified table. Number only components that need an
    // exact result. Small, sparse or unusually large banks can still stream.
    let suspect = |x: usize, o: [f64; 2]| {
        let (i, j) = (x % s, x / s);
        let ([url, urm, uil, uim], [wrl, wrm, wil, wim]) = (norms[i], norms[s + j]);
        let bre = (url * wrm).min(urm * wrl) + (uil * wim).min(uim * wil);
        let bim = (url * wim).min(urm * wil) + (uil * wrm).min(uim * wrl);
        let b3 = fmax(bre, bim);
        let phase_zero = o[1] == 0. && phases.is_some_and(|p| {
            let (a, b) = (p[i], p[s + j]);
            a & 1 != 0 && b & 2 != 0 || a & 2 != 0 && b & 1 != 0
        });
        [o[0].is_finite() && bre > 0. && o[0].abs() <= 1e-11 * bre,
         !phase_zero && o[1].is_finite() && bim > 0. && (o[1].abs() <= 1e-11 * bim || o[1].abs() <= 1e-11 * b3)]
    };
    let mut active = Vec::new();
    let banks = s + source.len();
    if nn >= CHUNK && banks <= 64 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        for (x, &o) in out.iter().enumerate() {
            for (k, yes) in suspect(x, o).into_iter().enumerate() {
                if yes { active.push((x,k)) }
            }
        }
        if active.is_empty() { return }
    }
    let tiles = nn.div_ceil(TRACE_TILE);
    let capacity = (32 << 20) / (std::mem::size_of::<[i64; 4]>() + std::mem::size_of::<i16>()) / tiles;
    let threshold = banks.div_ceil(4);
    if active.len() < threshold || capacity == 0 {
        each(nn >= CHUNK && out.len() > 1 && crate::pool::threads() > 1, out.iter_mut(), |x, o| {
            let (i, j) = (x % s, x / s);
            for (k, yes) in suspect(x, *o).into_iter().enumerate() {
                if !yes { continue }
                let products = |c, r| {
                    let (u, w) = (get(true, i, c, r), get(false, j, c, r));
                    [(u[0], w[k]), (if k == 0 { -u[1] } else { u[1] }, w[1-k])]
                };
                let terms = (0..n).flat_map(|c| (0..n).flat_map(move |r| products(c, r)));
                let value = crate::cholesky::table_dot(nn, terms);
                if value.is_finite() && (value != 0. || o[k] != 0.) { o[k] = value }
            }
        });
        return
    }
    let mut parts: Vec<[i64; 4]> = Vec::new();
    let mut exponents: Vec<i16> = Vec::new();
    let mut index = Vec::new();
    let mut repair_group = |active: &[(usize, usize)]| {
    let count = active.len();
    index.clear();
    parts.clear();
    exponents.clear();
    if count != 0 && parts.try_reserve_exact(count * tiles).is_ok()
        && exponents.try_reserve_exact(count * tiles).is_ok() {
        index.resize(out.len(), [usize::MAX; 2]);
        for (p, &(x,k)) in active.iter().enumerate() { index[x][k] = p; }
        parts.resize(count * tiles, [0; 4]);
        exponents.resize(count * tiles, i16::MAX);
        each(true, parts.chunks_mut(count).zip(exponents.chunks_mut(count)), |q, (slot, exponents)| {
            // Check each participating thread. Never change its rounding mode.
            #[allow(deprecated)]
            // SAFETY: x86-64 always supports reading MXCSR.
            if unsafe { core::arch::x86_64::_mm_getcsr() } & 0x6000 != 0 {
                exponents.fill(i16::MAX);
                return;
            }
            let start = q * TRACE_TILE;
            let len = TRACE_TILE.min(nn-start);
            let mut diag = vec![[0.; 2]; (ds+dt)*len];
            for (p,d) in diag.chunks_mut(len).enumerate() {
                let idx = if p < ds { p } else { p - ds };
                for (k,v) in d.iter_mut().enumerate() {
                    let r = start+k;
                    *v = get(p < ds, idx, r/n, r%n);
                }
            }
            let mut turns = vec![[0.; 2]; slots.iter().filter(|v| v.1 != 0).count()*len];
            let mut buffers = turns.chunks_mut(len);
            let mut virtuals = [&[][..]; 64];
            for (p, &slot) in slots.iter().enumerate() {
                if slot.1 != 0 { virtuals[p] = dense_lane(n, p < s-ds, slot, start, ops, buffers.next().unwrap()) }
            }
            let block = |p: usize| {
                if p < ds { &diag[p*len..][..len] }
                else if (s..s+dt).contains(&p) { &diag[(ds+p-s)*len..][..len] }
                else {
                    let offset = if p < s { p-ds } else { p-ds-dt };
                    let (idx, turn) = slots.get(offset).copied().unwrap_or((offset, 0));
                    if turn != 0 { virtuals[offset] } else { &ops[idx*nn+start..][..len] }
                }
            };
            let mut bounds = [(0,0); 64];
            for (p,b) in bounds.iter_mut().enumerate().take(banks) { *b = trace_bounds(block(p)); }
            for ((z, exponent), &(x,k)) in slot.iter_mut().zip(exponents).zip(active) {
                let (i,j) = (x%s, s+x/s);
                let ((a,b),(c,d)) = (bounds[i],bounds[j]);
                let e = b+d+4;
                if (-800..=900).contains(&e) && e-a-c <= 104 {
                    // SAFETY: AVX2/FMA detected. Equal even lengths since n
                    // and TRACE_TILE are even. Bounds checked above.
                    let value = unsafe {
                        if is_x86_feature_detected!("avx512f") {
                            if e-a-c <= 52 { bismuth_ukr_f64_8x1_trace::<false>(block(i),block(j),e,k==1) }
                            else { bismuth_ukr_f64_8x1_trace::<true>(block(i),block(j),e,k==1) }
                        } else if e-a-c <= 52 { bismuth_ukr_f64_4x1_trace::<false>(block(i),block(j),e,k==1) }
                        else { bismuth_ukr_f64_4x1_trace::<true>(block(i),block(j),e,k==1) }
                    };
                    *z = value.d;
                    *exponent = value.e as i16;
                }
            }
        });
    }
    each(nn >= CHUNK && out.len() > 1 && crate::pool::threads() > 1, out.iter_mut(), |x, o| {
        let (i,j) = (x%s,x/s);
        let checks = if index.is_empty() { suspect(x,*o) } else { index[x].map(|p| p!=usize::MAX) };
        for (k, yes) in checks.into_iter().enumerate() {
            if !yes { continue }
            let products = |c,r| {
                let (u,w) = (get(true,i,c,r), get(false,j,c,r));
                [(u[0],w[k]), (if k==0 { -u[1] } else { u[1] },w[1-k])]
            };
            let value = if index.is_empty() {
                let terms = (0..n).flat_map(|c| (0..n).flat_map(move |r| products(c,r)));
                crate::cholesky::table_dot(nn, terms)
            } else {
                let pos = index[x][k];
                let terms = parts.chunks(count).zip(exponents.chunks(count)).enumerate().flat_map(|(q,(chunk,exponents))| {
                    let (z, exponent) = (&chunk[pos], exponents[pos]);
                    let start = q*TRACE_TILE;
                    let raw = if exponent == i16::MAX { TRACE_TILE.min(nn-start) } else { 0 };
                    let entries = (start..start+raw).flat_map(|r| products(r/n,r%n));
                    let digits = TraceDigits { e: exponent as i32, d: *z };
                    entries.chain((raw==0).then_some(digits).into_iter().flat_map(TraceDigits::terms))
                });
                crate::cholesky::table_dot(nn, terms)
            };
            if value.is_finite() && (value != 0. || o[k] != 0.) { o[k] = value }
        }
    });
    };
    // A trace tile scans every bank. Vectorize at one AVX2 register of
    // cancelled components per four banks, and split larger sets so the
    // shared digit storage never exceeds 32 MiB.
    let width = active.len().div_ceil(active.len().div_ceil(capacity));
    for group in active.chunks(width) { repair_group(group); }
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
fn meson_compact(n: usize, sink: &[MesonOp<'_>], source: &[MesonOp<'_>], forward: &[[f64; 2]], reverse: &[[f64; 2]],
                 work: &mut Vec<[f64; 2]>, out: &mut [[f64; 2]]) -> bool {
    use {std::sync::atomic::{AtomicBool, Ordering::Relaxed}, MesonOp::Diagonal};
    let lead = |b: &[MesonOp<'_>]| b.iter().position(|op| !matches!(op, Diagonal(_))).unwrap_or(b.len());
    let (nn, s, t, ds, dt) = (n * n, sink.len(), source.len(), lead(sink), lead(source));
    if !((8..=32).contains(&s) && (8..=32).contains(&t) && (1..=8).contains(&ds) && (1..=8).contains(&dt) && ds < s && dt < t
        && !sink[ds..].iter().chain(&source[dt..]).any(|op| matches!(op, Diagonal(_)))) { return false }
    let (a,b) = (&sink[ds..], &source[dt..]);
    let links = quarter_links(a,b);
    let mut slots = vec![(0, 0); a.len()+b.len()];
    let mut packed = Vec::with_capacity(slots.len()-links.len());
    for (p, &op) in a.iter().chain(b).enumerate() {
        if links.iter().any(|&(_,q,_,_)| q == p) { continue }
        slots[p].0 = packed.len();
        packed.push(op);
    }
    let split = a.len() - links.iter().filter(|v| v.0).count();
    for (_,q,r,turn) in links { slots[q] = (slots[r].0, turn) }
    let (ops, pairs, declined, norms, phases) = (packed.len() * nn, s * t, AtomicBool::new(false), Mutex::new(vec![[0.; 4]; s + t]), Mutex::new(vec![3; s + t]));
    let need = ops + nn.div_ceil(CHUNK) * pairs; // below the checked dense size
    grow_meson(work, need);
    let (ops, parts) = work[..need].split_at_mut(ops);
    if !meson_fast(n / 2, n, &packed[..split], &packed[split..], forward, reverse, ops) { return false }
    each(true, parts.chunks_mut(pairs), |q, p| {
        let c0 = q * CHUNK;
        let e = Lead { slots: &slots, n, c0, sink: &sink[..ds], source: &source[..dt], forward, reverse };
        if !trace_with(s, t, CHUNK.min(nn - c0), ops, ops, nn, p, Some(&e), Some(&norms), Some(&phases)) { declined.store(true, Relaxed) }
    });
    if declined.into_inner() { return false } // joined above: the caller reruns the stored path
    fold(parts, out);
    verify_cancelled(n, sink, source, forward, reverse, ops, &slots, ds, dt, &norms.into_inner().unwrap(), Some(&phases.into_inner().unwrap()), out);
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
    for (m,n,k) in [(19,7,17), (8,2048,13), (8,2049,13)] {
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

#[test]
fn narrow_update_and_range() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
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

#[test]
fn shared_complex_update_groups_and_range() {
    if crate::pool::threads()<2 || !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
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
#[test]
fn meson_fast_stage_matches_zgemm_bitwise() {
    use MesonOp::{Cross, Diagonal, Paired};
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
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
#[test]
fn meson_fast_shares_exact_quarter_turn_pairs() {
    use MesonOp::{Cross, Paired};
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
    let (h, n, nn) = (64, 128, 16384);
    let fill = |len: usize, k: usize| -> Vec<[f64; 2]> { (0..len).map(|i|
        [((7*i + k) % 31) as f64 / 17., ((11*i + 3*k) % 29) as f64 / -19.]).collect() };
    let (f, r, p) = (fill(nn, 1), fill(nn, 2), fill(h*h, 3));
    let c: Vec<_> = p.iter().copied().map(|z| quarter_turn(z, -1)).collect();
    let (sink, source) = ([Cross(&c), Paired(&p)], [Cross(&c), Paired(&p)]);
    let mut got = vec![[f64::NAN; 2]; 4*nn];
    assert_eq!(meson_fast_related(h, n, &sink, &source, &f, &r, &mut got), Some(true));
    for (sunk, a, b) in [(true, 0, 1), (false, 2, 3)] {
        let (cross, pair) = (&got[a*nn..][..nn], &got[b*nn..][..nn]);
        if sunk { for (x, y) in cross.chunks(n).zip(pair.chunks(n)) { for i in 0..h {
            assert_eq!(x[i], quarter_turn(y[h+i], -1)); assert_eq!(x[h+i], quarter_turn(y[i], 1));
        } } } else { for i in 0..n*h {
            assert_eq!(cross[i], quarter_turn(pair[n*h+i], -1)); assert_eq!(cross[n*h+i], quarter_turn(pair[i], 1));
        } }
    }
}
#[test]
fn meson_trace_matches_zgemm_bitwise() {
    use {CTranspose::{NoTrans, Trans}, Layout::ColMajor};
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
    let same = |a: &[[f64; 2]], b: &[[f64; 2]]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (0..2).all(|k| x[k].to_bits() == y[k].to_bits()));
    let fill = |ld: usize, cols: usize, len: usize, m: usize| -> Vec<[f64; 2]> { (0..cols * ld).map(|i| if i % ld >= len { [f64::NAN; 2] } // never read
        else if i % 13 == m { [0., -0.] } // exact zeros, then im spread over 2^-18..2^18
        else { [((i * 7 + m * 13) % 29) as f64 / 14. - 1., (((i * 11 + m * 5) % 31) as f64 / 15. - 1.) * 2f64.powi((i % 5 * 9) as i32 - 18)] }).collect() };
    // One group, six groups, then tails of one and three groups. The last case has two full parts and two live columns in its last W panel.
    crate::pool::run(1, &|| for (s, t, len) in [(8, 8, 256), (16, 12, 2048), (13, 11, 2049), (21, 21, 2048), (9, 31, 2830), (32, 32, 4096)] {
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
#[test]
fn sparse_table_check_matches_scalar_products() {
    // Two active components cross the vector threshold. Exercise one short
    // final tile, both virtual quarter-turn orientations, and a subnormal.
    let n: usize = 66;
    let nn = n * n;
    let d = [1.; 66];
    let h = vec![[1., 0.]; nn / 4];
    let bank = [MesonOp::Diagonal(&d), MesonOp::Paired(&h), MesonOp::Cross(&h)];
    let slots = [(0, 0), (0, 1), (1, 0), (1, -1)];
    let mut ops: Vec<_> = (0..2 * nn)
        .map(|p| [((p * 7 % 101) as f64 - 50.) / 31., ((p * 17 % 89) as f64 - 44.) / 13.])
        .collect();
    ops[nn - 3][1] = f64::from_bits(1);
    let (f, r) = ops.split_at(nn);
    let mut expanded = vec![[0.; 2]; 6 * nn];
    for p in 0..nn {
        expanded[p] = f[p];
        expanded[nn + p] = f[p];
        expanded[2 * nn + p] = quarter_turn(f[p / n * n + (p + n / 2) % n], if p % n < n / 2 { 1 } else { -1 });
        expanded[3 * nn + p] = r[p % n * n + p / n];
        expanded[4 * nn + p] = r[p];
        expanded[5 * nn + p] = quarter_turn(r[(p + nn / 2) % nn], if p < nn / 2 { -1 } else { 1 });
    }
    for x in 0..9 { for k in 0..2 {
        let mut out = [[1.; 2]; 9];
        let mut want = out;
        for (x, k) in [(x, k), ((x + 1) % 9, 1 - k)] {
            out[x][k] = 0.;
            want[x][k] = crate::cholesky::table_dot(nn, (0..nn).flat_map(|p| {
                let (a, b) = (expanded[x % 3 * nn + p], expanded[(3 + x / 3) * nn + p]);
                [(a[0], b[k]), (if k == 0 { -a[1] } else { a[1] }, b[1 - k])]
            }));
        }
        verify_cancelled(n, &bank, &bank, f, r, &ops, &slots, 1, 1, &[[1.; 4]; 6], None, &mut out);
        assert_eq!(out.map(|z| z.map(f64::to_bits)), want.map(|z| z.map(f64::to_bits)));
    }}
}
#[test]
fn compact_related_matches_stored_cancellation() {
    use MesonOp::{Cross, Diagonal, Paired};
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
    let (n, h) = (130, 65); // odd half, multiple swaps per panel, short final chunk
    let (d, p, c, f) = ([1.; 130], vec![[1., 1.]; h*h], vec![[-1., 1.]; h*h], vec![[1., 0.]; n*n]);
    let mut ops = [Diagonal(&d); 8];
    ops[6] = Paired(&p);
    ops[7] = Cross(&c);
    let mut scratch = vec![];
    let mut got = [[0.; 2]; 64];
    assert!(meson_compact(n, &ops, &ops, &f, &f, &mut scratch, &mut got));
    assert_eq!(scratch.len(), 2*n*n + (n*n).div_ceil(CHUNK)*64);
    let want = Mutex::new([[0.; 2]; 64]);
    crate::pool::run(1, &|| meson_correlators(n, &ops, &ops, &f, &f, &mut vec![], &mut *want.lock().unwrap()));
    assert_eq!(got.map(|v| v.map(f64::to_bits)), want.into_inner().unwrap().map(|v| v.map(f64::to_bits)));
}
#[test]
fn meson_compact_matches_stored_path_bitwise() {
    use MesonOp::{Cross, Diagonal, Paired};
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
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

#[cfg(target_arch = "x86_64")]
#[test]
fn narrow_projection_order_and_late_fallback() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) { return }
    use CTranspose::{ConjTrans, NoTrans};
    let mut state = 0x7d7a9286u64;
    let mut draw = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state as i64 as f64) / (1u64<<63) as f64
    };
    for (m,n,k) in [(32,1,2049),(33,2,2431),(34,3,4096),(47,4,4481),(129,4,8219),(33,5,2053),(40,6,4489),(128,7,2469),(131,8,5638)] {
        let (lda,ldb,ldc) = (k+3,k+7,m+1);
        let mut input = |cols: usize, ld: usize| {
            let mut x = vec![[f64::NAN;2];(cols-1)*ld+k];
            for col in x.chunks_mut(ld) { for v in &mut col[..k] { *v = [draw(),draw()]; } }
            x
        };
        let (mut a, mut b) = (input(m,lda),input(n,ldb));
        let blank = vec![[f64::NAN;2];(n-1)*ldc+m];
        let mut old = blank.clone();
        let mut got = blank.clone();
        gemm3m(crate::gemm_f64,&S64,[f64::MAX/8.,k as f64],0,None,Layout::ColMajor,ConjTrans,NoTrans,
            m,n,k,[1.,0.],&a,lda,&b,ldb,[0.;2],&mut old,ldc);
        zgemm(Layout::ColMajor,ConjTrans,NoTrans,m,n,k,[1.,0.],&a,lda,&b,ldb,[0.;2],&mut got,ldc);
        for (i,(x,y)) in got.iter().zip(&old).enumerate() {
            assert_eq!(x.map(f64::to_bits),y.map(f64::to_bits));
            assert_eq!(x.iter().all(|v| v.is_finite()), i%ldc < m);
        }
        let last = *a.last().unwrap();
        a.last_mut().unwrap()[1] = 1e200;
        assert!(!project(m,n,k,&a,lda,&b,ldb,&mut got,ldc));
        *a.last_mut().unwrap() = last;
        b.last_mut().unwrap()[0] = f64::NAN;
        assert!(!project(m,n,k,&a,lda,&b,ldb,&mut got,ldc));
        for (x,y) in got.iter().zip(old) { assert_eq!(x.map(f64::to_bits),y.map(f64::to_bits)); }
    }
}
