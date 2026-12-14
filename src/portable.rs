//! Shared scalar GEMM and contiguous panel packing.
/// Reference arithmetic in 512-term panels. Repair individual results when
/// rounding each product separately risks overflow or loss of subnormals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn portable<T>(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: T, a: &[T], lda: usize,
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

#[cfg(not(target_arch = "x86_64"))]
pub(crate) use scalar::*;

#[cfg(not(target_arch = "x86_64"))]
mod scalar {
    pub(crate) use crate::gemm_f64 as upper_f64;

    // Decline optional packed operations so callers use the rectangular algorithms.
    pub(crate) fn syrk<T>(_: bool, _: bool, _: usize, _: usize, _: T, _: &[T], _: usize, _: T, _: &mut [T], _: usize) -> bool { false }
    pub(crate) use syrk as syrk_f64;
    pub(crate) use syrk as syrk_f32;
    pub(crate) fn gram<T>(_: bool, _: usize, _: &[T], _: &mut [T], _: usize) -> bool { false }
    pub(crate) use gram as gram_f64;
    pub(crate) use gram as gram_f32;
    pub(crate) fn gemm_f32(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize,
                b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize) {
    super::portable(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, f32::mul_add, |x| x as f32)
}
    pub(crate) fn gemm_f64(ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize,
                b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    super::portable(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, f64::mul_add, |x| x as f64)
}
}
