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
    gemm3m(crate::gemm_f64, &S64, [f64::MAX / 8.0, k as f64], layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}
/// Single-complex GEMM, drop-in for `cblas_cgemm`. Same contract as [`zgemm`].
#[allow(clippy::too_many_arguments)]
pub fn cgemm(layout: Layout, transa: CTranspose, transb: CTranspose, m: usize, n: usize, k: usize, alpha: [f32; 2],
             a: &[[f32; 2]], lda: usize, b: &[[f32; 2]], ldb: usize, beta: [f32; 2], c: &mut [[f32; 2]], ldc: usize) {
    gemm3m(crate::gemm_f32, &S32, [f32::MAX / 8.0, k as f32], layout, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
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
fn split<T>(big: bool, cw: usize, x: &[[T; 2]], ld: usize, rows: usize, cols: usize, conj: bool, planes: &mut [T]) -> T
    where T: Copy + PartialOrd + From<i8> + Add<Output = T> + Neg<Output = T> + Send + Sync {
    let (re, rest) = planes.split_at_mut(rows * cols);
    let (im, sum) = rest.split_at_mut(rows * cols);
    let (w, amax, abs) = (rows * cw, Mutex::new(T::from(0)), |v: T| if v < T::from(0) { -v } else { v });
    each(big, re.chunks_mut(w).zip(im.chunks_mut(w)).zip(sum.chunks_mut(w)), |q, ((re, im), sum)| {
        let mut mx = T::from(0);
        for (j, ((re, im), sum)) in re.chunks_mut(rows).zip(im.chunks_mut(rows)).zip(sum.chunks_mut(rows)).enumerate() {
            let col = &x[(q * cw + j) * ld..][..rows];
            for (((r, i), s), v) in re.iter_mut().zip(im.iter_mut()).zip(sum.iter_mut()).zip(col) {
                let vi = if conj { -v[1] } else { v[1] };
                (*r, *i, *s) = (v[0], vi, v[0] + vi);
                if abs(v[0]) + abs(vi) > mx { mx = abs(v[0]) + abs(vi); }
            }
        }
        let mut g = amax.lock().unwrap(); if mx > *g { *g = mx; }
    });
    amax.into_inner().unwrap()
}
/// The 3M core for T = f64 / f32 over the real GEMM `real` (crate::gemm_f64 / gemm_f32); `[lim, kf]` = [MAX / 8, k] in T.
#[allow(clippy::too_many_arguments)]
fn gemm3m<T>(real: Real<T>, scratch: &'static std::thread::LocalKey<RefCell<Vec<T>>>, [lim, kf]: [T; 2], layout: Layout,
             transa: CTranspose, transb: CTranspose, m: usize, n: usize, k: usize, alpha: [T; 2], a: &[[T; 2]], lda: usize,
             b: &[[T; 2]], ldb: usize, beta: [T; 2], c: &mut [[T; 2]], ldc: usize)
    where T: Copy + PartialOrd + From<i8> + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T> + Send + Sync {
    let rt = |t: CTranspose| if t == CTranspose::NoTrans { Transpose::NoTrans } else { Transpose::Trans };
    crate::check(layout, rt(transa), rt(transb), m, n, k, a.len(), lda, b.len(), ldb, c.len(), ldc);
    // Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T; each operand keeps its own flag (ConjTrans too).
    let (ta, tb, m, n, a, lda, b, ldb) = match layout {
        Layout::ColMajor => (transa, transb, m, n, a, lda, b, ldb),
        Layout::RowMajor => (transb, transa, n, m, b, ldb, a, lda),
    };
    let (zero, one, prod) = (T::from(0), T::from(1), alpha != [T::from(0); 2] && k > 0);
    if m == 0 || n == 0 || (!prod && beta == [one, zero]) { return; }
    let big = m.saturating_mul(n).saturating_mul(k) >= 1 << 24;
    let cw = |cols: usize| if big { cols.div_ceil(4 * crate::pool::threads()) } else { cols }; // columns per chunk
    let (ar, ac) = if ta == CTranspose::NoTrans { (m, k) } else { (k, m) };
    let (br, bc) = if tb == CTranspose::NoTrans { (k, n) } else { (n, k) };
    let (sa, sb, mn, cn) = (ar * ac, br * bc, m * n, cw(n));
    let len = if prod { 3 * (sa + sb + mn) } else { 0 };
    scratch.with_borrow_mut(|s| {
        if s.len() < len { s.resize(len, zero); }
        let (pa, rest) = s[..len].split_at_mut(3 * sa.min(len));
        let (pb, pc) = rest.split_at_mut(3 * sb.min(len));
        let slow = prod && !(split(big, cw(ac), a, lda, ar, ac, ta == CTranspose::ConjTrans, pa) // slow: pc = Re(AB), Im(AB)
            * split(big, cw(bc), b, ldb, br, bc, tb == CTranspose::ConjTrans, pb) * kf <= lim); // 3M: pc = P1, P2, P3
        let mut g = |i: usize, j: usize, al: T, be: T, p: usize| real(Layout::ColMajor, rt(ta), rt(tb), m, n, k, al,
            &pa[i * sa..][..sa], ar, &pb[j * sb..][..sb], br, be, &mut pc[p * mn..][..mn], m);
        if prod && !slow { (0..3).for_each(|i| g(i, i, one, zero, i)); }
        let st = |t: CTranspose, ld: usize| if t == CTranspose::NoTrans { (1, ld) } else { (ld, 1) }; // op(X) strides
        let cj = |t: CTranspose, v: [T; 2]| if t == CTranspose::ConjTrans { [v[0], -v[1]] } else { v };
        if slow { let (xa, xb) = (st(ta, lda), st(tb, ldb)); for j in 0..n { for i in 0..m { // reference sum, read in place:
            let (o, mut s) = (j * m + i, [zero; 2]); // one complex multiply-add per term, so cross terms cancel in each step
            for l in 0..k { let (x, y) = (cj(ta, a[i * xa.0 + l * xa.1]), cj(tb, b[l * xb.0 + j * xb.1]));
                s = [s[0] + (x[0] * y[0] - x[1] * y[1]), s[1] + (x[0] * y[1] + x[1] * y[0])]; }
            (pc[o], pc[mn + o]) = (s[0], s[1]); } } }
        let ax = |t: [T; 2], re: T, im: T| [t[0] + (alpha[0] * re - alpha[1] * im), t[1] + (alpha[0] * im + alpha[1] * re)];
        each(big, c.chunks_mut(cn * ldc).take(n.div_ceil(cn)), |q, cc| for jj in 0..cn.min(n - q * cn) {
            for (x, o) in cc[jj * ldc..][..m].iter_mut().zip((q * cn + jj) * m..) {
                let t = if beta == [zero; 2] { [zero; 2] } else if beta == [one, zero] { *x } // beta C first, then + alpha AB
                        else { [beta[0] * x[0] - beta[1] * x[1], beta[0] * x[1] + beta[1] * x[0]] };
                *x = if !prod { t } else if slow { ax(t, pc[o], pc[mn + o]) }
                     else { ax(t, pc[o] - pc[mn + o], pc[2 * mn + o] - pc[o] - pc[mn + o]) };
            }
        });
    });
}
