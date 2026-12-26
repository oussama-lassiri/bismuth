//! LAPACK-style LU with partial pivoting by recursive column halving (Toledo, Gustavson): almost all flops in TRSM/GEMM.
#![allow(clippy::too_many_arguments)]
use crate::{Diag, Layout::ColMajor, Side::Left, Transpose::{self, NoTrans}, Uplo};
use std::{cell::RefCell, ops::{Div, Mul, Sub}, thread::LocalKey};
type Gemm<T> = fn(crate::Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Trsm<T> = fn(crate::Layout, crate::Side, Uplo, Transpose, Diag, usize, usize, T, &[T], usize, &mut [T], usize, Option<usize>);
type Ops<T> = (Gemm<T>, Trsm<T>, fn(T) -> T, T, &'static LocalKey<RefCell<Vec<T>>>); // gemm, trsm, abs, one, scratch
static O64: Ops<f64> = (crate::gemm_f64, crate::level3::trsm_width_f64, f64::abs, 1.0, &S64);
static O32: Ops<f32> = (crate::gemm_f32, crate::level3::trsm_width_f32, f32::abs, 1.0, &S32);
thread_local! { static S64: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) }; }
thread_local! { static S32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) }; }
pub(crate) fn trim_local() -> usize {
    let mut b = 0;
    let _ = S64.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 8; *g = Vec::new(); });
    let _ = S32.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 4; *g = Vec::new(); });
    b
}
/// Double-precision LU with partial pivoting of the column-major `m x n` matrix `A`: `A = P L U` in place (`L` unit
/// lower, diagonal not stored; `U` upper). Step `i < min(m, n)` swapped row `i` with row `ipiv[i] >= i` (0-based).
/// `Err(j)`: `U[j][j]` is exactly zero (the first such `j`); the factorization still completes.
/// Panics on `lda < max(1, m)`, `ipiv.len() < min(m, n)`, or `a` shorter than the minimal LAPACK length.
pub fn getrf_f64(m: usize, n: usize, a: &mut [f64], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    let _timer = crate::monitor::enter("getrf_f64");
    getrf(O64, m, n, a, lda, ipiv)
}
pub fn getrf_f32(m: usize, n: usize, a: &mut [f32], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    let _timer = crate::monitor::enter("getrf_f32");
    getrf(O32, m, n, a, lda, ipiv)
}
/// Solves `op(A) X = B` with the `n x n` factorization from [`getrf_f64`]; `B` is `n x nrhs`, `X` overwrites it.
/// Checks both leading dimensions, then returns on empty solves. Otherwise requires full factors, pivots and RHS.
pub fn getrs_f64(trans: Transpose, n: usize, nrhs: usize, a: &[f64], lda: usize, ipiv: &[usize], b: &mut [f64], ldb: usize) {
    let _timer = crate::monitor::enter("getrs_f64");
    getrs(O64, trans, n, nrhs, a, lda, ipiv, b, ldb)
}
pub fn getrs_f32(trans: Transpose, n: usize, nrhs: usize, a: &[f32], lda: usize, ipiv: &[usize], b: &mut [f32], ldb: usize) {
    let _timer = crate::monitor::enter("getrs_f32");
    getrs(O32, trans, n, nrhs, a, lda, ipiv, b, ldb)
}
/// Solves `A X = B` (`A` is `n x n`, `B` is `n x nrhs`): [`getrf_f64`] on `A`, then [`getrs_f64`] into `B`.
/// On `Err(j)` (`U[j][j]` exactly zero) `A` holds the factorization and `B` is unchanged.
/// Panics as [`getrf_f64`] and [`getrs_f64`] do, before anything is written.
pub fn gesv_f64(n: usize, nrhs: usize, a: &mut [f64], lda: usize, ipiv: &mut [usize], b: &mut [f64], ldb: usize) -> Result<(), usize> {
    let _timer = crate::monitor::enter("gesv_f64");
    gesv(O64, n, nrhs, a, lda, ipiv, b, ldb)
}
pub fn gesv_f32(n: usize, nrhs: usize, a: &mut [f32], lda: usize, ipiv: &mut [usize], b: &mut [f32], ldb: usize) -> Result<(), usize> {
    let _timer = crate::monitor::enter("gesv_f32");
    gesv(O32, n, nrhs, a, lda, ipiv, b, ldb)
}
fn chk(f: &str, x: &str, len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::{f}: ld{x}={ld} < {}", rows.max(1));
    let need = if rows == 0 || cols == 0 { Some(0) } else { ld.checked_mul(cols - 1).and_then(|v| v.checked_add(rows)) };
    let need = need.unwrap_or_else(|| panic!("bismuth::{f}: ld{x}={ld} * {} + {rows} overflows usize", cols - 1));
    assert!(len >= need, "bismuth::{}: {} has {} elements, needs {}", f, x, len, need);
}
/// Swaps row `k0 + i` with row `piv[i]` in the first `cols` columns, `i` ascending (`rev`: descending).
fn laswp<T>(a: &mut [T], lda: usize, cols: usize, piv: &[usize], k0: usize, rev: bool) {
    let order = |k: usize| if rev { piv.len() - 1 - k } else { k };
    // Four disjoint columns share one pass over the pivot list. Loads from
    // the same swap chain on different columns have no dependencies.
    let mut c = 0;
    while cols - c >= 4 {
        let (x, rest) = a[c * lda..].split_at_mut(2 * lda);
        let (w, x) = x.split_at_mut(lda);
        let (y, z) = rest.split_at_mut(lda);
        for i in (0..piv.len()).map(order) {
            let (r, p) = (k0 + i, piv[i]);
            w.swap(r,p); x.swap(r,p); y.swap(r,p); z.swap(r,p);
        }
        c += 4;
    }
    for j in c..cols { for i in (0..piv.len()).map(order) { a.swap(j * lda + k0 + i, j * lda + piv[i]) } }
}
/// Forward [`laswp`], on disjoint column strips of the pool when both sides are at least 256.
fn plaswp<T: Send>(a: &mut [T], lda: usize, cols: usize, piv: &[usize], k0: usize) {
    let t = crate::pool::threads();
    if t < 2 || cols < 256 || piv.len() < 256 { return laswp(a, lda, cols, piv, k0, false) }
    strips(a, lda, cols, cols.div_ceil(t).max(16), &|c, w, _| laswp(c, lda, w, piv, k0, false));
}
/// Runs `f(strip, local columns, private scratch)` over `w`-column strips of the first `cols` columns on the pool.
fn strips<T: Send>(a: &mut [T], lda: usize, cols: usize, w: usize, f: &(dyn Fn(&mut [T], usize, &mut Vec<T>) + Sync)) {
    let n = cols.div_ceil(w);
    let it = std::sync::Mutex::new(a.chunks_mut(w * lda).take(n).enumerate());
    crate::pool::run(crate::pool::threads().min(n), &|| { let mut s = Vec::new(); loop {
        let Some((i, c)) = it.lock().unwrap().next() else { break }; // guard dropped here, before the work
        f(c, w.min(cols - i * w), &mut s)
    } });
}
fn gesv<T>(o: Ops<T>, n: usize, nrhs: usize, a: &mut [T], lda: usize, ipiv: &mut [usize], b: &mut [T], ldb: usize)
    -> Result<(), usize> where T: Copy + Send + Sync + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    chk("gesv", "b", b.len(), ldb, n, nrhs);
    getrf(o, n, n, a, lda, ipiv).map(|()| getrs(o, NoTrans, n, nrhs, a, lda, ipiv, b, ldb))
}
fn getrf<T>(o: Ops<T>, m: usize, n: usize, a: &mut [T], lda: usize, ipiv: &mut [usize]) -> Result<(), usize>
where T: Copy + Send + Sync + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    chk("getrf", "a", a.len(), lda, m, n);
    assert!(ipiv.len() >= m.min(n), "bismuth::getrf: ipiv has {} elements, needs {}", ipiv.len(), m.min(n));
    if m == 0 || n == 0 { return Ok(()) }
    let piv = &mut ipiv[..m.min(n)];
    let plan = m==n && (1024..=8192).contains(&n) && crate::pool::threads()>=8 && predict(o,n,a,lda,piv);
    crate::pool::with_scratch(o.4, |s| fact(o,s,m,n,a,lda,piv,plan))
}
fn rec<T>(o: Ops<T>, s: &mut Vec<T>, m: usize, n: usize, a: &mut [T], lda: usize, ipiv: &mut [usize]) -> Result<(), usize>
where T: Copy + Send + Sync + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    fact(o,s,m,n,a,lda,ipiv,false)
}
fn fact<T>(o: Ops<T>, s: &mut Vec<T>, m: usize, n: usize, a: &mut [T], lda: usize, ipiv: &mut [usize], plan: bool) -> Result<(), usize>
where T: Copy + Send + Sync + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let ((gemm, trsm, abs, one, _), k, zero) = (o, m.min(n), o.3 - o.3);
    if k <= 8 { // unblocked: pivot, swap the panel's rows, scale below the pivot, rank-1 update the panel's rest
        let mut info = Ok(());
        for j in 0..k {
            // First index of the largest |x|: NaNs never win unless the first entry is NaN (then it stays), as in a
            // strict serial fold. Long columns: 8 independent max lanes, then the first entry equal to the maximum.
            let c = &a[j * lda..][j..m];
            let p = j + if c.len() < 32 || c[0].partial_cmp(&c[0]).is_none() {
                c.iter().enumerate().fold(0, |p, (i, &x)| if abs(x) > abs(c[p]) { i } else { p })
            } else {
                let (mut v, w) = ([abs(c[0]); 8], c.chunks_exact(8));
                let r = w.remainder(); // folded in after the lanes, so all eight lanes stay packed in the loop
                for w in w { for l in 0..8 { let x = abs(w[l]); v[l] = if x > v[l] { x } else { v[l] } } }
                let mx = IntoIterator::into_iter(v).chain(r.iter().map(|&x| abs(x))).fold(v[0], |m, x| if x > m { x } else { m });
                c.iter().position(|&x| abs(x) == mx).unwrap_or(0)
            };
            ipiv[j] = p;
            if p != j { for c in 0..n { a.swap(j + c * lda, p + c * lda) } }
            let d = a[j + j * lda];
            if d == zero { info = info.and(Err(j)) } else { for i in j + 1..m { a[i + j * lda] = a[i + j * lda] / d } }
            for c in j + 1..n { let f = a[j + c * lda]; for i in j + 1..m { a[i + c * lda] = a[i + c * lda] - a[i + j * lda] * f } }
        }
        return info;
    }
    let n1 = (k / 2 / 8 * 8).max(8); // split on min(m, n), so n1 < m and n1 < n also for wide blocks
    // A wide, fixed-depth Schur update replaces most of the large triangular solve.
    // Avoid skinny panels and keep the reduction tree logarithmic even for huge inputs.
    let n1 = if crate::pool::threads() > 1 { n1.min((k / 256 * 8).max(256)) }
             else { n1.min((k / 384 * 8).max(384)) }; // a single K panel through k < 18,816
    let n2 = n - n1;
    let ((l, r), (p1, p2)) = (a.split_at_mut(n1 * lda), ipiv.split_at_mut(n1));
    let keep = plan && n1==256 && predicted_panel(o,s,m,l,lda,p1);
    let e1 = if keep { Ok(()) } else { rec(o, s, m, n1, l, lda, p1) };
    let (lf, p1, t) = (&*l, &*p1, crate::pool::threads());
    let upd = |r: &mut [T], c: usize, s: &mut Vec<T>| { // the update of `c` columns of `r`, `lda` unchanged
        if s.len() < n1*c { crate::extend(s, n1*c, zero) }
        let prepare = |cols: &mut [T], dst: &mut [T]| {
            let count = dst.len()/n1;
            plaswp(cols, lda, count, p1, 0);
            trsm(ColMajor, Left, Uplo::Lower, NoTrans, Diag::Unit, n1, count, one, lf, lda, cols, lda, Some(c));
            for (x,y) in cols.chunks(lda).zip(dst.chunks_exact_mut(n1)) { y.copy_from_slice(&x[..n1]) }
        };
        // For wide updates, use one pool dispatch for pivot propagation, the
        // solve and the snapshot of A12. Keep TRSM's exact column partitions.
        if t > 1 && (129..=256).contains(&n1) && c >= 128 {
            // Irregular c or n1 % 16 != 0 leaves left_width at 64+, so only a few workers get a chunk.
            // Cap it at one 12-column-aligned share per worker; smaller old widths stay.
            let w = crate::level3::left_width(n1, c, t).min(c.div_ceil(t).next_multiple_of(12));
            let work = std::sync::Mutex::new(r.chunks_mut(w*lda).zip(s[..n1*c].chunks_mut(w*n1)));
            crate::pool::run(t.min(c.div_ceil(w)), &|| loop {
                let Some((x,y)) = work.lock().unwrap().next() else { break };
                prepare(x,y);
            });
        } else { prepare(r, &mut s[..n1*c]); }
        gemm(ColMajor, NoTrans, NoTrans, m - n1, c, n1, zero - one, &lf[n1..], lda, &s[..n1 * c], n1, one, &mut r[n1..], lda);
    };
    let work = m.saturating_mul(n1).saturating_mul(n2);
    // Tall, short panels can pay for four workers even when the update is only 32 columns wide.
    // A wide or incomplete NN update takes one continuous dot. Do not cut
    // it into column strips that switch to two independent K partials.
    // If m is not divisible by eight, m - n1 cannot fill a direct row tile in either precision.
    if t > 1 && ((64..=128).contains(&n1) && n2 >= 64 && work >= 1 << 19
              && (n1 == 64 || m % 8 != 0 || n2 % 4 == 0 && n <= m)
              || n1 == 32 && n2 >= 32 && n2 <= 64 && work >= 1 << 20) {
        let w = match n2.div_ceil(t) { 0..=8 => 8, 9..=12 => 12, c => c.div_ceil(12).min(4) * 12 };
        strips(r, lda, n2, w, &upd); // independent column strips, each with its own A12 scratch
    } else { upd(r, n2, s) }
    if keep { for i in p2.iter_mut() { *i -= n1; } }
    let e2 = fact(o, s, m - n1, n2, &mut r[n1..], lda, p2, keep).map_err(|j| j + n1);
    for p in p2.iter_mut() { *p += n1 }
    plaswp(l, lda, n1, p2, n1);
    e1.and(e2)
}
fn getrs<T: Copy>(o: Ops<T>, trans: Transpose, n: usize, nrhs: usize, a: &[T], lda: usize, ipiv: &[usize], b: &mut [T], ldb: usize) {
    chk("getrs", "a", a.len(), lda, n, if nrhs == 0 { 0 } else { n });
    chk("getrs", "b", b.len(), ldb, n, nrhs);
    if n == 0 || nrhs == 0 { return }
    assert!(ipiv.len() >= n, "bismuth::getrs: ipiv has {} elements, needs {n}", ipiv.len());
    assert!(ipiv[..n].iter().enumerate().all(|(i,&p)| (i..n).contains(&p)), "invalid getrs pivot");
    let (nt, l, u) = (trans == NoTrans, (Uplo::Lower, Diag::Unit), (Uplo::Upper, Diag::NonUnit));
    if nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, false) } // NoTrans: P^T B, L, U; Trans: U^T, L^T, then P
    for (uplo, diag) in if nt { [l, u] } else { [u, l] } { o.1(ColMajor, Left, uplo, trans, diag, n, nrhs, o.3, a, lda, b, ldb, None) }
    if !nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, true) }
}
/// Inverts `A` in place from the `n x n` factorization `A = P L U` of [`getrf_f64`] (LAPACK `dgetri`): `U` is
/// inverted recursively, then `X L = U^-1` is solved by column blocks right to left and the column swaps are undone.
/// `Err(j)`: `U[j][j]` is exactly zero (the first such `j`); `A` is then unchanged.
/// Panics on `lda < max(1, n)`, `a` shorter than the minimal LAPACK length, `ipiv.len() < n` or `ipiv[i]` outside `i..n`.
pub fn getri_f64(n: usize, a: &mut [f64], lda: usize, ipiv: &[usize]) -> Result<(), usize> {
    let _timer = crate::monitor::enter("getri_f64");
    getri(O64, n, a, lda, ipiv)
}
/// Single-precision [`getri_f64`].
pub fn getri_f32(n: usize, a: &mut [f32], lda: usize, ipiv: &[usize]) -> Result<(), usize> {
    let _timer = crate::monitor::enter("getri_f32");
    getri(O32, n, a, lda, ipiv)
}
fn getri<T>(o: Ops<T>, n: usize, a: &mut [T], lda: usize, ipiv: &[usize]) -> Result<(), usize>
where T: Copy + Send + Sync + Into<f64> + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    chk("getri", "a", a.len(), lda, n, n);
    assert!(ipiv.len() >= n, "bismuth::getri: ipiv has {} elements, needs {n}", ipiv.len());
    if let Some(i) = (0..n).find(|&i| ipiv[i] < i || ipiv[i] >= n) { panic!("bismuth::getri: ipiv[{i}]={} outside {i}..{n}", ipiv[i]) }
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let ((gemm, trsm, _, one, _), zero) = (o, o.3 - o.3);
    if let Some(j) = (0..n).find(|&j| a[j + j * lda] == zero) { return Err(j) }
    if n == 0 { return Ok(()) }
    crate::pool::with_scratch(o.4, |s| {
        let t = crate::pool::threads();
        if n >= 512 && t > 1 {
            // Parents consume the original diagonal blocks first. Once all
            // cross-block solves have joined, the small subtrees are independent.
            let mut work = Vec::new();
            trtri(o, s, n, a, lda, Some(&mut work));
            let workers = t.min(work.len());
            let jobs = std::sync::Mutex::new(work.into_iter());
            crate::pool::run(workers, &|| {
                let mut tmp = Vec::new();
                loop {
                    let Some((n, block)) = jobs.lock().unwrap().next() else { break };
                    trtri(o, &mut tmp, n, block, lda, None);
                }
            });
        } else { trtri(o, s, n, a, lda, None); }
        // Wider panels let many threads share the trailing update. Limit scratch to n × 512.
        let nb = if crate::pool::threads() > 1 { (n / 128 * 32).clamp(64, 512).min(n) } else { n.min(192) };
        if s.len() < n * nb { crate::extend(s, n * nb, zero) }
        let mut j = (n - 1) / nb * nb;
        loop { // X[:, j..j+jb] = (U^-1[:, j..j+jb] - X[:, j+jb..] L[j+jb.., j..j+jb]) L[j..j+jb, j..j+jb]^-1
            let jb = nb.min(n - j);
            // Move each panel's strict lower triangle into scratch and
            // clear the entries of U^-1 below the diagonal.
            if (n-j)*jb >= 1<<17 && crate::pool::threads() > 1 {
                let jobs = std::sync::Mutex::new(a[j * lda..].chunks_mut(8 * lda)
                    .zip(s[..n*jb].chunks_mut(8*n)).enumerate());
                crate::pool::run(jb.div_ceil(8).min(crate::pool::threads()), &|| loop {
                    let Some((q,(cols, buf))) = jobs.lock().unwrap().next() else { break };
                    for (h,(col,dst)) in cols.chunks_mut(lda).zip(buf.chunks_mut(n)).enumerate() {
                        let i = j + 8*q + h + 1;
                        dst[i..].copy_from_slice(&col[i..n]);
                        col[i..n].fill(zero);
                    }
                });
            } else {
                for c in 0..jb { for i in j + c + 1..n { s[i + c * n] = a[i + (j + c) * lda]; a[i + (j + c) * lda] = zero } }
            }
            let (l, r) = a.split_at_mut(if j + jb == n { a.len() } else { (j + jb) * lda });
            if j + jb < n { gemm(ColMajor, NoTrans, NoTrans, n, jb, n - j - jb, zero - one, r, lda, &s[j + jb..], n, one, &mut l[j * lda..], lda) }
            trsm(ColMajor, crate::Side::Right, Uplo::Lower, NoTrans, Diag::Unit, n, jb, one, &s[j..], n, &mut l[j * lda..], lda, None);
            if j == 0 { break }
            j -= nb;
        }
    });
    if n >= 512 && crate::pool::threads() > 1 && (0..n-1).any(|j| ipiv[j] != j) {
        // Each row strip replays every pivot in reverse order. A strip may
        // end at the last logical row of a minimally stored final column.
        let rows = std::sync::Mutex::new(a.chunks_mut(lda).take(n)
            .map(|c| c[..n].chunks_mut(128)).collect::<Vec<_>>());
        crate::pool::run(n.div_ceil(128).min(crate::pool::threads()), &|| loop {
            let mut strip: Vec<_> = rows.lock().unwrap().iter_mut().map_while(Iterator::next).collect();
            if strip.is_empty() { break }
            for j in (0..n - 1).rev() {
                let p = ipiv[j];
                if p != j {
                    let (lo, hi) = strip.split_at_mut(p);
                    lo[j].swap_with_slice(hi[0]);
                }
            }
        });
    } else {
        for j in (0..n - 1).rev() { let p = ipiv[j]; if p != j { for i in 0..n { a.swap(i + j * lda, i + p * lda) } } }
    }
    Ok(())
}
/// Inverts the upper triangle of the `n x n` block in place (non-unit, LAPACK `trtri`); the strict lower part stays.
/// `U12 := -U11^-1 U12 U22^-1` by two TRSMs on the original diagonal blocks, then both blocks recurse.
fn trtri<'a,T>(o: Ops<T>, s: &mut Vec<T>, n: usize, a: &'a mut [T], lda: usize,
                mut pending: Option<&mut Vec<(usize, &'a mut [T])>>)
where T: Copy + Send + Sync + Into<f64> + PartialOrd + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    if n <= 256 {
        if let Some(jobs) = pending { jobs.push((n,a)); return }
    }
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let ((_, trsm, _, one, _), zero) = (o, o.3 - o.3);
    if n <= 8 { // column j: x = -d * T x with T the already inverted leading block, i ascending in place
        for j in 0..n {
            let d = one / a[j + j * lda];
            a[j + j * lda] = d;
            for i in 0..j {
                a[i + j * lda] = (i..j).fold(zero, |acc, l|
                    acc - scaled_product(a[i + l * lda], a[l + j * lda], d));
            }
        }
        return;
    }
    let n1 = (n / 2 / 8 * 8).max(8);
    let n2 = n - n1;
    let (l, r) = a.split_at_mut(n1 * lda);
    trsm(ColMajor, Left, Uplo::Upper, NoTrans, Diag::NonUnit, n1, n2, zero - one, l, lda, r, lda, None);
    if s.len() < n2 * n2 { crate::extend(s, n2 * n2, zero) }
    // U22 shares columns with U12. Copy only its upper triangle.
    if n2 >= 512 && crate::pool::threads() > 1 {
        let jobs = std::sync::Mutex::new(s[..n2*n2].chunks_mut(16*n2).enumerate());
        crate::pool::run(n2.div_ceil(16).min(crate::pool::threads()), &|| loop {
            let Some((q, part)) = jobs.lock().unwrap().next_back() else { break };
            for (i,col) in part.chunks_mut(n2).enumerate() {
                let j = 16*q + i;
                col[..=j].copy_from_slice(&r[n1+j*lda..][..=j]);
            }
        });
    } else {
        for j in 0..n2 { s[j*n2..][..=j].copy_from_slice(&r[n1+j*lda..][..=j]) }
    }
    trsm(ColMajor, crate::Side::Right, Uplo::Upper, NoTrans, Diag::NonUnit, n1, n2, one, &s[..n2 * n2], n2, r, lda, None);
    trtri(o, s, n1, l, lda, pending.as_deref_mut());
    trtri(o, s, n2, &mut r[n1..], lda, pending);
}

/// Pair the smallest magnitude with the largest before applying the third factor in an inverse leaf.
#[inline]
pub(crate) fn scaled_product<T: Copy + Into<f64> + Mul<Output = T>>(u: T, v: T, d: T) -> T {
    // Widening f32 magnitudes is exact. Keep both multiplies in the input type.
    let (x, y, z) = (u.into().abs(), v.into().abs(), d.into().abs());
    let (a, b, small, large) = if x < y { (u, v, x, y) } else { (v, u, y, x) };
    if z < small { (d*b)*a } else if z > large { (d*a)*b } else { (a*b)*d }
}

#[test]
fn scaled_inverse_with_minimal_storage() {
    for (x,y,z,expected) in [(1e150,1e-200,1e-150,-1e-200), (1e-300,1e100,1e200,-1e200)] {
        let mut a = [x,0.,17.,y,z];
        getri_f64(2,&mut a,3,&[0,1]).unwrap();
        assert_eq!(a[2],17.);
        assert!((a[3]/expected-1.).abs() < 1e-14);
    }
}

#[test]
fn invalid_pivots_leave_rhs_unchanged() {
    let mut b = [1.,2.,3.];
    let bad = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
        getrs_f64(NoTrans,2,1,&[1.,0.,0.,1.],2,&[2,1],&mut b,3)));
    assert!(bad.is_err());
    assert_eq!(b,[1.,2.,3.]);
}

// Predict the pivots of strictly column-dominant matrices up to row permutation.
// Confirm the partial pivot bounds on each actual panel before committing it.
fn predict<T>(o: Ops<T>, n: usize, a: &[T], lda: usize, piv: &mut [usize]) -> bool
where T: Copy + Send + Sync + PartialOrd + Sub<Output=T> + Mul<Output=T> + Div<Output=T> {
    use crate::pool;
    use std::sync::Mutex;
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let ((_,_,abs,one,_),zero) = (o,o.3-o.3);
    let pivot = |c:&[T]| {
        let (mut sums, mut peaks) = ([zero;8],[zero;8]);
        for x in c.chunks(8) { for (h,&v) in x.iter().enumerate() {
            let w = abs(v);
            sums[h] = sums[h] - w;
            if w > peaks[h] { peaks[h] = w }
        } }
        let mx = IntoIterator::into_iter(peaks).fold(zero,|a,b| if a>b { a } else { b });
        let rest = IntoIterator::into_iter(sums).fold(zero,|a,b| a-b) - mx;
        let sq = mx*mx;
        // A 3:2 margin absorbs summation error. Exclude extreme scales.
        #[expect(clippy::eq_op, reason = "Self-subtraction checks finiteness in the working precision.")]
        if !(mx-rest > rest/(one-(zero-one)) && sq>zero && sq-sq==zero) { return n }
        c.iter().position(|&x| abs(x)==mx).unwrap()
    };
    if pivot(&a[..n]) == n { return false }
    let mut order = vec![n;n];
    let jobs = Mutex::new(order.chunks_mut(16).zip(a.chunks(16*lda)));
    pool::run(pool::threads(),&|| loop {
        let Some((q,cols)) = jobs.lock().unwrap().next() else { break };
        for (i,c) in q.iter_mut().zip(cols.chunks(lda)) { *i = pivot(&c[..n]); }
    });
    let (mut at,mut pos): (Vec<usize>,Vec<usize>) = ((0..n).collect(),(0..n).collect());
    for (j,&i) in order.iter().enumerate() {
        if i == n || pos[i] < j { return false }
        let p = pos[i]; piv[j]=p;
        at.swap(j,p);
        (pos[at[j]],pos[at[p]]) = (j,p);
    }
    true
}

// Use the existing U12 workspace as a tentative panel. No change to A on a
// miss, including a tie or an unexpected swap in the diagonal tile.
fn predicted_panel<T>(o: Ops<T>, s:&mut Vec<T>, m:usize, a:&mut [T], lda:usize, piv:&[usize]) -> bool
where T: Copy + Send + Sync + PartialOrd + Sub<Output=T> + Mul<Output=T> + Div<Output=T> {
    use crate::pool;
    use std::sync::{Mutex,atomic::{AtomicBool, Ordering::Relaxed}};
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let ((_,trsm,abs,one,_),zero)=(o,o.3-o.3);
    let (b,t)=(piv.len(),pool::threads());
    if s.len()<m*b { crate::extend(s,m*b,zero); }
    let p=&mut s[..m*b];
    let jobs=Mutex::new(p.chunks_mut(8*m).zip(a.chunks(8*lda)));
    pool::run(t,&|| loop {
        let Some((buf,cols))=jobs.lock().unwrap().next() else { break };
        for (x,y) in buf.chunks_mut(m).zip(cols.chunks(lda)) { x.copy_from_slice(&y[..m]); }
        laswp(buf,m,buf.len()/m,piv,0,false);
    });
    // Keep the original row count modulo both MR values. The 128-term update
    // uses two 64-term partials on complete AVX2 tiles and one dot otherwise.
    // Extra zero rows cannot win a pivot against a finite nonzero diagonal.
    let pitch=b+m%16;
    let (mut d,mut lp)=(vec![zero;pitch*b],vec![0;b]);
    for (x,y) in d.chunks_mut(pitch).zip(p.chunks(m)) { x[..b].copy_from_slice(&y[..b]) }
    if rec(o,&mut Vec::new(),pitch,b,&mut d,pitch,&mut lp).is_err() || (0..b).any(|j| lp[j]!=j) { return false }
    let h=b/2;
    let (x,y)=p.split_at_mut(m*h);
    let solve=|u:&[T],r:&mut [T]| trsm(ColMajor,crate::Side::Right,Uplo::Upper,NoTrans,Diag::NonUnit,m-b,h,one,u,pitch,&mut r[b..],m, None);
    solve(&d,x);
    let jobs=Mutex::new(y.chunks_mut(8*m).zip(d[pitch*h..].chunks(8*pitch)));
    pool::run(t,&|| loop {
        let Some((r,u))=jobs.lock().unwrap().next() else { break };
        (o.0)(ColMajor,NoTrans,NoTrans,m-b,8,h,zero-one,&x[b..],m,u,pitch,one,&mut r[b..],m);
    });
    solve(&d[h*(pitch+1)..],y);
    let valid=AtomicBool::new(true);
    let jobs=Mutex::new(p.chunks_mut(8*m).zip(d.chunks(8*pitch)).enumerate());
    pool::run(t,&|| loop {
        let Some((q,(cols,tile)))=jobs.lock().unwrap().next() else { break };
        for (i,(c,x)) in cols.chunks_mut(m).zip(tile.chunks(pitch)).enumerate() {
            c[..b].copy_from_slice(&x[..b]);
            let (u,l)=c.split_at(8*q+i+1);
            #[expect(clippy::eq_op, reason = "Self-subtraction checks finiteness in the working precision.")]
            if !u.iter().all(|&x| x-x==zero) || !l.iter().all(|&x| abs(x)<one) { valid.store(false,Relaxed); break }
        }
    });
    if !valid.into_inner() { return false }
    let jobs=Mutex::new(p.chunks(8*m).zip(a.chunks_mut(8*lda)));
    pool::run(t,&|| loop {
        let Some((buf,cols))=jobs.lock().unwrap().next() else { break };
        for (x,y) in buf.chunks(m).zip(cols.chunks_mut(lda)) { y[..m].copy_from_slice(x); }
    });
    true
}

#[test]
fn predicted_panel_keeps_half_ulp_updates_and_rejects_ties() {
    fn check<T>(o: Ops<T>, x: T, y: T, c: T, inf: T)
    where T: Copy + Send + Sync + PartialOrd + Sub<Output=T> + Mul<Output=T> + Div<Output=T> + std::fmt::Debug {
        let one = o.3;
        for m in [1024, 1025, 1032, 1039] {
            let ld = m + 3;
            let mut a = vec![one - one; 255*ld + m];
            for j in 0..256 { a[j*(ld+1)] = one; }
            // x*y is half an ulp of c. Exercise both the compact tile and the rows beneath it.
            for j in [0,64] { a[192+j*ld] = x; a[512+j*ld] = x; a[j+128*ld] = y; }
            a[192+128*ld] = c;
            a[512+128*ld] = c;
            let (mut control, mut piv) = (a.clone(), vec![0;256]);
            rec(o, &mut Vec::new(), m, 256, &mut control, ld, &mut piv).unwrap();
            assert!(predicted_panel(o, &mut Vec::new(), m, &mut a, ld, &piv));
            assert_eq!(a, control);
            for bad in [one, inf] {
                a[512] = bad;
                let before = a.clone();
                assert!(!predicted_panel(o, &mut Vec::new(), m, &mut a, ld, &piv));
                assert_eq!(a, before);
            }
        }
    }
    check(O64, 2f64.powi(-30), 2f64.powi(-26), 3./16., f64::INFINITY);
    check(O32, 2f32.powi(-15), 2f32.powi(-12), 3./16., f32::INFINITY);
}

#[test]
fn lu_strips_keep_cancelling_terms_together() {
    // At 512 the cancellation is in the triangular solve. At 256 it is in
    // the rectangular Schur update. The two positive terms overflow alone.
    let h = 2f64.powi(1023);
    for (m, n, j) in [(512,512,256), (256,257,128), (256,260,128), (512,257,128)] {
        let ld = m + 3;
        let mut a = vec![f64::NAN; (n-1)*ld+m];
        for (k,col) in a.chunks_mut(ld).enumerate() {
            col[..m].fill(0.);
            if k < m { col[k] = 1.; }
        }
        for (i,v) in [(0,-0.75), (64,0.75), (65,0.75)] {
            a[128+i*ld] = v;
            a[i+j*ld] = 1.5*h;
        }
        let mut piv = vec![0; m.min(n)];
        getrf_f64(m,n,&mut a,ld,&mut piv).unwrap();
        assert_eq!(a[128+j*ld], -1.125*h);
        assert!(piv.iter().enumerate().all(|(i,&p)| i == p));
        assert!(a.chunks(ld).all(|c| c[..m].iter().all(|v| v.is_finite()) && c[m..].iter().all(|v| v.is_nan())));
    }
}
