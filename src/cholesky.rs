//! Cholesky (LAPACK potrf / potrs / potri), column-major. `Upper`: A = U^T U; `Lower`: A = L L^T. Only the `uplo`
//! triangle of `A` (diagonal included) is read or written. Slices need only `ld * (cols - 1) + rows`. Factor by
//! blocked panels and recursive diagonal bisection (split rounded to 16, leaves <= 32): factor A11, TRSM the off-diagonal block, SYRK
//! it out of A22, factor A22. `Err(j)`: the first (0-based) diagonal whose pivot is nonpositive or not finite.
//! Panics on `ld < max(1, rows)`, a slice shorter than the minimal length, or an overflowing length.

use crate::{Diag, Layout::ColMajor, Side, Transpose, Transpose::{NoTrans, Trans}, Uplo};
use std::ops::{Add, Div, Mul, Sub};

type Trsm<T> = fn(crate::Layout, Side, Uplo, Transpose, Diag, usize, usize, T, &[T], usize, &mut [T], usize);
type Syrk<T> = fn(crate::Layout, Uplo, Transpose, usize, usize, T, &[T], usize, T, &mut [T], usize);
type Gemm<T> = fn(crate::Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Packed<T> = fn(bool, bool, usize, usize, T, &[T], usize, T, &mut [T], usize) -> bool;
type Cross<T> = fn(bool, usize, usize, &[T], usize, &mut [T], usize);
type Gram<T> = fn(bool, usize, &[T], &mut [T], usize) -> bool;
type Ops<T> = (Trsm<T>, Syrk<T>, Gemm<T>, fn(T) -> T, T, Packed<T>, Cross<T>, Gram<T>); // (trsm, syrk, gemm, sqrt, one, packed syrk, triangular product, Gram product)
const F64: Ops<f64> = (crate::trsm_f64, crate::syrk_f64, crate::gemm_f64, f64::sqrt, 1.0, crate::blis::syrk_f64, crate::blis::cross_f64, crate::blis::gram_f64);
const F32: Ops<f32> = (crate::trsm_f32, crate::syrk_f32, crate::gemm_f32, f32::sqrt, 1.0, crate::blis::syrk_f32, crate::blis::cross_f32, crate::blis::gram_f32);

/// Factors the `n x n` `A` in place; on `Err` the factorization stopped at that column.
pub fn potrf_f64(uplo: Uplo, n: usize, a: &mut [f64], lda: usize) -> Result<(), usize> {
    let _timer = crate::monitor::enter("potrf_f64");
    check("A", a.len(), lda, n, n); // before any arithmetic on n: n*n <= a.len() from here on
    #[cfg(target_arch = "x86_64")]
    let ops = {
        if n >= 512 && crate::pool::threads() > 1 && crate::avx2_fma() {
            if let Some(res) = potrf_tiled_f64(uplo, n, a, lda) { return res }
        }
        // One worker, Lower, n % 8 == 0 and 4n^2 bytes <= half the 36 MiB LLC (4096 keeps the old path).
        let hist = uplo == Uplo::Lower && (384..=2172).contains(&n) && n % 8 == 0 && 4 * n * n <= 18 << 20
            && crate::pool::threads() == 1 && crate::avx2_fma()
            && HIST.try_with(|s| s.try_borrow_mut().is_ok_and(|mut s| {
                let (need, len) = (n * n / 2 + 7, s.0.len()); // n^2/2 slab doubles + up to 7 for 64-byte alignment
                if len < need && s.0.try_reserve_exact(need - len).is_err() { return false }
                s.0.resize(need.max(len), 0.); // grow-only
                s.1 = (n, a.as_ptr() as usize, lda, 0); // rebuilt every call: no column is appended yet
                true
            })).unwrap_or(false);
        if hist { &HIST_OPS } else { &F64 }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let ops = &F64;
    potrf(ops, uplo, n, a, lda)
}
#[cfg(target_arch = "x86_64")]
static TILE_F64: crate::pool::PerProcess<std::sync::Mutex<Vec<f64>>> = crate::pool::PerProcess::new();
/// Single-barrier pre-packed compact-tile Atomic-DAG Cholesky (f64, Lower & Upper) on 2+ workers.
/// Tile `b` is a multiple of 24 (`lcm(8,6)`): off-diagonal tiles pack once after TRSM into MR=8 / NR=6
/// panels so every trailing GEMM and diagonal SYRK calls `bismuth_ukr_f64_8x6` directly with zero re-packing.
/// When a diagonal tile fails, the tile columns before it are still finished, and in its own the rows before the bad pivot.
/// The tiles below it and to its right keep the entries of `A`. So `A` does not depend on the order in which the workers ran.
#[cfg(target_arch = "x86_64")]
fn potrf_tiled_f64(uplo: Uplo, n: usize, a: &mut [f64], lda: usize) -> Option<Result<(), usize>> {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
    #[derive(Clone, Copy)] struct Ptr(*mut f64);
    // SAFETY: workers access disjoint (i, j) tiles of `a` and `buf` under exclusive BUSY/Release-Acquire protocol.
    unsafe impl Send for Ptr {}
    // SAFETY: same disjoint tile protocol as Send.
    unsafe impl Sync for Ptr {}
    #[repr(align(64))] struct Slot(AtomicU32);
    let b = if n <= 1280 { 48 } else if n <= 2560 { 72 } else { 120 };
    let (nt, b2, lower) = (n.div_ceil(b), b * b, uplo == Uplo::Lower);
    let (num, t) = (nt * (nt + 1) / 2, crate::pool::threads().min(nt * (nt + 1) / 2));
    let need = (2 * num + t) * b2 + 8;
    let dispatch = crate::pool::Dispatch::current();
    // Never call a foreign scheduler while holding the shared tile cache.
    let mut guard = if dispatch.custom() { None } else { Some(TILE_F64.try_lock().ok()?) };
    let mut local = Vec::new();
    let tiles = guard.as_deref_mut().unwrap_or(&mut local);
    let cur_len = tiles.len();
    if cur_len < need { tiles.try_reserve_exact(need - cur_len).ok()?; tiles.resize(need, 0.0); }
    let off = tiles.as_ptr().align_offset(64);
    let (ap, tp, busy) = (Ptr(a.as_mut_ptr()), Ptr(tiles[off..].as_mut_ptr()), 1u32 << 31);
    let state: Vec<Slot> = (0..num).map(|_| Slot(AtomicU32::new(0))).collect();
    let (diag_k, min_col, next_w, abort, err_col, stop) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false), AtomicUsize::new(usize::MAX), AtomicUsize::new(nt));
    let (id, dim) = (|i: usize, j: usize| i * (i + 1) / 2 + j, |q: usize| b.min(n - q * b));
    struct AbortGuard<'a>(&'a AtomicBool, bool);
    impl Drop for AbortGuard<'_> { fn drop(&mut self) { if !self.1 { self.0.store(true, Release); } } }
    dispatch.run(t, &|| {
        let mut _ag = AbortGuard(&abort, false);
        let ((ap, tp), wid) = (({ let x = ap; x.0 }, { let x = tp; x.0 }), next_w.fetch_add(1, Relaxed));
        // SAFETY: each worker gets a unique wid < t, owning its private b2 scratch slice at (2*num + wid)*b2.
        let lt_buf = unsafe { std::slice::from_raw_parts_mut(tp.add((2 * num + wid) * b2), b2) };
        while !abort.load(Acquire) {
            let dk = diag_k.load(Acquire);
            if dk >= nt { break }
            let mut mc = min_col.load(Relaxed);
            while mc < dk && (mc + 1..nt).all(|i| state[id(i, mc)].0.load(Relaxed) == (mc + 2) as u32) {
                let _ = min_col.compare_exchange(mc, mc + 1, Relaxed, Relaxed);
                mc += 1;
            }
            // Only one diagonal tile can fail, because all later ones wait for it. No tile from its column on is needed any more.
            let end = stop.load(Acquire);
            if mc >= end { break }
            let mut worked = false;
            'scan: for pass in 0..1 { let _ = pass;
                for j in mc..end { for i in j..nt {
                    let (q, st) = (id(i, j), state[id(i, j)].0.load(Acquire));
                    if st & busy != 0 || st == (j + 2) as u32 { continue }
                    let ready = if st == 0 {
                        (j == 0 && (i == 0 || state[0].0.load(Acquire) == 2))
                            || (j > 0 && state[id(i, 0)].0.load(Acquire) == 2 && state[id(j, 0)].0.load(Acquire) == 2)
                    } else {
                        let k = (st - 1) as usize;
                        if k < j { state[id(i, k)].0.load(Acquire) == (k + 2) as u32 && state[id(j, k)].0.load(Acquire) == (k + 2) as u32 }
                        else { i == j || state[id(j, j)].0.load(Acquire) == (j + 2) as u32 }
                    };
                    if !ready || state[q].0.compare_exchange(st, st | busy, Acquire, Relaxed).is_err() { continue }
                    worked = true;
                    let (ri, rj, mut cur) = (dim(i), dim(j), st);
                    let (ri8, rj6, i0, j0) = (ri.next_multiple_of(8), rj.next_multiple_of(6), i * b, j * b);
                    // SAFETY: exclusive BUSY on tile q grants sole mutable access to slot q (size b2 >= ri8*rj6).
                    let tile = unsafe { std::slice::from_raw_parts_mut(tp.add(q * b2), ri8 * rj6) };
                    if cur == 0 { tile.fill(0.0); cur = 1; }
                    if pass == 0 {
                        while (cur as usize) <= j {
                            let k = (cur - 1) as usize;
                            if state[id(i, k)].0.load(Acquire) != (k + 2) as u32 || state[id(j, k)].0.load(Acquire) != (k + 2) as u32 { break }
                            let (pa, pb) = (id(i, k) * b2, (num + id(j, k)) * b2);
                            for jr in (0..rj6).step_by(6) { for ir in (0..ri8).step_by(8) {
                                if i == j && ir + 8 <= jr { continue }
                                // SAFETY: AVX2+FMA checked; state==k+2 guarantees frozen MR=8 / NR=6 packed panels (k<j => rk=b); tile owns ri8*rj6.
                                unsafe { crate::ukr::bismuth_ukr_f64_8x6(b, tp.add(pa + ir * b), tp.add(pb + jr * b), tile.as_mut_ptr().add(jr * ri8 + ir), ri8, -1.0, 1.0) }
                            }}
                            cur += 1;
                        }
                        if cur == (j + 1) as u32 && (i == j || state[id(j, j)].0.load(Acquire) == (j + 2) as u32) {
                            // Add A(i,j) once after all -L(i,k)L(j,k)^T panels so cancellation matches sequential accumulation.
                            for c in 0..rj { for r in (if i == j { c } else { 0 })..ri {
                                // SAFETY: i0+r<n, j0+c<n; reads only uplo triangle of `a` before any write to (i, j).
                                tile[c * ri8 + r] += unsafe { *ap.add(if lower { (j0 + c) * lda + i0 + r } else { (i0 + r) * lda + j0 + c }) };
                            }}
                            if i == j {
                                match potrf(&F64, Uplo::Lower, rj, tile, ri8) {
                                    Ok(()) => {
                                        // SAFETY: disjoint (j,j) cells inside uplo triangle of `a`; exclusive BUSY held.
                                        for c in 0..rj { for r in c..rj { unsafe { *ap.add(if lower { (j0 + c) * lda + j0 + r } else { (j0 + r) * lda + j0 + c }) = tile[c * ri8 + r]; } } }
                                        state[q].0.store((j + 2) as u32, Release); diag_k.fetch_max(j + 1, Release); break 'scan
                                    }
                                    Err(e) => {
                                        // SAFETY: publish completed prefix 0..e, then freeze tile q in terminal BUSY state.
                                        for c in 0..e { for r in c..rj { unsafe { *ap.add(if lower { (j0 + c) * lda + j0 + r } else { (j0 + r) * lda + j0 + c }) = tile[c * ri8 + r]; } } }
                                        err_col.store(j * b + e, Release); stop.store(j, Release); state[q].0.store((j + 2) as u32 | busy, Release); break 'scan
                                    }
                                }
                            } else {
                                // SAFETY: L(j,j) is frozen (state==j+2, rj=b); Lt_pack(q) exclusively owned via BUSY on q.
                                let (ljj, ltp) = unsafe { (std::slice::from_raw_parts(tp.add(id(j, j) * b2), b2), std::slice::from_raw_parts_mut(tp.add((num + q) * b2), ri.next_multiple_of(6) * rj)) };
                                let lt = &mut lt_buf[..rj * ri];
                                for r in 0..ri { for c in 0..rj { lt[r * rj + c] = tile[c * ri8 + r]; } }
                                crate::trsm_f64(ColMajor, Side::Left, Uplo::Lower, NoTrans, Diag::NonUnit, rj, ri, 1.0, ljj, b, lt, rj);
                                // SAFETY: disjoint (i,j) cells inside uplo triangle of `a`; sequential column writes.
                                if lower { for c in 0..rj { for r in 0..ri { unsafe { *ap.add((j0 + c) * lda + i0 + r) = lt[r * rj + c]; } } } }
                                else { for r in 0..ri { unsafe { std::ptr::copy_nonoverlapping(lt.as_ptr().add(r * rj), ap.add((i0 + r) * lda + j0), rj); } } }
                                for ir in (0..ri8).step_by(8) { for p in 0..rj { for h in 0..8 { tile[ir * rj + 8 * p + h] = if ir + h < ri { lt[(ir + h) * rj + p] } else { 0.0 }; }}}
                                for jr in (0..ri.next_multiple_of(6)).step_by(6) { for p in 0..rj { for h in 0..6 { ltp[jr * rj + 6 * p + h] = if jr + h < ri { lt[(jr + h) * rj + p] } else { 0.0 }; }}}
                                cur = (j + 2) as u32;
                            }
                        }
                    }
                    state[q].0.store(cur, Release);
                    break 'scan;
                }}
            }
            if !worked { std::hint::spin_loop(); }
        }
        _ag.1 = true;
    });
    let e = err_col.load(Acquire);
    Some(if e == usize::MAX { Ok(()) } else { Err(e) })
}
#[cfg(target_arch = "x86_64")]
thread_local!(static HIST: std::cell::RefCell<(Vec<f64>, (usize, usize, usize, usize))> = const { std::cell::RefCell::new((Vec::new(), (0, 0, 0, 0))) });
pub(crate) fn trim_local() -> usize {
    #[cfg(target_arch = "x86_64")]
    return HIST.try_with(|c| c.try_borrow_mut().map_or(0, |mut g| { let b = g.0.capacity() * 8; *g = (Vec::new(), (0, 0, 0, 0)); b })).unwrap_or(0);
    #[cfg(not(target_arch = "x86_64"))]
    0
}
pub(crate) fn trim_shared() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let mut g = TILE_F64.lock().unwrap_or_else(|e| e.into_inner());
        let b = g.capacity() * 8; *g = Vec::new(); b
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}
// F64 with the panel products (slots 2 and 5) read from one packed copy of the solved prefix, which the 192-column
// right solve (slot 0) writes as it goes. Diagonal children (< 384) never use slots 2 and 5 and never solve 192
// columns; any other call falls through to F64 unchanged.
#[cfg(target_arch = "x86_64")]
const HIST_OPS: Ops<f64> = (hist_trsm, F64.1, hist_gemm, F64.3, F64.4, hist_syrk, F64.6, F64.7);
/// History H (64-byte aligned): L(r + t, p) at H[r^2/2 + 8p + t], r % 8 == 0, t < 8, p < r. Record: (root n, root
/// address, lda, columns appended). Runs `f` on (H, record) only if `ok` holds; a miss falls back for good.
#[cfg(target_arch = "x86_64")]
fn with_hist(ok: impl FnOnce(&(usize, usize, usize, usize)) -> bool, f: impl FnOnce(&mut [f64], &mut (usize, usize, usize, usize))) -> bool {
    HIST.try_with(|s| s.try_borrow_mut().is_ok_and(|mut s| {
        let (off, (v, r)) = (s.0.as_ptr().align_offset(64), &mut *s);
        let h = v.get_mut(off..).and_then(|h| h.get_mut(..r.0 * r.0 / 2));
        let Some(h) = h.filter(|_| r.0 != 0 && ok(r)) else { r.0 = 0; return false };
        f(h, r);
        true
    })).unwrap_or(false)
}
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn hist_syrk(lower: bool, tr: bool, d: usize, j: usize, alpha: f64, a: &[f64], lda: usize, beta: f64, c: &mut [f64], ldc: usize) -> bool {
    with_hist(|&(n, root, ld, done)| lower && !tr && alpha == -1. && beta == 1. && a.as_ptr() as usize == root + 8 * j
        && lda == ld && ldc == d && j % 8 == 0 && d % 8 == 0 && j + d <= n && done <= j, |h, r| {
        // Append rows j..n of columns done..j (all earlier columns of these rows are already in H).
        for first in (j..r.0).step_by(64) { // keep at most eight output pages active at this p
            let last = (first+64).min(r.0);
            for p in r.3..j { for i in (first..last).step_by(8) {
                h[i * i / 2 + 8 * p..][..8].copy_from_slice(&a[i - j + p * lda..][..8]);
            }}
        }
        r.3 = j;
        hist_product(h, j, (j, j + d), (j, j + d), c, ldc);
    }) || F64.5(lower, tr, d, j, alpha, a, lda, beta, c, ldc)
}
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn hist_gemm(l: crate::Layout, ta: Transpose, tb: Transpose, m: usize, d: usize, j: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if !with_hist(|&(n, root, ld, done)| l == ColMajor && ta == NoTrans && tb == Trans && alpha == -1. && beta == 1.
        && b.as_ptr() as usize == root + 8 * j && a.as_ptr() as usize == root + 8 * (j + d) && lda == ld && ldb == ld
        && ldc == ld && done == j && d % 8 == 0 && j + d + m == n, |h, r| hist_product(h, j, (j + d, r.0), (j, j + d), c, ldc)) {
        F64.2(l, ta, tb, m, d, j, alpha, a, lda, b, ldb, beta, c, ldc)
    }
}
/// X U = B for B = rows done + 192..n of columns done..done + 192 (U = L^T of that panel's diagonal, ld 192), with
/// trsm's values, also storing X in H. Any other call (diagonal children included) goes to F64.0 before the record.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn hist_trsm(l: crate::Layout, s: Side, up: Uplo, t: Transpose, dg: Diag, m: usize, d: usize, alpha: f64, u: &[f64], ldu: usize, b: &mut [f64], ldb: usize) {
    let (bp, bl) = (b.as_ptr() as usize, b.len()); // validated before the first store
    if !(d == 192 && ldu == 192 && l == ColMajor && s == Side::Right && up == Uplo::Upper && t == NoTrans && dg == Diag::NonUnit
        && alpha == 1. && m >= 192 && m % 8 == 0 && u.len() >= 192 * 192) || !with_hist(|&(n, root, ld, done)| ldb == ld
        && done + 192 + m == n && bp == root + 8 * (done * ld + done + 192) && bl >= 191 * ld + m, |h, r| {
        let unit = (0..192).all(|k| u[k * 193] == 1.); // as trsm: o = m >= 4 checks every pivot once
        // Complete the solve on each 32-row strip while its right-hand sides and packed rows fit in L2.
        for start in (r.3 + 192..r.0).step_by(32) {
            emit_solve(h, (r.3, start, r.0.min(start + 32)), (0, 192), unit, u, b, ldb);
        }
        r.3 += 192; // every row of the panel is now in H: the next hist_syrk append is empty
    }) { F64.0(l, s, up, t, dg, m, d, alpha, u, ldu, b, ldb) }
}
/// Columns c..c + w of X U = B in trsm's forward right halving (192, 96, 48, 24 = 8 + 16, 16 = 8 + 8). Each join
/// subtracts H x U with gemm's direct NN tiles: K cut at 64 (only the 96 join), widths 6, else 4, from the target start.
#[cfg(target_arch = "x86_64")]
fn emit_solve(h: &mut [f64], (j, start, end): (usize, usize, usize), (c, w): (usize, usize), unit: bool, u: &[f64], b: &mut [f64], ld: usize) {
    if w == 8 {
        for i in (start..end).step_by(8) {
            let z = i * i / 2 + 8 * (j + c); // L(i + t, j + c + k) at H[z + 8k + t]; z + 64 <= (i + 8)^2 / 2 <= n^2 / 2
            // SAFETY: AVX2+FMA (potrf_f64 dispatch); checked slices: U's 8x8 block at (c, c), rows i + e.. of B's
            // columns c..c + 8 (7 ld + 4) and 60 doubles of H. H, U and B are disjoint allocations or columns.
            for e in [0, 4] { unsafe { bismuth_ukr_f64_4x8_emit(unit, &u[c * 193..][..7 * 193 + 1], &mut b[i + e - j - 192 + c * ld..][..7 * ld + 4], ld, &mut h[z + e..][..60]) } }
        }
        return
    }
    let d1 = if w > 16 { w / 2 / 8 * 8 } else { w / 2 };
    emit_solve(h, (j, start, end), (c, d1), unit, u, b, ld);
    let (to, tl) = (c + d1, w - d1);
    let wd = |jr: usize| if tl - jr >= 10 || tl - jr == 6 { 6 } else { 4 };
    for pc in (0..d1).step_by(64) {
        let kc = 64.min(d1 - pc);
        let mut jr = 0;
        while jr < tl {
            let w = wd(jr);
            for i in (start..end).step_by(8) {
                // A columns j + c + pc.. are solved (left child); U rows c + pc.., columns to + jr..; B rows i...
                let a = h[i * i / 2 + 8 * (j + c + pc)..][..8 * kc].as_ptr();
                let y = b[i - j - 192 + (to + jr) * ld..][..(w - 1) * ld + 8].as_mut_ptr();
                let x = u[c + pc + (to + jr) * 192..][..(w - 1) * 192 + kc].as_ptr();
                // SAFETY: AVX2+FMA (potrf_f64 dispatch); spans 8kc (ld 8), (w-1)192 + kc and (w-1)ld + 8 checked
                // above. H, U and B are disjoint; the read H columns were stored before this write of B.
                unsafe { if w == 6 { crate::ukr::bismuth_ukr_f64_8x6_direct(kc, a, 8, x, 192, y, ld, -1., 1.) }
                    else { crate::ukr::bismuth_ukr_f64_8x4_direct::<false>(kc, a, 8, x, 192, y, ld, -1., 1.) } }
            }
            jr += w;
        }
    }
    emit_solve(h, (j, start, end), (to, tl), unit, u, b, ld);
}
/// Rows 0..4 of columns 0..8 of X U = B as trsm's d = 8 right leaf: x_k = b_k / U(k, k) unless unit, then
/// b_t - U(k, t) x_k for t > k (no FMA). Column k goes to b[k ld..] and to h[8k..].
/// # Safety
/// AVX2+FMA. Slice lengths are asserted.
#[inline(never)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f64_4x8_emit(unit: bool, u: &[f64], b: &mut [f64], ld: usize, h: &mut [f64]) {
    use core::arch::x86_64::*;
    assert!(u.len() > 7 * 193 && b.len() >= 7 * ld + 4 && h.len() >= 60);
    let mut v = [_mm256_setzero_pd(); 8];
    // SAFETY: k ld + 4 <= 7 ld + 4 <= b.len() for k < 8.
    for (k, v) in v.iter_mut().enumerate() { *v = unsafe { _mm256_loadu_pd(b.as_ptr().add(k * ld)) } }
    for k in 0..8 {
        if !unit { v[k] = _mm256_div_pd(v[k], _mm256_set1_pd(u[k * 193])) }
        for t in k + 1..8 { v[t] = _mm256_sub_pd(v[t], _mm256_mul_pd(_mm256_set1_pd(u[k + 192 * t]), v[k])) }
    }
    // SAFETY: B as for the loads; 8k + 4 <= 60 <= h.len().
    for (k, v) in IntoIterator::into_iter(v).enumerate() { unsafe {
        _mm256_storeu_pd(b.as_mut_ptr().add(k * ld), v);
        _mm256_storeu_pd(h.as_mut_ptr().add(8 * k), v);
    } }
}
/// C(i - r.0, q - s.0) -= L(i, 0..k) . L(q, 0..k) for i in r, q in s, i >= q, per balanced K block, as blis `serial`.
#[cfg(target_arch = "x86_64")]
fn hist_product(h: &[f64], k: usize, r: (usize, usize), s: (usize, usize), c: &mut [f64], ldc: usize) {
    let kb = k.div_ceil(k.div_ceil(384));
    for pc in (0..k).step_by(kb) {
        let kc = kb.min(k - pc);
        for ic in (r.0..r.1).step_by(288) { for jr in (s.0..s.1).step_by(6) {
            let nr = 6.min(s.1 - jr); // even: s.1 - s.0 is a multiple of 8
            // Pair q, q+1 (q even) shares one slab. An absent pair reads pair jr; its lanes are discarded.
            let b = core::array::from_fn(|t| { let q = if jr + 2 * t < s.1 { jr + 2 * t } else { jr };
                h[(q & !7) * (q & !7) / 2 + q % 8 + 8 * pc..][..8 * kc - 6].as_ptr() });
            for ir in (ic..r.1.min(ic + 288)).step_by(8).filter(|&ir| ir + 7 >= jr) {
                let (a, o) = (h[ir * ir / 2 + 8 * pc..][..8 * kc].as_ptr(), ir - r.0 + (jr - s.0) * ldc);
                if nr == 6 && ir >= jr + 5 {
                    // SAFETY: AVX2+FMA (dispatch); a has 8kc doubles and each b 8(kc-1)+2 (checked slices),
                    // C(o + q*ldc .. +8) for q < 6 lies in the checked slice; H and C are disjoint.
                    unsafe { bismuth_ukr_f64_8x6_history(kc, a, b, c[o..o + 5 * ldc + 8].as_mut_ptr(), ldc) }
                } else { // crossing or short tile: -1 * dot (from -0.0), then add C on active lanes
                    let mut t = [-0.0; 48];
                    // SAFETY: as above, with t holding 8 rows x 6 columns at ldc 8.
                    unsafe { bismuth_ukr_f64_8x6_history(kc, a, b, t.as_mut_ptr(), 8) }
                    for (q, i) in (0..nr).flat_map(|q| (0..8).map(move |i| (q, i))).filter(|&(q, i)| ir + i >= jr + q) {
                        c[o + q * ldc + i] = t[q * 8 + i] + c[o + q * ldc + i];
                    }
                }
            }
        }}
    }
}
/// C[0..8, 0..6] = fma(-1, A B, C), A (i, p) at a[8p + i], B (p, 2h + e) at b[h][8p + e], sums from +0 in increasing p.
/// # Safety
/// AVX2+FMA; k >= 1; a readable for 8k doubles, each b[h] for 8(k-1)+2; c + j*ldc .. +8 read/writable for j < 6.
#[inline(never)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f64_8x6_history(k: usize, a: *const f64, b: [*const f64; 3], c: *mut f64, ldc: usize) {
    use core::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_pd(); 2]; 6];
    // SAFETY: each C endpoint is live. A lookahead below only forms a wrapping hint.
    unsafe { for j in 0..6 { for i in [0,7] { _mm_prefetch::<_MM_HINT_T0>(c.add(j*ldc+i).cast()); } } }
    for p in 0..k {
        // SAFETY: p < k keeps a[8p..8p+8] and b[h][8p..8p+2] inside the contract.
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(a.wrapping_add(8*p+64).cast());
            let (a0, a1) = (_mm256_loadu_pd(a.add(8 * p)), _mm256_loadu_pd(a.add(8 * p + 4)));
            for (j, col) in acc.iter_mut().enumerate() {
                let bj = _mm256_broadcast_sd(&*b[j / 2].add(8 * p + j % 2));
                col[0] = _mm256_fmadd_pd(a0, bj, col[0]);
                col[1] = _mm256_fmadd_pd(a1, bj, col[1]);
            }
        }
    }
    // SAFETY: c + (j/2)*ldc + 4(j%2) .. +4 lies in the caller's tile.
    for j in 0..12 { unsafe { let cj = c.add(j / 2 * ldc + 4 * (j % 2)); _mm256_storeu_pd(cj, _mm256_fmadd_pd(_mm256_set1_pd(-1.), acc[j / 2][j % 2], _mm256_loadu_pd(cj))) } }
}
/// Single-precision [`potrf_f64`].
pub fn potrf_f32(uplo: Uplo, n: usize, a: &mut [f32], lda: usize) -> Result<(), usize> {
    let _timer = crate::monitor::enter("potrf_f32");
    potrf(&F32, uplo, n, a, lda)
}
/// Solves `A X = B` in place (`B` is `n x nrhs`) with the factor from [`potrf_f64`].
pub fn potrs_f64(uplo: Uplo, n: usize, nrhs: usize, a: &[f64], lda: usize, b: &mut [f64], ldb: usize) {
    let _timer = crate::monitor::enter("potrs_f64");
    potrs(&F64, uplo, n, nrhs, a, lda, b, ldb)
}
/// Single-precision [`potrs_f64`].
pub fn potrs_f32(uplo: Uplo, n: usize, nrhs: usize, a: &[f32], lda: usize, b: &mut [f32], ldb: usize) {
    let _timer = crate::monitor::enter("potrs_f32");
    potrs(&F32, uplo, n, nrhs, a, lda, b, ldb)
}
/// Overwrites the factor from [`potrf_f64`] with that triangle of `A^-1`; `Err(j)`, nothing written, on a zero or
/// non-finite diagonal. Cost: out-of-place TRTRI on triangular K panels (~n^3/6 FMA) + recursive LAUUM (~n^3/6) and n^2 scratch, vs LAPACK's n^3/3.
pub fn potri_f64(uplo: Uplo, n: usize, a: &mut [f64], lda: usize) -> Result<(), usize> {
    let _timer = crate::monitor::enter("potri_f64");
    potri(&F64, ((1e-150, 1e90), |x| x), uplo, n, a, lda)
}
/// Single-precision [`potri_f64`].
pub fn potri_f32(uplo: Uplo, n: usize, a: &mut [f32], lda: usize) -> Result<(), usize> {
    let _timer = crate::monitor::enter("potri_f32");
    potri(&F32, ((1e-18, 1e6), |x| x as f32), uplo, n, a, lda)
}
fn check(name: &str, len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::cholesky: ld{name}={ld} < {}", rows.max(1));
    if rows == 0 || cols == 0 { return }
    let need = ld.checked_mul(cols - 1).and_then(|x| x.checked_add(rows));
    let need = need.unwrap_or_else(|| panic!("bismuth::cholesky: ld{name}={ld} * {} + {rows} overflows usize", cols - 1));
    assert!(len >= need, "bismuth::cholesky: {} has {} elements, needs {}", name, len, need);
}
/// Index of `L(i, j)`, `i >= j`, where `L = U^T` for `Upper`: only the stored triangle is ever addressed.
fn at(lower: bool, lda: usize) -> impl Fn(usize, usize) -> usize { move |i, j| if lower { i + j * lda } else { j + i * lda } }
#[expect(clippy::eq_op, reason = "Self-subtraction rejects infinite pivots without converting precision.")]
fn bad<T: Copy + PartialOrd + Sub<Output = T>>(d: T, zero: T) -> bool { !(d > zero && d - d == zero) } // also NaN, inf
fn potrf<T>(o: &Ops<T>, uplo: Uplo, n: usize, a: &mut [T], lda: usize) -> Result<(), usize>
where T: Copy + PartialOrd + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    check("A", a.len(), lda, n, n); // re-checked per level on the sub-slice: O(1)
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let (l, one, zero, id) = (uplo == Uplo::Lower, o.4, o.4 - o.4, at(uplo == Uplo::Lower, lda));
    // On one worker, update an entire block column from the preceding columns. Store its
    // diagonal factor transposed for the direct NN kernels in the right solve.
    let single = if n >= 384 { 192 } else { 96 };
    if l && n >= 2 * single && (n >= 384 || n > 192) && crate::pool::threads() == 1 {
        let mut u = vec![zero; single * single];
        for j in (0..n).step_by(single) {
            let (prev, panel) = a.split_at_mut(j * lda);
            let block = &mut panel[j..];
            let m = n-j;
            let d = if m < 2*single { m } else { single };
            let mut factored = false;
            if j != 0 {
                // The last panel may be wider than single. Follow syrk_rec's
                // splits to preserve the final addition on every diagonal leaf.
                let leaf_end = |q| {
                    let (mut lo, mut hi) = (0, d);
                    while hi - lo > 64 {
                        let mid = lo + (hi - lo) / 2 / 16 * 16;
                        if q < mid { hi = mid } else { lo = mid }
                    }
                    hi
                };
                if d > single { u.resize(d*d, zero); }
                let packed = {
                    // In the first panel, fma(-1, sum, -0) has the sign of
                    // -sum even when sum is zero, just like beta-zero GEMM.
                    let neg_zero = zero * (zero-one);
                    for q in 0..d {
                        let group = leaf_end(q);
                        u[q*d+q..q*d+group].fill(neg_zero);
                        u[q*d+group..(q+1)*d].copy_from_slice(&block[q*lda+group..q*lda+d]);
                    }
                    (o.5)(true, false, d, j, zero-one, &prev[j..], lda, one, &mut u, d)
                };
                if packed {
                    // Finish and factor the diagonal in compact storage. Copy back
                    // the partial factor as well when the first bad pivot stops us.
                    for q in 0..d {
                        for i in q..leaf_end(q) { u[q*d+i] = u[q*d+i]+block[q*lda+i] }
                    }
                    let result = potrf(o, uplo, d, &mut u, d);
                    for q in 0..d {
                        block[q*lda+q..q*lda+d].copy_from_slice(&u[q*d+q..(q+1)*d]);
                    }
                    result.map_err(|i| i+j)?;
                    factored = true;
                } else { (o.1)(ColMajor, uplo, NoTrans, d, j, zero-one, &prev[j..], lda, one, block, lda); }
            }
            if !factored { potrf(o, uplo, d, block, lda).map_err(|i| i+j)?; }
            if m == d { return Ok(()) }
            if j != 0 {
                (o.2)(ColMajor, NoTrans, Trans, m-d, d, j, zero-one, &prev[j+d..], lda, &prev[j..], lda, one, &mut block[d..], lda);
            }
            if factored {
                for i in 0..d { for k in 0..i { u[k+i*d] = u[i+k*d]; } }
            } else {
                for i in 0..d { for k in 0..=i { u[k+i*d] = block[i+k*lda]; } }
            }
            (o.0)(ColMajor, Side::Right, Uplo::Upper, NoTrans, Diag::NonUnit, m-d, d, one, &u, d, &mut block[d..], lda);
        }
        return Ok(());
    }
    if n <= 32 { // left-looking unblocked leaf
        for j in 0..n {
            let d = (0..j).fold(a[id(j, j)], |d, k| d - a[id(j, k)] * a[id(j, k)]);
            if bad(d, zero) { return Err(j) }
            a[id(j, j)] = (o.3)(d);
            for i in j + 1..n { a[id(i, j)] = (0..j).fold(a[id(i, j)], |s, k| s - a[id(i, k)] * a[id(j, k)]) / a[id(j, j)] }
        }
        return Ok(());
    }
    // Capping the panel keeps the trailing update inside one packed K block for both precisions.
    // The lower panel shares columns with A11 only, so copy just that small triangle and solve in place.
    let nb = if n <= 2048 { 128 } else { 192 };
    if n >= 2 * nb && crate::pool::threads() > 1 {
        let mut w = Vec::new();
        for j in (0..n).step_by(nb) {
            let b = &mut a[j + j * lda..];
            let m = n - j;
            if m < 2 * nb { return potrf(o, uplo, m, b, lda).map_err(|i| i + j) }
            potrf(o, uplo, nb, b, lda).map_err(|i| i + j)?;
            let (left, right) = b.split_at_mut(nb * lda);
            let r = m - nb;
            if l {
                w.resize(nb * nb, zero);
                for k in 0..nb { w[k * nb + k..][..nb-k].copy_from_slice(&left[k * lda + k..][..nb-k]) }
                (o.0)(ColMajor, Side::Right, uplo, Trans, Diag::NonUnit, r, nb, one, &w, nb, &mut left[nb..], lda);
                if !(o.5)(true, false, r, nb, zero-one, &left[nb..], lda, one, &mut right[nb..], lda) {
                    (o.1)(ColMajor, uplo, NoTrans, r, nb, zero-one, &left[nb..], lda, one, &mut right[nb..], lda);
                }
            } else {
                w.clear();
                for col in right.chunks(lda).take(r) { w.extend_from_slice(&col[..nb]) }
                (o.0)(ColMajor, Side::Left, uplo, Trans, Diag::NonUnit, nb, r, one, left, lda, &mut w, nb);
                if !(o.5)(false, true, r, nb, zero-one, &w, nb, one, &mut right[nb..], lda) {
                    (o.1)(ColMajor, uplo, Trans, r, nb, zero-one, &w, nb, one, &mut right[nb..], lda);
                }
                for (col, x) in right.chunks_mut(lda).zip(w.chunks(nb)) { col[..nb].copy_from_slice(x) }
            }
        }
        return Ok(());
    }
    let (n1, n2) = (n / 2 / 16 * 16, n - n / 2 / 16 * 16);
    potrf(o, uplo, n1, a, lda)?;
    if l && n1 <= 128 {
        // Copy only the stored triangle, transposed. A21 stays in place in
        // the first n1 columns, disjoint from A22. At n1 <= 128 every
        // triangular sub-update has at most 64 terms in either orientation.
        let (left,right) = a.split_at_mut(n1*lda);
        let mut upper = vec![zero; n1*n1];
        for i in 0..n1 { for j in 0..=i { upper[i*n1+j] = left[j*lda+i] } }
        let x = &mut left[n1..];
        (o.0)(ColMajor, Side::Right, Uplo::Upper, NoTrans, Diag::NonUnit, n2, n1, one, &upper, n1, x, lda);
        (o.1)(ColMajor, uplo, NoTrans, n2, n1, zero-one, x, lda, one, &mut right[n1..], lda);
        return potrf(o, uplo, n2, &mut right[n1..], lda).map_err(|j| j+n1)
    }
    // The off-diagonal block (lower: A21, n2 x n1; upper: A12, n1 x n2) shares columns with A11 or A22: copy it out.
    let (r, c, off) = if l { (n2, n1, n1) } else { (n1, n2, n1 * lda) }; let mut w = vec![zero; r * c];
    for j in 0..c { w[j * r..][..r].copy_from_slice(&a[off + j * lda..][..r]) }
    (o.0)(ColMajor, if l { Side::Right } else { Side::Left }, uplo, Trans, Diag::NonUnit, r, c, one, a, lda, &mut w, r);
    (o.1)(ColMajor, uplo, if l { NoTrans } else { Trans }, n2, n1, zero - one, &w, r, one, &mut a[n1 + n1 * lda..], lda);
    for j in 0..c { a[off + j * lda..][..r].copy_from_slice(&w[j * r..][..r]) }
    potrf(o, uplo, n2, &mut a[n1 + n1 * lda..], lda).map_err(|j| j + n1)
}
#[allow(clippy::too_many_arguments)]
fn potrs<T: Copy>(o: &Ops<T>, uplo: Uplo, n: usize, nrhs: usize, a: &[T], lda: usize, b: &mut [T], ldb: usize) {
    check("A", a.len(), lda, n, n); check("B", b.len(), ldb, n, nrhs);
    let ts = if uplo == Uplo::Lower { [NoTrans, Trans] } else { [Trans, NoTrans] }; // L then L^T; U^T then U
    for t in ts { (o.0)(ColMajor, Side::Left, uplo, t, Diag::NonUnit, n, nrhs, o.4, a, lda, b, ldb) }
}
fn potri<T: Send + Sync + Into<f64>>(o: &Ops<T>, (range, cast): ((f64, f64), fn(f64) -> T), uplo: Uplo, n: usize, a: &mut [T], lda: usize) -> Result<(), usize>
where T: Copy + PartialOrd + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let zero = o.4 - o.4; check("A", a.len(), lda, n, n);
    // A factor may have negative diagonals, as the R of a QR factorization does. Only zero and non-finite ones fail.
    if let Some(j) = (0..n).find(|&j| { let d = a[j + j * lda]; d == zero || d - d != zero }) { return Err(j) } else if n == 0 { return Ok(()) }
    // A^-1 = W^T W with W = L^-1. Zero the upper triangle initially. The
    // top-level cross product can reuse its upper right on a block boundary.
    let (mut w, t, l) = (vec![zero; n * n], crate::pool::threads(), uplo == Uplo::Lower);
    let cutoff = inverse_cutoff(n);
    if invert(o, range, l, n, a, lda, &mut w) { invert_wide(o, cast, l, n, a, lda, &mut w); }
    // Up to 2048 both precisions keep W zero above its diagonal. The
    // large parallel cross product can reuse that space beyond this range.
    let gram = (t == 1 && n >= 256 || cutoff != 0 && n <= 2048) && (o.7)(l, n, &w, a, lda);
    if (!gram && cutoff == 0) || !product(o, uplo, n, &w, a, lda, cast, gram) {
        lauum(o, l, n, &w, n, a, lda);
    }
    Ok(())
}
/// The size up to which workers invert diagonal blocks on their own, 0 with one worker or a small matrix.
fn inverse_cutoff(n: usize) -> usize {
    if crate::pool::threads() > 1 && n >= 256 { ((n / 4).clamp(64, 256) / 16 * 16).max(64) } else { 0 }
}
/// [`trtri`] of the whole matrix into the zeroed tight `w`, on all workers. True: a number left the range and `w` is unfinished.
fn invert<T: Send + Sync + Into<f64>>(o: &Ops<T>, range: (f64, f64), l: bool, n: usize, a: &[T], lda: usize, w: &mut [T]) -> bool
where T: Copy + PartialOrd + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    // Independent small diagonal subtrees do too little work to launch a parallel GEMM.
    // Split W by whole columns so workers can invert these subtrees concurrently.
    let (cutoff, risk) = (inverse_cutoff(n), AtomicBool::new(false));
    if cutoff != 0 {
        let (mut stack, mut jobs, mut j, mut rest) = (vec![n], Vec::new(), 0, &mut w[..]);
        while let Some(d) = stack.pop() {
            if d > cutoff {
                let b = d / 2 / 16 * 16;
                stack.extend([d-b, b]);
            } else {
                let (cols, tail) = rest.split_at_mut(d * n);
                jobs.push((d, &a[j + j * lda..], &mut cols[j..]));
                rest = tail;
                j += d;
            }
        }
        let queue = std::sync::Mutex::new(jobs);
        crate::pool::run(crate::pool::threads(), &|| while !risk.load(Relaxed) {
            let Some((d, x, y)) = queue.lock().unwrap().pop() else { break };
            if trtri(o, range, l, d, x, lda, y, n, 0) { risk.store(true, Relaxed); }
        });
    }
    risk.load(Relaxed) || trtri(o, range, l, n, a, lda, w, n, cutoff)
}
/// `w <- L^-1` when a number leaves the range of [`trtri`]: unusual units, or an inverse that decays to nothing.
/// Divide the rows of L by powers of two that bring its diagonal into [1, 2), and invert that in f64 without the guard.
/// The columns of the inverse change by the same powers, and its diagonal is at least 1/2. A product loses at most
/// what lies below 2^-1022. While no entry of the two matrices exceeds 2^30, as for Cholesky factors in general, the
/// later products cannot enlarge that to anything near a rounding error of the diagonal entries of A^-1 in the same row
/// and column. The units can still lift a lost entry back into the range of f64 (f32 is too narrow for that). Sum the
/// entries that may be lost exactly, unless they are so many that the inverse simply decays. Without the bound, or
/// without the memory, sum every entry exactly in the units of L.
fn invert_wide<T: Send + Sync + Into<f64>>(o: &Ops<T>, cast: fn(f64) -> T, l: bool, n: usize, a: &[T], lda: usize, w: &mut [T])
where T: Copy + PartialOrd + Div<Output = T> {
    let tame = |xs: &[f64]| xs.iter().fold(true, |ok, x| ok & (x.abs() <= (1u64 << 30) as f64));
    let tiny = |x: f64| x.abs() < f64::from_bits(123 << 52); // 2^-900: digits are missing only further down
    let (id, mut v, mut risk, mut lost) = (at(l, lda), Vec::new(), vec![true; n], 0);
    if crate::room::<f64>(2*n*n) {
        // 2^-e for a diagonal entry in [2^e, 2^(e+1)). Both ends of the range stay normal.
        let power: Vec<f64> = (0..n).map(|i| f64::from_bits((2046 - (a[i+i*lda].into().to_bits() >> 52 & 2047).clamp(1, 2045)) << 52)).collect();
        // The smallest nonzero entry in each column of L, after the division.
        let (mut s, mut least) = (vec![0f64; n*n], vec![f64::INFINITY; n]);
        for (j, col) in s.chunks_mut(n).enumerate() {
            for i in if l { j..n } else { 0..j+1 } {
                let (x, row, k) = if l { (a[i+j*lda].into(), i, j) } else { (a[i+j*lda].into(), j, i) };
                col[i] = x * power[row];
                if x != 0. { least[k] = least[k].min(col[i].abs()); }
            }
        }
        v = vec![0f64; n*n];
        if tame(&s) && !invert(&F64, (0., 0.), l, n, &s, n, &mut v)
            && v.chunks(n).enumerate().all(|(j, col)| tame(&col[j..])) {
            for (j, (to, from)) in w.chunks_mut(n).zip(v.chunks(n)).enumerate() {
                let from = &from[j..];
                for (x, y) in to[j..].iter_mut().zip(from) { *x = cast(y * power[j]); }
                risk[j] = std::mem::size_of::<T>() == 8 && from.iter().zip(&least[j..]).any(|(&y, m)| y != 0. && tiny(y * m));
                if risk[j] { lost += from.iter().filter(|&&y| tiny(y)).count(); }
            }
            if lost == 0 || lost > n.max(256) { return }
        } else { v.clear(); }
    }
    let columns = std::sync::Mutex::new(w.chunks_mut(n).enumerate());
    crate::pool::run(crate::pool::threads(), &|| loop {
        let Some((j, col)) = columns.lock().unwrap().next() else { break };
        if v.is_empty() { col[j] = o.4 / a[id(j,j)]; }
        for i in j+1..n {
            if v.is_empty() || risk[j] && tiny(v[i+j*n]) {
                col[i] = cast(inverse_dot((j..i).map(|k| (a[id(i,k)], col[k])), a[id(i,i)]));
            }
        }
    });
}
// Only columns i..i+PRODUCT_NB access the diagonal block starting at row i.
pub(crate) const PRODUCT_NB: usize = 256;
/// One row block of W^T W at a time (column block for Upper). Earlier rows of the current
/// block are zero. A single GEMM covers all preceding columns, avoiding repeated small updates.
fn product<T>(o: &Ops<T>, uplo: Uplo, n: usize, w: &[T], c: &mut [T], ldc: usize, cast: fn(f64) -> T, gram: bool) -> bool
where T: Copy + Send + Sync + Into<f64> + Sub<Output = T> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let (one, zero, l) = (o.4, o.4 - o.4, uplo == Uplo::Lower);
    let (eps, tiny, max) = if std::mem::size_of::<T>() == 8 { (f64::EPSILON, f64::MIN_POSITIVE, f64::MAX) }
        else { (f32::EPSILON as f64, f32::MIN_POSITIVE as f64, f32::MAX as f64) };
    let (mut norm, corrections) = (vec![0.; n], AtomicUsize::new(0));
    const NB: usize = PRODUCT_NB;
    for i in (0..n).step_by(NB) {
        let (r, b, z) = (n-i, NB.min(n-i), &w[i+i*n..]);
        if !gram { (o.1)(ColMajor, uplo, Trans, b, r, one, z, n, zero, &mut c[i+i*ldc..], ldc); }
        for j in i..i+b {
            // Small squares lost in a longer dot can conceal overflow. Keep the original
            // grouping near either end of the range or for nonfinite norms.
            let diagonal = c[j+j*ldc].into();
            if !(diagonal > n as f64 * tiny && diagonal < max * 0.5) { return false }
            norm[j] = diagonal.sqrt();
        }
        if !gram && i > 0 && l {
            (o.2)(ColMajor, Trans, NoTrans, b, i, r, one, z, n, &w[i..], n, zero, &mut c[i..], ldc);
        } else if !gram && i > 0 {
            (o.2)(ColMajor, Trans, NoTrans, i, b, r, one, &w[i..], n, z, n, zero, &mut c[i*ldc..], ldc);
        }
        // Regrouping can lose a small term before huge opposite products cancel. Recompute
        // dots at or below n·eps times the column norms plus n times the smallest normal value.
        // For zero-rich matrices bound this extra work to O(n²), then use the original grouping.
        let first = if l { 0 } else { i };
        let queue = std::sync::Mutex::new(c[first*ldc..].chunks_mut(8*ldc).take((i+b-first).div_ceil(8)).enumerate());
        crate::pool::run(crate::pool::threads(), &|| while corrections.load(Relaxed) <= n {
            let Some((q, cols)) = queue.lock().unwrap().next() else { break };
            let start = first+q*8;
            for (j, col) in (start..i+b).zip(cols.chunks_mut(ldc)) {
                let rows = if l { i.max(j+1)..i+b } else { 0..j };
                let limit = (n as f64 * eps) * norm[j];
                for (p, x) in rows.clone().zip(&mut col[rows]) {
                    if (*x).into().abs() > limit * norm[p] + n as f64 * tiny { continue }
                    if corrections.fetch_add(1, Relaxed) >= n { return }
                    *x = cast(-inverse_dot((p.max(j)..n).map(|k| (w[k+p*n], w[k+j*n])), one));
                }
            }
        });
        if corrections.load(Relaxed) > n { return false }
    }
    true
}
/// The `l` triangle of `C <- W^T W`, `W = [X 0; Y Z]` lower in owned zero-padded scratch: C11 = X^T X + Y^T Y,
/// C21 = Z^T Y (upper: C12 = Y^T Z), C22 = Z^T Z. Split reductions change the rounding order.
fn lauum<T: Copy + Sub<Output = T>>(o: &Ops<T>, l: bool, n: usize, w: &[T], ldw: usize, c: &mut [T], ldc: usize) {
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let (one, zero, uplo) = (o.4, o.4 - o.4, if l { Uplo::Lower } else { Uplo::Upper });
    if n <= 64 { return (o.1)(ColMajor, uplo, Trans, n, n, one, w, ldw, zero, c, ldc) }
    let (n1, n2) = (n / 2 / 16 * 16, n - n / 2 / 16 * 16);
    lauum(o, l, n1, w, ldw, c, ldc);
    (o.1)(ColMajor, uplo, Trans, n1, n2, one, &w[n1..], ldw, one, c, ldc);
    trmm(o, l, n2, n1, &w[n1 + n1 * ldw..], ldw, &w[n1..], ldw, &mut c[if l { n1 } else { n1 * ldc }..], ldc);
    lauum(o, l, n2, &w[n1 + n1 * ldw..], ldw, &mut c[n1 + n1 * ldc..], ldc);
}
/// `C <- Z^T Y` (`m x k`; `!l`: `C <- Y^T Z`, `k x m`), `Z` `m x m` lower zero-padded: split Z, GEMM the rectangle.
#[allow(clippy::too_many_arguments)]
fn trmm<T: Copy + Sub<Output = T>>(o: &Ops<T>, l: bool, m: usize, k: usize, z: &[T], ldz: usize, y: &[T], ldy: usize,
                                   c: &mut [T], ldc: usize) {
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let (one, zero) = (o.4, o.4 - o.4);
    let g = |m: usize, kk: usize, z: &[T], y: &[T], beta: T, c: &mut [T]| if l {
        (o.2)(ColMajor, Trans, NoTrans, m, k, kk, one, z, ldz, y, ldy, beta, c, ldc)
    } else { (o.2)(ColMajor, Trans, NoTrans, k, m, kk, one, y, ldy, z, ldz, beta, c, ldc) };
    if m <= 128 { return g(m, m, z, y, zero, c) }
    let (m1, m2) = (m / 2 / 16 * 16, m - m / 2 / 16 * 16);
    trmm(o, l, m1, k, z, ldz, y, ldy, c, ldc); // Z11^T Y1, then + Z21^T Y2
    g(m1, m2, &z[m1..], &y[m1..], one, c);
    trmm(o, l, m2, k, &z[m1 + m1 * ldz..], ldz, &y[m1..], ldy, &mut c[if l { m1 } else { m1 * ldc }..], ldc);
}
/// `W <- L^-1` out of place. True, with W unfinished, as soon as an entry lies outside `small..=large`: the largest
/// products could overflow and small ones lose digits that count. `small` 0 switches this guard off.
fn trtri<T: Send + Sync + Into<f64>>(o: &Ops<T>, (small, large): (f64, f64), l: bool, n: usize,
            a: &[T], lda: usize, w: &mut [T], ldw: usize, cutoff: usize) -> bool
where T: Copy + PartialOrd + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> {
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let (one, zero, id) = (o.4, o.4 - o.4, at(l, lda));
    // Reserve room for two-factor products at the low end and two matrix products at the high end.
    let wide = |x: T| { let x = x.into().abs(); (x != 0.) & ((x < small) | !(x <= large)) };
    let wide_slice = |xs: &[T]| small != 0. && xs.iter().fold(false, |risk, &x| risk | wide(x));
    // A precomputed diagonal has already reported its extremes.
    if n <= cutoff { return false }
    if n <= 32 {
        if (0..n).any(|j| wide_slice(if l { &a[j*lda+j..][..n-j] } else { &a[j*lda..][..j+1] })) { return true }
        for j in 0..n {
            w[j + j * ldw] = one / a[id(j, j)];
            for i in j + 1..n {
                let d = one / a[id(i,i)];
                w[i + j * ldw] = (j..i).fold(zero, |s, k| s - crate::lu::scaled_product(a[id(i,k)], w[k+j*ldw], d));
            }
            if wide_slice(&w[j*ldw+j..][..n-j]) { return true }
        }
        return false
    }
    let (n1, n2) = (n / 2 / 16 * 16, n - n / 2 / 16 * 16);
    if trtri(o, (small, large), l, n1, a, lda, w, ldw, cutoff)
        || trtri(o, (small, large), l, n2, &a[n1+n1*lda..], lda, &mut w[n1+n1*ldw..], ldw, cutoff) { return true }
    let (off, rows, cols) = if l { (n1, n2, n1) } else { (n1 * lda, n1, n2) };
    let wide_rect = |x: &[T], r: usize, c: usize, ld: usize| {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
        let test = |j| wide_slice(&x[j*ld..][..r]);
        if cutoff == 0 || small == 0. || r*c < 1<<18 { return (0..c).any(test); }
        let (next, risk) = (AtomicUsize::new(0), AtomicBool::new(false));
        crate::pool::run(crate::pool::threads(), &|| while !risk.load(Relaxed) {
            let j = next.fetch_add(8, Relaxed);
            if j >= c { break }
            if (j..c.min(j+8)).any(test) { risk.store(true, Relaxed); }
        });
        risk.load(Relaxed)
    };
    let wide_cross = |w: &[T]| n < ldw && wide_rect(&w[n1..], n2, n1, ldw);
    if wide_rect(&a[off..], rows, cols, lda) { return true }
    if n1 > 128 && crate::avx2_fma() {
        (o.6)(l, n1, n2, &a[off..], lda, w, ldw);
        return wide_cross(w)
    }
    // Small blocks and the portable backend use ordinary rectangular GEMM.
    let (mut t, ta) = (vec![zero; n2 * n1], if l { NoTrans } else { Trans });
    (o.2)(ColMajor, ta, NoTrans, n2, n1, n1, one, &a[off..], lda, w, ldw, zero, &mut t, n2);
    let (w0,w1) = w.split_at_mut(n1*ldw);
    (o.2)(ColMajor, NoTrans, NoTrans, n2, n1, n2, zero-one, &w1[n1..], ldw, &t, n2, zero, &mut w0[n1..], ldw);
    wide_cross(w)
}

/// For extreme scales, accumulate the dot exactly before dividing. Write |x| = m * 2^(e-1074),
/// with a 53-bit integer m even for subnormals (no hidden bit then). A product spans at most
/// three radix-2^64 digits. Even a rectangular f32/f64 dot plus its seed has at most 2^61 terms.
/// Each contributes <2^65 to a digit, so i128 and 67 digits cover 4196 product bits plus carries.
#[cold]
pub(crate) fn inverse_dot<T: Into<f64>>(terms: impl Iterator<Item = (T, T)>, diagonal: T) -> f64 {
    let parts = |x: f64| {
        let (b, h) = (x.abs().to_bits(), 1u64 << 52);
        (((b % h) + if b >= h { h } else { 0 }) as u128, (b >> 52).saturating_sub(1) as usize)
    };
    let (mut a, mut special) = ([0i128; 67], 0.);
    for (x, y) in terms {
        let (x, y) = (x.into(), y.into());
        if !x.is_finite() || !y.is_finite() { special -= x*y; continue }
        if x == 0. || y == 0. { continue }
        let ((u, i), (v, j)) = (parts(x), parts(y));
        let (p, k, shift) = (u*v, (i+j+1)/64, (i+j+1)%64);
        let (lo, hi) = (((p as u64) as u128) << shift, (p >> 64) << shift);
        let sign = if (x < 0.) == (y < 0.) { 1 } else { -1 };
        a[k] += sign * (lo as u64 as i128);
        a[k+1] += sign * ((lo >> 64) as i128 + hi as u64 as i128);
        a[k+2] += sign * (hi >> 64) as i128;
    }
    if special != 0. { return special / diagonal.into() }
    // The accumulator holds twice the numerator (one guard bit). Normalize the magnitude,
    // divide all digits, and keep the remainder in the sticky bit for nearest-even rounding.
    for k in 0..66 { a[k+1] += a[k] >> 64; a[k] = a[k] as u64 as i128; }
    let negative = a[66] < 0;
    if negative {
        let mut carry = 0;
        for v in &mut a { carry -= *v; *v = carry as u64 as i128; carry >>= 64; }
    }
    let diagonal = diagonal.into();
    let ((d, e), mut rem) = (parts(diagonal), 0u128);
    for v in a.iter_mut().rev() {
        let x = (rem << 64) | *v as u128;
        (*v, rem) = ((x/d) as i128, x%d);
    }
    let bits = a.iter().rposition(|&x| x != 0).map_or(0, |k| 64*k + 128 - a[k].leading_zeros() as usize);
    let (precision, floor) = if std::mem::size_of::<T>() == 8 { (53, e) } else { (24, e+925) };
    let s = floor.max(bits.saturating_sub(precision+1)); // f64/f32 least units are 2^-1074 and 2^-149
    let (k, b) = (s/64, s%64);
    let x = (a[k+1] as u128) << 64 | a[k] as u128;
    let sticky = rem != 0 || x % (1 << b) != 0 || a[..k].iter().any(|&v| v != 0);
    let q = x >> b;
    let rounded = (q >> 1) + u128::from(q & 1 != 0 && (sticky || q & 2 != 0));
    let power = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
    let exp = (s-e) as i32 - 1074;
    let y = rounded as f64 * power(exp.clamp(-1022, 1024)) * power((exp+1022).min(0));
    if negative == (diagonal > 0.) { y } else { -y }
}

#[test]
fn inverse_preserves_small_entry() {
    let mut a = [1e150,1e-200,17.,1e-150];
    potri_f64(Uplo::Lower,2,&mut a,2).unwrap();
    assert_eq!(a[2],17.);
    assert!((a[1]/-1e-50-1.).abs() < 1e-14);
    let h = 2f64.powi(650);
    assert_eq!(inverse_dot([(h,1.),(h,-1.)].into_iter(), 2f64.powi(-400)), 0.);
}

#[test]
fn infinite_entries_keep_the_sign_of_the_diagonal() {
    // The inverse of [1 0; h d] is [1 0; -h/d 1/d], so the entry beside the diagonal is -h/d^2 for either sign of d.
    for (h, d) in [(f64::INFINITY, 1.), (f64::INFINITY, -1.), (f64::NEG_INFINITY, 1.), (f64::NEG_INFINITY, -1.)] {
        for (uplo, at) in [(Uplo::Lower, 1), (Uplo::Upper, 2)] {
            let mut a = [1., 0., 0., d];
            a[at] = h;
            potri_f64(uplo, 2, &mut a, 2).unwrap();
            assert_eq!((a[0], a[at], a[3]), (f64::INFINITY, -h, 1.), "{h} {d}");
        }
    }
}

#[test]
fn inverse_cancels_before_dividing() {
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let (n, id, mut a) = (33, at(uplo == Uplo::Lower, 36), vec![0.; 32*36+33]);
        for i in 0..n { a[id(i,i)] = 1. }
        let (h, t) = (2f64.powi(650), 2f64.powi(350));
        (a[id(1,0)], a[id(1,1)], a[id(16,0)], a[id(16,1)], a[id(16,16)]) = (h, h, h, h, 2f64.powi(-400));
        (a[id(17,2)], a[id(18,2)], a[id(19,2)], a[id(19,17)], a[id(19,18)]) = (-1., -1., 1., t, -t);
        potri_f64(uplo, n, &mut a, 36).unwrap();
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!((a[id(16,16)], a[id(16,0)], a[id(19,2)]), (2f64.powi(800), 0., -1.));
    }
}

#[test]
fn product_cancels_across_panels() {
    // L = I − N + N² with N³ = 0. The final row of W = I+N is all ones.
    // The (1,0) inverse dot is 1 + H − H + 1 and all other columns share the last row.
    for uplo in [Uplo::Upper, Uplo::Lower] {
        let (n, id, h) = (512, at(uplo == Uplo::Lower, 512), 2f64.powi(350));
        let mut a = vec![0.; n*n];
        for i in 0..n { a[id(i,i)] = 1. }
        for (i, v) in [(2, 1.), (128, h), (129, -h)] { a[id(i,0)] = -v; a[id(i,1)] = -1.; }
        for j in 2..n-1 { a[id(n-1,j)] = -1.; }
        a[id(n-1,1)] = 2.;
        potri_f64(uplo, n, &mut a, n).unwrap();
        assert_eq!(a[id(1,0)], 2.);
    }
}

#[test]
fn inverse_rounds_once_and_preserves_panels() {
    crate::pool::run(1, &|| for u in [Uplo::Upper, Uplo::Lower] {
        let id = at(u == Uplo::Lower, 4);
        let mut a = [0.; 16];
        for i in 0..4 { a[id(i,i)] = 1.; }
        (a[id(1,0)], a[id(2,0)]) = (-1., -1.);
        (a[id(3,0)], a[id(3,1)], a[id(3,2)]) = (2f64.powi(970), -2f64.powi(918), f64::MAX);
        potri_f64(u, 4, &mut a, 4).unwrap();
        assert_eq!(a[id(3,0)], -f64::MAX);
        let (n, id, h) = (384, at(u == Uplo::Lower, 384), 2f64.powi(60));
        let mut a = vec![0.; n*n];
        for i in 0..n { a[id(i,i)] = 1.; }
        for (k,x) in [(159,h), (160,-h), (161,1.)] { a[id(k,96)] = -1.; a[id(192,k)] = x; }
        potri_f64(u, n, &mut a, n).unwrap();
        assert_eq!(a[id(192,96)], -1.);
    });
}

#[test]
fn product_counts_absolute_underflow() {
    for u in [Uplo::Upper, Uplo::Lower] {
        let (n, id) = (512, at(u == Uplo::Lower, 512));
        let mut a = vec![0.; n*n];
        for i in 0..n { a[id(i,i)] = 1.; }
        (a[0], a[id(1,1)]) = (2f64.powi(537), 2f64.powi(537));
        for (i,x) in [(2,1.), (64,0.5), (65,1.), (66,0.5)] { a[id(i,0)] = -1.; a[id(i,1)] = -x; }
        for j in 2..n-1 { a[id(n-1,j)] = -1.; }
        (a[id(n-1,0)], a[id(n-1,1)]) = (3.875, 2.875);
        potri_f64(u, n, &mut a, n).unwrap();
        assert_eq!(a[id(1,0)].to_bits(), 3);
    }
}

#[test]
fn signed_zero_in_serial_diagonal_panel() {
    crate::pool::run(1, &|| {
        const N: usize = 576;
        let mut a = vec![0.0f64; N*N];
        for i in 0..N { a[i*(N+1)] = 1.; }
        let at = 192*N+193;
        a[at] = -0.;
        let mut b: Vec<_> = a.iter().map(|&x| x as f32).collect();
        potrf_f64(Uplo::Lower, N, &mut a, N).unwrap();
        potrf_f32(Uplo::Lower, N, &mut b, N).unwrap();
        assert_eq!(a[at].to_bits(), (-0f64).to_bits());
        assert_eq!(b[at].to_bits(), (-0f32).to_bits());
    });
}

#[test]
fn tiny_gram_diagonal_keeps_lauum_grouping() {
    // The first inverse column is w * [1, 1.5, 0, ..., 1, ..., 0.125] with
    // w=2^-75. A continuous f32 dot rounds to 2 min-subnormals instead of 1.
    crate::pool::run(1, &|| {
        for uplo in [Uplo::Upper,Uplo::Lower] {
            let (n, ld) = (256,259);
            let ij = at(uplo == Uplo::Lower, ld);
            let mut a = vec![0f32; ld*(n-1)+n];
            for i in 0..n { a[ij(i,i)] = 1.; }
            for i in 1..n-1 { a[ij(n-1,i)] = -1.; }
            a[0] = 2f32.powi(75);
            a[ij(1,0)] = -1.5;
            a[ij(128,0)] = -1.;
            a[ij(n-1,0)] = 2.375;
            potri_f32(uplo,n,&mut a,ld).unwrap();
            assert_eq!(a[0].to_bits(), 1);
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[test]
fn single_worker_cholesky_preserves_panel_cancellation() {
    if !crate::avx2_fma() { return }
    crate::pool::run(1, &|| {
        // A cut before the second term loses the unit value in the second partial.
        // Exercise both the diagonal and rectangular updates in minimally backed storage.
        // The first three cases hit the in-panel right solve. Its 96-term dot
        // splits at 64, while the 48-term dot starting at 96 stays continuous.
        for (j, cut) in [(96,63), (96,64), (144,120), (384,192), (576,288), (576,384)] {
            let n = if j < 192 { 384 } else { j+384 };
            let (ld, h) = (n+3, 2f64.powi(55));
            for row in if j < 192 { [192, n-1] } else { [j+1, j+193] } {
                let mut a = vec![f64::NAN; (n-1)*ld+n];
                for q in 0..n {
                    a[q*ld+q] = 1.;
                    a[q*ld+q+1..q*ld+n].fill(0.);
                }
                a[j*ld+j] = 4.;
                a[row*ld+row] = 4.*h*h;
                for (p, v) in [(cut-1,h),(cut,-h),(cut+1,1.)] {
                    a[p*ld+j] = 1.;
                    a[p*ld+row] = v;
                }
                let mut fallback = a.clone();
                potrf_f64(Uplo::Lower,n,&mut a,ld).unwrap();
                assert_eq!(a[j*ld+row], if cut == 64 || cut == 288 { 0. } else { -1. });
                HIST.with(|s| {
                    let held = s.borrow_mut();
                    assert_eq!(held.1,(n,a.as_ptr() as usize,ld,n-192));
                    potrf_f64(Uplo::Lower,n,&mut fallback,ld).unwrap();
                });
                assert!(a.iter().zip(&fallback).all(|(x,y)| x.to_bits() == y.to_bits()));
                for (q,col) in a.chunks(ld).enumerate() {
                    assert!(col[..q].iter().chain(&col[n..]).all(|x| x.is_nan()));
                }
            }
        }
    });
}

/// A lower factor with a diagonal in [1, 2), stored for `uplo`.
#[cfg(test)]
fn sample_factor(uplo: Uplo, n: usize) -> Vec<f64> {
    let (id, mut a, mut s) = (at(uplo == Uplo::Lower, n), vec![0f64; n*n], 1u64);
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 11) as f64 / 2f64.powi(53) };
    for j in 0..n { for i in j..n { a[id(i,j)] = if i == j { 1. + next() } else { (next() - 0.5) / 4. }; } }
    a
}

#[test]
fn inverse_does_not_depend_on_units() {
    // Rows of L times powers of two: A^-1 changes by the same powers, and in f64 by nothing else.
    for uplo in [Uplo::Lower, Uplo::Upper] {
        for n in [5, 33, 130, 300] {
            let (id, plain) = (at(uplo == Uplo::Lower, n), sample_factor(uplo, n));
            let mut expected = plain.clone();
            potri_f64(uplo, n, &mut expected, n).unwrap();
            let (small, large, mixed) = (|_: usize| -9i32, |_: usize| 9i32, |i: usize| (i * 7 % 17) as i32 - 8);
            for unit in [&small as &dyn Fn(usize) -> i32, &large, &mixed] {
                let mut a = plain.clone();
                for j in 0..n { for i in j..n { a[id(i,j)] *= 2f64.powi(50 * unit(i)); } }
                potri_f64(uplo, n, &mut a, n).unwrap();
                let mut b: Vec<f32> = plain.iter().map(|&x| x as f32).collect();
                for j in 0..n { for i in j..n { b[id(i,j)] *= 2f32.powi(5 * unit(i)); } }
                potri_f32(uplo, n, &mut b, n).unwrap();
                for j in 0..n { for i in j..n {
                    assert_eq!(a[id(i,j)] * 2f64.powi(50 * (unit(i) + unit(j))), expected[id(i,j)]);
                    let x = b[id(i,j)] as f64 * 2f64.powi(5 * (unit(i) + unit(j)));
                    let scale = (expected[id(i,i)] * expected[id(j,j)]).sqrt();
                    assert!((x - expected[id(i,j)]).abs() < 1e-5 * scale, "{} {} {}", n, i, j);
                } }
            }
        }
    }
}

#[test]
fn units_lift_a_small_entry_back_into_range() {
    // After the division by the diagonal, entry (2,0) of the 3 by 3 inverse is 2^-1081. In the units of A^-1 it is 2^-181.
    for uplo in [Uplo::Lower, Uplo::Upper] {
        for (n, i, j) in [(3, 1, 2), (40, 17, 35), (300, 150, 299)] {
            let (id, mut a) = (at(uplo == Uplo::Lower, n), vec![0f64; n*n]);
            for k in 0..n { a[id(k,k)] = 1.; }
            (a[0], a[id(i,0)], a[id(j,i)], a[id(j,j)]) = (2f64.powi(-500), 2f64.powi(-1021), 2f64.powi(-460), 2f64.powi(-400));
            potri_f64(uplo, n, &mut a, n).unwrap();
            assert_eq!(a[id(j,0)], 2f64.powi(-181));
        }
    }
}

#[test]
fn decaying_inverse_keeps_its_small_entries() {
    // The inverse of tridiag(-1, 4, -1) is u(j) u(n-1-i) / u(n) for i >= j, with u the pivots' running product.
    let n = 700;
    let (mut ln, mut d) = (vec![0f64; n+1], 4f64);
    for k in 1..n+1 { ln[k] = ln[k-1] + d.ln(); d = 4. - 1./d; }
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let id = at(uplo == Uplo::Lower, n);
        let mut a = vec![0f64; n*n];
        for i in 0..n { a[id(i,i)] = 4.; if i > 0 { a[id(i,i-1)] = -1.; } }
        let mut b: Vec<f32> = a.iter().map(|&x| x as f32).collect();
        potrf_f64(uplo, n, &mut a, n).unwrap(); potri_f64(uplo, n, &mut a, n).unwrap();
        potrf_f32(uplo, n, &mut b, n).unwrap(); potri_f32(uplo, n, &mut b, n).unwrap();
        for j in 0..n { for i in j..n {
            let x = (ln[j] + ln[n-1-i] - ln[n]).exp();
            assert!((a[id(i,j)] - x).abs() <= 1e-10*x + 1e-290, "{} {}: {:e} {:e}", i, j, a[id(i,j)], x);
            assert!((b[id(i,j)] as f64 - x).abs() <= 1e-4*x + 1e-30, "{} {}: {:e} {:e}", i, j, b[id(i,j)], x);
        } }
    }
}

#[test]
fn unusual_numbers_do_not_switch_to_exact_sums() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static CASTS: AtomicUsize = AtomicUsize::new(0);
    // Fast products cast every entry of the triangle once, and then each exact sum. Exact sums alone cast all but the diagonal.
    fn cast(x: f64) -> f64 { CASTS.fetch_add(1, Relaxed); x }
    let n = 300;
    let plain = |i: usize, j: usize| if i == j { 600. } else { (i*31 + j*17) as f64 % 7. / 7. - 0.4 };
    let decays = |i: usize, j: usize| (((i-j) * (i-j)) as f64 / -8.).exp() + if i == j { 0.01 } else { 0. };
    for f in [&decays as &dyn Fn(usize, usize) -> f64, &|i, j| 1e-190 * plain(i, j)] {
        let (mut a, mut w) = (vec![0f64; n*n], vec![0f64; n*n]);
        for j in 0..n { for i in j..n { a[i+j*n] = f(i, j); } }
        potrf_f64(Uplo::Lower, n, &mut a, n).unwrap();
        CASTS.store(0, Relaxed);
        invert_wide(&F64, cast, true, n, &a, n, &mut w);
        let casts = CASTS.load(Relaxed);
        assert!((n*(n+1)/2..=n*(n+1)/2 + n).contains(&casts), "{}", casts);
    }
}

/// A matrix that stops being positive definite at one column: the factor of everything before its tile is complete, and
/// nothing behind it has changed, whatever the workers were doing. This asks the tiled method itself: while another test holds
/// its cache, `potrf_f64` takes another method, with other blocks.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_failed_factorization_leaves_whole_columns() {
    if !crate::avx2_fma() { return }
    let factor = |uplo, a: &mut [f64]| loop {
        if let Some(done) = potrf_tiled_f64(uplo, 600, a, 603) { return done }
        std::thread::yield_now();
    };
    let (n, ld) = (600, 603);
    let good: Vec<f64> = (0..ld * n).map(|q| { let (i, j) = (q % ld, q / ld); if i == j { 700. } else { ((i * j + i + j) % 7) as f64 / 7. } }).collect();
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let place = |i: usize, j: usize| if uplo == Uplo::Lower { i + j * ld } else { j + i * ld };
        let mut whole = good.clone();
        factor(uplo, &mut whole).unwrap();
        for bad in [0, 5, 48, 311, 335, 599] { for _ in 0..8 {
            let mut a = good.clone();
            a[bad * (ld + 1)] = -1.;
            let given = a.clone();
            assert_eq!(factor(uplo, &mut a), Err(bad));
            let first = bad / 48 * 48;
            for j in 0..n { for i in j..n {
                let at = place(i, j);
                if j < first || i < bad { assert!((a[at] - whole[at]).abs() < 1e-11, "{uplo:?} {bad}: ({i}, {j})") }
                else if j > bad || i >= first + 48 { assert!(a[at] == given[at], "{uplo:?} {bad}: ({i}, {j}) has changed") }
            } }
        } }
    }
}
