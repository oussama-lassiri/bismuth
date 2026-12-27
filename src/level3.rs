//! Level-3 BLAS: TRSM by recursive halving. Solve one half of the triangle, update the other half's
//! right-hand sides with one GEMM, solve the other half; leaves (d <= 8) solve in place by substitution.

use crate::{Layout, Transpose};
use std::{cell::RefCell, ops::{Add, Div, Mul, Sub}};
use Transpose::{NoTrans, Trans};

/// Whether `op(A)` multiplies `B` from the left or the right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side { Left, Right }
/// Which triangle of `A` is stored (and the only one read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Uplo { Upper, Lower }
/// Whether `A` has an implicit unit diagonal (`Unit`: the diagonal is never read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Diag { NonUnit, Unit }

type Gemm<T> = fn(Layout, Transpose, Transpose, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);
type Tile<T> = unsafe fn(usize, *const T, usize, *const T, usize, *mut T, usize, T, T);
type Direct<T> = (usize, Tile<T>, Tile<T>, Leaf<T>);
/// Direct left solve at d = 8 or d = MR: (forward, unit, staged op(A) as in `rec`, B, ldb, o) -> columns solved (0 = none).
type Leaf<T> = fn(bool, bool, &[[T; 16]; 16], &mut [T], usize, usize) -> usize;
thread_local! {
    static S64: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static S32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}
pub(crate) fn trim_local() -> usize {
    let mut b = 0;
    let _ = S64.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 8; *g = Vec::new(); });
    let _ = S32.try_with(|c| if let Ok(mut g) = c.try_borrow_mut() { b += g.capacity() * 4; *g = Vec::new(); });
    b
}

/// Double-precision TRSM with CBLAS semantics. `B` is `m x n`; it becomes `alpha * op(A)^-1 * B`
/// (`Side::Left`, `A` is `m x m`) or `alpha * B * op(A)^-1` (`Side::Right`, `A` is `n x n`).
/// Only the `uplo` triangle of `A` is read, and with `Diag::Unit` not its diagonal either.
/// `alpha == 0` sets `B` to zero without reading `A` or `B`.
///
/// # Panics
/// On a leading dimension smaller than the stored row (or column) length; for non-empty `B`, on a slice shorter
/// than the minimal BLAS length, even when `alpha == 0` (the storage contract of [`crate::gemm_f64`]).
#[allow(clippy::too_many_arguments)]
/// Splitting right-hand sides across threads can change GEMM summation order and last-bit rounding.
pub fn trsm_f64(layout: Layout, side: Side, uplo: Uplo, transa: Transpose, diag: Diag, m: usize, n: usize,
                alpha: f64, a: &[f64], lda: usize, b: &mut [f64], ldb: usize) {
    let _timer = crate::monitor::enter("trsm_f64");
    trsm_width_f64(layout, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_width_f64(layout: Layout, side: Side, uplo: Uplo, transa: Transpose, diag: Diag, m: usize, n: usize,
                alpha: f64, a: &[f64], lda: usize, b: &mut [f64], ldb: usize, width: Option<usize>) {
    #[cfg(target_arch = "x86_64")]
    let (leaf, direct): (Option<Leaf<f64>>, Option<Direct<f64>>) =
        (Some(leaf8_f64), crate::avx2_fma().then_some((8, crate::ukr::bismuth_ukr_f64_8x4_direct::<false>, crate::ukr::bismuth_ukr_f64_8x6_direct, leaf8_f64)));
    #[cfg(not(target_arch = "x86_64"))]
    let (leaf, direct) = (None, None);
    crate::pool::with_scratch(&S64, |s| trsm(crate::gemm_f64, s, (layout, side, uplo, transa, diag), m, n, alpha, 1.0, leaf, direct, a, lda, b, ldb, width))
}

/// Single-precision TRSM. Same contract as [`trsm_f64`].
#[allow(clippy::too_many_arguments)]
pub fn trsm_f32(layout: Layout, side: Side, uplo: Uplo, transa: Transpose, diag: Diag, m: usize, n: usize,
                alpha: f32, a: &[f32], lda: usize, b: &mut [f32], ldb: usize) {
    let _timer = crate::monitor::enter("trsm_f32");
    trsm_width_f32(layout, side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_width_f32(layout: Layout, side: Side, uplo: Uplo, transa: Transpose, diag: Diag, m: usize, n: usize,
                alpha: f32, a: &[f32], lda: usize, b: &mut [f32], ldb: usize, width: Option<usize>) {
    #[cfg(target_arch = "x86_64")]
    let (leaf, direct): (Option<Leaf<f32>>, Option<Direct<f32>>) =
        (Some(leaf16_f32), crate::avx2_fma().then_some((16, crate::ukr::bismuth_ukr_f32_16x4_direct::<false>, crate::ukr::bismuth_ukr_f32_16x6_direct, leaf8_f32)));
    #[cfg(not(target_arch = "x86_64"))]
    let (leaf, direct) = (None, None);
    crate::pool::with_scratch(&S32, |s| trsm(crate::gemm_f32, s, (layout, side, uplo, transa, diag), m, n, alpha, 1.0, leaf, direct, a, lda, b, ldb, width))
}

/// LU also uses this width to interleave swaps and copies with each independent solve.
pub(crate) fn left_width(d: usize, o: usize, t: usize) -> usize {
    // Prefer full groups of six columns, leaving only a short final strip.
    let mut cw = 64.max(o.div_ceil(4 * t));
    if cw == 64 && d % 16 == 0 && o % 4 == 0 {
        cw = o.div_ceil(3 * t).next_multiple_of(12).min(64);
    }
    cw
}

/// Checks, maps row-major to column-major (flip side and uplo, swap m and n), scales by alpha, solves.
#[allow(clippy::too_many_arguments)]
fn trsm<T>(g: Gemm<T>, s: &mut Vec<T>, (layout, side, uplo, transa, diag): (Layout, Side, Uplo, Transpose, Diag),
            m: usize, n: usize, alpha: T, one: T, leaf: Option<Leaf<T>>, direct: Option<Direct<T>>, a: &[T], lda: usize, b: &mut [T], ldb: usize, width: Option<usize>)
where T: Copy + PartialEq + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> + Send + Sync {
    let row = layout == Layout::RowMajor;
    let (m, n, left) = if row { (n, m, side == Side::Right) } else { (m, n, side == Side::Left) };
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let (tr, lower, zero) = (transa == Trans, (uplo == Uplo::Lower) != row, one - one);
    let (d, o) = if left { (m, n) } else { (n, m) };
    for (name, ld, minor) in [("A", lda, d), ("B", ldb, m)] {
        assert!(ld >= minor.max(1), "bismuth::trsm: ld{name}={ld} < {}", minor.max(1));
    }
    if m == 0 || n == 0 { return }
    for (name, len, ld, minor, major) in [("A", a.len(), lda, d, d), ("B", b.len(), ldb, m, n)] {
        let need = ld.checked_mul(major - 1).and_then(|x| x.checked_add(minor));
        let need = need.unwrap_or_else(|| panic!("bismuth::trsm: ld{name}={ld} * {} + {minor} overflows usize", major - 1));
        assert!(len >= need, "bismuth::trsm: {} has {} elements, needs {}", name, len, need);
    }
    if alpha != one {
        for j in 0..n { for x in &mut b[j * ldb..][..m] { *x = if alpha == zero { zero } else { alpha * *x }; } }
        if alpha == zero { return; }
    }
    // A normalized triangular factor may have its diagonal explicitly stored.
    // Amortize the check across RHS vectors. An implicit diagonal is never read.
    let unit = diag == Diag::Unit || (o >= 4 && (0..d).all(|j| a[j*lda+j] == one));
    // LU prepares disjoint column strips. Keep the width of the entire update
    // for arithmetic dispatch while all slice extents use the local width.
    solve_strip(g, s, (left, lower != tr, lower, transa, unit, one, leaf, &direct), d, o, a, lda, b, ldb, width.unwrap_or(o));
}

/// Column-major solve on dimension `d` (`o`: B's other one); `p` = (left, op(A) lower, stored lower, transa, unit, one, leaf, direct).
#[allow(clippy::too_many_arguments)]
fn rec<T>(g: Gemm<T>, s: &mut Vec<T>, p: (bool, bool, bool, Transpose, bool, T, Option<Leaf<T>>, &Option<Direct<T>>), d: usize, o: usize,
          a: &[T], lda: usize, b: &mut [T], ldb: usize)
where T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> + Send + Sync {
    solve_strip(g, s, p, d, o, a, lda, b, ldb, o)
}

/// Participants for a split solve: one per 2^17 multiply-adds (`d * d * o`), so that a small solve stays on the calling
/// thread and wakes nobody. A large one wakes all, even if it has fewer pieces: the fastest cores then take most of them.
/// One participant still solves the same pieces as a pool job, so the count never changes the arithmetic.
fn team(d: usize, o: usize, threads: usize) -> usize { (d.saturating_mul(d).saturating_mul(o) >> 17).clamp(1, threads) }

/// The direct update's K partition depends on the unsplit RHS width. A narrow
/// worker slice must not turn a single dot into two independently rounded sums.
#[allow(clippy::too_many_arguments)]
fn solve_strip<T>(g: Gemm<T>, s: &mut Vec<T>, p: (bool, bool, bool, Transpose, bool, T, Option<Leaf<T>>, &Option<Direct<T>>), d: usize, o: usize,
          a: &[T], lda: usize, b: &mut [T], ldb: usize, width: usize)
where T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> + Send + Sync {
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let ((left, lo, lower, ta, unit, one, leaf, direct), zero) = (p, p.5 - p.5);
    let t = if !left && (64..=1024).contains(&d) && o >= 128 { crate::pool::threads() } else { 1 }; // 1 inside a job
    if t > 1 { // rows of B are independent: each participant solves h-row strips on private contiguous scratch
        // An incomplete row tile uses packed GEMM. Keep its strips shorter than
        // the smallest target (56) whose direct update could split a long dot.
        let cap = if ta == NoTrans && direct.is_some_and(|(mr, ..)| o % mr != 0) { 48 } else { 64 };
        let h = (o / (3 * t)).clamp(16, cap) / 16 * 16;
        let cols = std::sync::Mutex::new(crate::gather(d, b.chunks_mut(ldb).take(d).map(|c| c[..o].chunks_mut(h))));
        return crate::pool::run(team(d, o, t), &|| { let (mut s, mut w) = (Vec::new(), Vec::new()); loop {
            let x: Vec<&mut [T]> = { let mut c = cols.lock().unwrap(); crate::gather(d, c.iter_mut().map_while(Iterator::next)) };
            let Some(r) = x.first().map(|c| c.len()) else { break }; // lock released before solving; r rows here
            w.clear();
            assert!(w.try_reserve(d * r).is_ok(), "bismuth: not enough memory for {} numbers", d * r);
            if ta == Trans { // X A^T = B  <=>  A X^T = B^T: solve the transposed strip (d x r, ld d) from the left
                w.extend((0..r).flat_map(|i| x.iter().map(move |c| c[i])));
                // The original NT update always uses balanced K panels. Use d
                // as the width bound so no child selects a narrow NN reduction.
                solve_strip(g, &mut s, (true, !lo, lower, NoTrans, unit, one, leaf, direct), d, r, a, lda, &mut w, d, d);
                for (k, c) in x.into_iter().enumerate() { for (i, v) in c.iter_mut().enumerate() { *v = w[k + i * d] } }
            } else { // r x d strip copied column by column (ld r), solved natively on the right
                for c in &x { w.extend_from_slice(c) }
                solve_strip(g, &mut s, p, d, r, a, lda, &mut w, r, width);
                for (c, y) in x.into_iter().zip(w.chunks(r)) { c.copy_from_slice(y) }
            }
        } });
    }
    // When A's triangle fits in shared L3 (<= 20 MiB) and RHS columns can feed all workers dynamically,
    // split RHS columns at top level for zero-barrier parallel execution.
    let t_avail = crate::pool::threads();
    let by_rhs = d <= 256 || (d.saturating_mul(d).saturating_mul(size_of::<T>()) <= (40 << 20) && o >= 12 * t_avail);
    let t = if left && by_rhs && o >= 2 * 64 { t_avail } else { 1 }; // 1 inside a pool job
    if t > 1 { // columns of B are independent: solve column chunks in parallel, each participant with its own scratch
        let cw = if d > 256 { o.div_ceil(3 * t).clamp(12, 64).next_multiple_of(12) } else { left_width(d, o, t) };
        let pieces = std::sync::Mutex::new(b.chunks_mut(cw * ldb).take(o.div_ceil(cw)).enumerate());
        return crate::pool::run(team(d, o, t), &|| { let mut s = Vec::new(); loop {
            let Some((i, x)) = ({ let x = pieces.lock().unwrap().next(); x }) else { break }; // lock released before solving
            solve_strip(g, &mut s, p, d, cw.min(o - i * cw), a, lda, x, ldb, width);
        } });
    }
    // Keep repeated small solves on a group of RHS columns resident while the direct updates reuse the same A.
    if left && (64..=128).contains(&d) && d % 8 == 0 && o > 96 {
        // Reuse a compact triangle across RHS strips. Read just the stored
        // coefficients, leaving a unit diagonal and the other half untouched.
        let mut block = Vec::new();
        let (a, lda) = if lda >= 4*d {
            crate::extend(&mut block, d*d, zero);
            for j in 0..d {
                let r = if lower { j + usize::from(unit)..d } else { 0..j + usize::from(!unit) };
                block[j*d..][r.clone()].copy_from_slice(&a[j*lda..][r]);
            }
            (&block[..], d)
        } else { (a, lda) };
        for (i, x) in b.chunks_mut(96 * ldb).take(o.div_ceil(96)).enumerate() {
            rec(g, s, p, d, 96.min(o - i * 96), a, lda, x, ldb);
        }
        return;
    }
    let (fwd, at) = (left == lo, |i: usize, k: usize| if ta == Trans { a[k + i * lda] } else { a[i + k * lda] });
    let tile = match direct {
        Some((mr, ..)) if *mr == d => leaf,
        Some((_, _, _, f)) if d == 8 && o >= 8 => Some(*f),
        _ => None,
    };
    if let (true, true, Some(f)) = (left, o >= 4, tile) { // stage op(A) once, all d rows
        let mut c = [[zero; 16]; 16];
        for k in 0..d { for t in if fwd { k + 1..d } else { 0..k } { c[k][t] = at(t, k) } if !unit { c[k][k] = at(k, k) } }
        let done = f(fwd, unit, &c, b, ldb, o); // a multiple of 4; the rest (or all, if 0) takes the halving path
        if done > 0 { if done < o { rec(g, s, p, d, o - done, a, lda, &mut b[done * ldb..], ldb) } return }
    }
    if d <= 8 { // Step k (in solve order) solves x_k, then removes it from its targets t; at(i, k) = op(A)(i, k).
        let (order, targets) = (|s: usize| if fwd { s } else { d - 1 - s }, |k: usize| if fwd { k + 1..d } else { 0..k });
        if left { // per column of B: x = column j, b_t -= op(A)(t, k) * x_k
            let done = if d == 8 { o / 4 * 4 } else { 0 }; // d == 8: 4 columns at a time, each in the scalar order
            if d == 8 && done > 0 { // stage op(A) once: c[k][t] = op(A)(t, k) on the solved triangle, diagonal unless unit
                let mut c = [[zero; 8]; 8];
                for k in 0..8 { for t in targets(k) { c[k][t] = at(t, k) } if !unit { c[k][k] = at(k, k) } }
                for q in b.chunks_mut(4 * ldb).take(o / 4) {
                    let mut v = [[zero; 4]; 8]; // v[i][l] = row i of column l
                    for (l, x) in q.chunks(ldb).enumerate() { for (r, &xi) in v.iter_mut().zip(x) { r[l] = xi } }
                    for k in (0..8).map(order) {
                        if !unit { let dk = c[k][k]; for y in &mut v[k] { *y = *y / dk } }
                        for t in targets(k) { let (ct, vk) = (c[k][t], v[k]); for (y, &x) in v[t].iter_mut().zip(&vk) { *y = *y - ct * x } }
                    }
                    for (l, x) in q.chunks_mut(ldb).enumerate() { for (xi, r) in x.iter_mut().zip(&v) { *xi = r[l] } }
                }
            }
            for x in b.chunks_mut(ldb).take(o).skip(done) { for k in (0..d).map(order) {
                if !unit { x[k] = x[k] / at(k, k) }
                for t in targets(k) { x[t] = x[t] - at(t, k) * x[k] }
            } }
        } else { // per column k of X: column t -= op(A)(k, t) * column k, over the o rows
            for k in (0..d).map(order) {
                if !unit { let dk = at(k, k); for v in &mut b[k * ldb..][..o] { *v = *v / dk } }
                for t in targets(k) {
                    let ((b0, b1), c) = (b.split_at_mut(k.max(t) * ldb), at(k, t));
                    let (x, y) = if t > k { (&b0[k * ldb..][..o], &mut b1[..o]) } else { (&b1[..o], &mut b0[t * ldb..][..o]) };
                    for (y, &x) in y.iter_mut().zip(x) { *y = *y - c * x }
                }
            }
        }
        return;
    }
    let d1 = if d > 16 { d / 2 / 8 * 8 } else { d / 2 }; // Solve block [so, so + sl), update [to, to + tl), solve that.
    let (so, sl, to, tl) = if fwd { (0, d1, d1, d - d1) } else { (d1, d - d1, 0, d1) };
    let off = |i: usize| if left { i } else { i * ldb };
    solve_strip(g, s, p, sl, o, &a[so + so * lda..], lda, &mut b[off(so)..], ldb, width);
    let blk = if lower { &a[d1..] } else { &a[d1 * lda..] }; // the only non-zero off-diagonal block
    if let Some((mr, dir, dir6, _)) = direct.filter(|&(mr, ..)|
        left && ta == NoTrans && ((tl % mr == 0 && o % 4 == 0 &&
            (sl <= 128 || (d <= 1024 && width > 32 && crate::pool::threads() == 1))) ||
            (sl <= 128 && tl >= mr && o >= 12 && crate::pool::threads() == 1))) {
        // An incomplete rectangle used one packed reduction. Compute just
        // its edges in overlapping private tiles and write each live lane once.
        let complete = tl % mr == 0 && o % 4 == 0;
        let (tl,o) = if complete { (tl,o) } else {
            let (rows,cols) = (tl/mr*mr, o/6*6);
            let mut tile = [zero; 96];
            for j in (0..o).step_by(6) {
                let col = j.min(o-6);
                let first = if j < cols { rows } else { 0 };
                for i in (first..tl).step_by(mr) {
                    let row = i.min(tl-mr);
                    let a = &blk[row..][..(sl-1)*lda+mr];
                    let x = &b[so+col*ldb..][..5*ldb+sl];
                    // SAFETY: AVX2/FMA detected. Checked slices cover mr by sl
                    // and sl by six. The private output holds mr*6 <= 96.
                    unsafe { dir6(sl, a.as_ptr(), lda, x.as_ptr(), ldb, tile.as_mut_ptr(), mr, one, zero) }
                    for q in j..(j+6).min(o) {
                        let y = &mut b[to+q*ldb..][i..(i+mr).min(tl)];
                        let sums = &tile[(q-col)*mr+i-row..];
                        for (v,&sum) in y.iter_mut().zip(sums) { *v = *v - sum }
                    }
                }
            }
            (rows,cols)
        };
        // X and Y share a column stride, but occupy disjoint row ranges.
        // Match direct NN's narrow reductions, then the packed driver's balanced K panels.
        let ptr = b.as_mut_ptr();
        let limit = if mr == 8 { 384 } else { 512 };
        let kb = if complete && sl <= 128 && width <= tl && width % 4 == 0 { 64 } else { sl.div_ceil(sl.div_ceil(limit)) };
        for pc in (0..sl).step_by(kb) {
            let kc = kb.min(sl - pc);
            // Pack the smaller, read-only A block just once for all RHS columns.
            let (ax, pitch, step) = if sl >= 128 && o > 32 {
                if s.len() < tl*kc + mr { crate::extend(s, tl*kc + mr, zero) }
                let base = s.as_ptr().align_offset(64);
                let panel = &mut s[base..][..tl*kc];
                // Keep at most eight output streams active while packing full row panels.
                for (j, dst) in panel.chunks_mut(8 * mr * kc).enumerate() {
                    let src = &blk[pc * lda + j * 8 * mr..];
                    if mr == 16 { crate::blis::pack_columns::<T, 16>(dst, src, kc, lda) }
                    else { crate::blis::pack_columns::<T, 8>(dst, src, kc, lda) }
                }
                (panel.as_ptr(), mr, kc)
            } else { (blk[pc*lda..].as_ptr(), lda, 1) };
            let mut j = 0;
            while j < o {
                let (w, f) = if o - j >= 10 || o - j == 6 { (6, dir6) } else { (4, dir) };
                for i in (0..tl).step_by(mr) {
                    // SAFETY: trsm checked AVX2/FMA and minimal B storage. The X rows
                    // so+pc..so+pc+kc and Y rows to+i..to+i+mr are disjoint in each
                    // column j..j+w. A has a full mr x kc tile at i in either layout.
                    unsafe {
                        let y = ptr.add(to + i + j*ldb);
                        #[cfg(target_arch = "x86_64")]
                        if step != 1 {
                            use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                            for h in 0..w {
                                _mm_prefetch::<_MM_HINT_T0>(y.add(h*ldb).cast());
                                _mm_prefetch::<_MM_HINT_T0>(y.add(h*ldb+mr-1).cast());
                            }
                        }
                        f(kc, ax.add(i*step), pitch, ptr.add(so + pc + j*ldb), ldb, y, ldb, zero - one, one)
                    }
                }
                j += w;
            }
        }
    } else if left {
        if s.len() < sl * o { crate::extend(s, sl * o, zero) }
        for j in 0..o { s[j * sl..][..sl].copy_from_slice(&b[so + j * ldb..][..sl]) } // X copied out: shares columns with C
        g(Layout::ColMajor, ta, NoTrans, tl, o, sl, zero - one, blk, lda, &s[..sl * o], sl, one, &mut b[to..], ldb);
    } else {
        let (b0, b1) = b.split_at_mut(d1 * ldb); // disjoint column blocks: X and the gemm output
        let (x, y) = if so == 0 { (&*b0, b1) } else { (&*b1, b0) };
        // The unstripped NN product uses 64-term partials when its complete
        // MR tiles are at least as tall as the output is wide. A shorter strip
        // (including the last partial tile) must retain that same partition.
        if o != width && ta == NoTrans && (65..=128).contains(&sl) && tl <= width && tl % 4 == 0
            && direct.is_some_and(|(mr, ..)| width % mr == 0) {
            g(Layout::ColMajor, NoTrans, ta, o, tl, 64, zero - one, x, ldb, blk, lda, one, y, ldb);
            g(Layout::ColMajor, NoTrans, ta, o, tl, sl - 64, zero - one, &x[64*ldb..], ldb, &blk[64..], lda, one, y, ldb);
        } else {
            g(Layout::ColMajor, NoTrans, ta, o, tl, sl, zero - one, x, ldb, blk, lda, one, y, ldb);
        }
    }
    solve_strip(g, s, p, tl, o, &a[to + to * lda..], lda, &mut b[off(to)..], ldb, width);
}

/// f32 [`Leaf`] with AVX2+FMA (else 0): the same values as halving into two d = 8 leaves around the f32 GEMM update.
#[cfg(target_arch = "x86_64")]
fn leaf16_f32(fwd: bool, unit: bool, c: &[[f32; 16]; 16], b: &mut [f32], ldb: usize, o: usize) -> usize {
    if !crate::avx2_fma() { return 0 }
    let done = o / 4 * 4;
    // SAFETY: AVX2 and FMA were detected just above; group16 only indexes slices.
    unsafe { group16(fwd, unit, c, b, ldb, done) }
    done
}

/// Transpose one 8x8 RHS tile. Rows are contiguous during substitution.
/// # Safety
/// Caller detected AVX2 and FMA. Both views span eight rows by eight columns.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f32_8x8_transpose(a: &[f32], lda: usize, b: &mut [f32], ldb: usize) {
    use core::arch::x86_64::*;
    assert!(lda >= 8 && lda <= a.len().saturating_sub(8)/7);
    assert!(ldb >= 8 && ldb <= b.len().saturating_sub(8)/7);
    let mut v = [_mm256_setzero_ps(); 8];
    for (j, x) in v.iter_mut().enumerate() {
        let c = &a[j*lda..][..8];
        // SAFETY: eight contiguous elements checked above. Unaligned loads are allowed.
        *x = unsafe { _mm256_loadu_ps(c.as_ptr()) };
    }
    for i in [0, 2, 4, 6] {
        let (x, y) = (v[i], v[i+1]);
        v[i] = _mm256_unpacklo_ps(x, y); v[i+1] = _mm256_unpackhi_ps(x, y);
    }
    for i in [0, 4] {
        let (x, y, z, w) = (v[i], v[i+1], v[i+2], v[i+3]);
        v[i] = _mm256_shuffle_ps::<0x44>(x, z); v[i+1] = _mm256_shuffle_ps::<0xee>(x, z);
        v[i+2] = _mm256_shuffle_ps::<0x44>(y, w); v[i+3] = _mm256_shuffle_ps::<0xee>(y, w);
    }
    for j in 0..4 {
        let (x, y) = (v[j], v[j+4]);
        let lo = _mm256_permute2f128_ps::<0x20>(x, y);
        let hi = _mm256_permute2f128_ps::<0x31>(x, y);
        // SAFETY: each slice is checked for eight writable elements before its store.
        unsafe {
            _mm256_storeu_ps(b[j*ldb..][..8].as_mut_ptr(), lo);
            _mm256_storeu_ps(b[(j+4)*ldb..][..8].as_mut_ptr(), hi);
        }
    }
}

/// Substitute eight rows in a transposed RHS tile. Keep the scalar arithmetic order.
/// # Safety
/// The CPU has AVX2 and FMA. `r` is at most 8 and `rhs` holds eight rows of eight (both asserted).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f32_8x8_sub<const FWD: bool, const UNIT: bool>(c: &[[f32;16];16], r: usize, rhs: &mut [f32]) {
    use core::arch::x86_64::*;
    assert!(r <= 8 && rhs.len() >= 64);
    let mut v = [_mm256_setzero_ps();8];
    // SAFETY: eight contiguous vectors in the checked slice. Unaligned loads and stores.
    for j in 0..8 { v[j] = unsafe { _mm256_loadu_ps(rhs[j*8..].as_ptr()) }; }
    for i in 0..8 {
        let k = if FWD { i } else { 7-i };
        if !UNIT { v[k] = _mm256_div_ps(v[k], _mm256_set1_ps(c[r+k][r+k])) }
        for t in if FWD { k+1..8 } else { 0..k } {
            v[t] = _mm256_sub_ps(v[t], _mm256_mul_ps(v[k], _mm256_set1_ps(c[r+k][r+t])));
        }
    }
    // SAFETY: as for the loads, all eight vectors fit.
    for j in 0..8 { unsafe { _mm256_storeu_ps(rhs[j*8..].as_mut_ptr(), v[j]) } }
}

/// The update between the two substitutions: the eight rows `y` of the tile minus `c[p][r2 + t] * x[p - r1]` over the
/// eight solved rows `x`, each sum fused per term from zero with sources ascending, then subtracted, as in the GEMM kernel.
/// # Safety
/// The CPU has AVX2 and FMA. `r1` and `r2` are at most 8 (asserted).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f32_8x8_dot(c: &[[f32;16];16], r1: usize, r2: usize, x: &[[f32; 8]; 8], y: &mut [[f32; 8]; 8]) {
    use core::arch::x86_64::*;
    assert!(r1 <= 8 && r2 <= 8);
    let c = &c[r1..r1 + 8];
    let mut z = [_mm256_setzero_ps(); 8]; // one sum per target row; each solved row is loaded once
    for (c, x) in c.iter().zip(x) {
        // SAFETY: a row holds eight floats.
        let x = unsafe { _mm256_loadu_ps(x.as_ptr()) };
        for (z, &c) in z.iter_mut().zip(&c[r2..r2 + 8]) { *z = _mm256_fmadd_ps(_mm256_set1_ps(c), x, *z) }
    }
    for (y, z) in y.iter_mut().zip(z) {
        // SAFETY: the row holds eight floats.
        unsafe { _mm256_storeu_ps(y.as_mut_ptr(), _mm256_sub_ps(_mm256_loadu_ps(y.as_ptr()), z)) }
    }
}

#[cfg(target_arch = "x86_64")]
fn sub8(fwd: bool, unit: bool) -> unsafe fn(&[[f32; 16]; 16], usize, &mut [f32]) {
    match (fwd, unit) {
        (true,true) => bismuth_ukr_f32_8x8_sub::<true,true>, (true,false) => bismuth_ukr_f32_8x8_sub::<true,false>,
        (false,true) => bismuth_ukr_f32_8x8_sub::<false,true>, (false,false) => bismuth_ukr_f32_8x8_sub::<false,false>,
    }
}

/// Uneven recursion can reach eight rows without going through a 16-row leaf.
#[cfg(target_arch = "x86_64")]
fn leaf8_f32(fwd: bool, unit: bool, c: &[[f32; 16]; 16], b: &mut [f32], ldb: usize, o: usize) -> usize {
    if !crate::avx2_fma() { return 0 }
    let sub = sub8(fwd, unit);
    let mut tile = [0f32; 64];
    for q in b.chunks_mut(8 * ldb).take(o / 8) {
        // SAFETY: AVX2/FMA checked above. Eight live columns span eight rows
        // each. The private tile holds all 64 entries and starts at row zero.
        unsafe {
            bismuth_ukr_f32_8x8_transpose(q, ldb, &mut tile, 8);
            sub(c, 0, &mut tile);
            bismuth_ukr_f32_8x8_transpose(&tile, 8, q, ldb);
        }
    }
    o / 8 * 8
}

/// Solves the first `o` columns (a multiple of 4) eight at a time: eight pivot rows exactly as the d == 8 leaf, the other
/// eight minus the 8-term dot of the GEMM kernel, then those eight. A last group of four is solved beside four zero columns,
/// which change nothing in the live ones: every operation works lane by lane.
/// # Safety
/// The CPU has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn group16(fwd: bool, unit: bool, c: &[[f32; 16]; 16], b: &mut [f32], ldb: usize, o: usize) {
    let sub = sub8(fwd, unit);
    let (r1, r2) = if fwd { (0, 8) } else { (8, 0) };
    let mut v = [[0f32; 8]; 16]; // v[i] = row i of the group's columns
    for (group, q) in b.chunks_mut(8 * ldb).take(o.div_ceil(8)).enumerate() {
        let live = 8.min(o - 8 * group);
        if live == 8 {
            // SAFETY: AVX2/FMA by this function's contract; eight live RHS columns with at least 16 rows each.
            for r in [0, 8] { unsafe { bismuth_ukr_f32_8x8_transpose(&q[r..], ldb, v[r..].as_flattened_mut(), 8) } }
        } else {
            v = [[0f32; 8]; 16];
            for (l, x) in q.chunks(ldb).take(live).enumerate() { for (r, &xi) in v.iter_mut().zip(x) { r[l] = xi } }
        }
        let [top, bottom] = v.as_chunks_mut::<8>().0 else { unreachable!("the tile has 16 rows") };
        let (x, y) = if fwd { (top, bottom) } else { (bottom, top) };
        // SAFETY: AVX2/FMA by this function's contract; r1 and r2 are 0 and 8, and x and y hold eight rows of eight.
        unsafe {
            sub(c, r1, x.as_flattened_mut());
            bismuth_ukr_f32_8x8_dot(c, r1, r2, x, y);
            sub(c, r2, y.as_flattened_mut());
        }
        if live == 8 {
            // SAFETY: as for the transposes into the tile, with the columns writable.
            for r in [0, 8] { unsafe { bismuth_ukr_f32_8x8_transpose(v[r..].as_flattened(), 8, &mut q[r..], ldb) } }
        } else {
            for (l, x) in q.chunks_mut(ldb).take(live).enumerate() { for (xi, r) in x.iter_mut().zip(&v) { *xi = r[l] } }
        }
    }
}

/// f64 [`Leaf`] for d = 8 with AVX2 (else 0): the d == 8 leaf's values, each 8x4 tile of B transposed into row registers.
#[cfg(target_arch = "x86_64")]
fn leaf8_f64(fwd: bool, unit: bool, c: &[[f64; 16]; 16], b: &mut [f64], ldb: usize, o: usize) -> usize {
    if !crate::avx2_fma() { return 0 }
    let kernel = match (fwd, unit) {
        (true, true) => bismuth_ukr_f64_8x4_sub::<true, true>, (true, false) => bismuth_ukr_f64_8x4_sub::<true, false>,
        (false, true) => bismuth_ukr_f64_8x4_sub::<false, true>, (false, false) => bismuth_ukr_f64_8x4_sub::<false, false>,
    };
    for q in b.chunks_mut(4 * ldb).take(o / 4) {
        // SAFETY: AVX2/FMA detected. Every group has four columns, each with at least eight live rows.
        unsafe { kernel(c, q, ldb) }
    }
    o / 4 * 4
}

/// 4x4 f64 transpose in registers: r[l][i] -> out[i][l] (its own inverse).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn tr4(r: [std::arch::x86_64::__m256d; 4]) -> [std::arch::x86_64::__m256d; 4] {
    use std::arch::x86_64::*;
    let (t0, t1) = (_mm256_unpacklo_pd(r[0], r[1]), _mm256_unpackhi_pd(r[0], r[1]));
    let (t2, t3) = (_mm256_unpacklo_pd(r[2], r[3]), _mm256_unpackhi_pd(r[2], r[3]));
    [_mm256_permute2f128_pd(t0, t2, 0x20), _mm256_permute2f128_pd(t1, t3, 0x20),
     _mm256_permute2f128_pd(t0, t2, 0x31), _mm256_permute2f128_pd(t1, t3, 0x31)]
}

/// Solve one 8x4 tile, preserving the scalar divisions and unfused subtractions.
/// # Safety
/// The CPU has AVX2 and FMA. `q` holds four columns at stride `ldb` with at least eight rows each (checked by indexing).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn bismuth_ukr_f64_8x4_sub<const FWD: bool, const UNIT: bool>(c: &[[f64; 16]; 16], q: &mut [f64], ldb: usize) {
    use std::arch::x86_64::*;
    let mut v = [_mm256_setzero_pd(); 8]; // v[i] = row i of the 4 columns
    for h in [0, 4] {
        let mut r = [_mm256_setzero_pd(); 4];
        // SAFETY: the checked slice holds rows h..h + 4 of column l.
        for (l, r) in r.iter_mut().enumerate() { *r = unsafe { _mm256_loadu_pd(q[l * ldb + h..][..4].as_ptr()) } }
        v[h..h + 4].copy_from_slice(&tr4(r));
    }
    for s in 0..8 {
        let k = if FWD { s } else { 7 - s };
        if !UNIT { v[k] = _mm256_div_pd(v[k], _mm256_set1_pd(c[k][k])) }
        for t in if FWD { k + 1..8 } else { 0..k } { v[t] = _mm256_sub_pd(v[t], _mm256_mul_pd(_mm256_set1_pd(c[k][t]), v[k])) }
    }
    for h in [0, 4] {
        let r = tr4([v[h], v[h + 1], v[h + 2], v[h + 3]]);
        // SAFETY: the checked slice holds rows h..h + 4 of column l.
        for (l, r) in IntoIterator::into_iter(r).enumerate() { unsafe { _mm256_storeu_pd(q[l * ldb + h..][..4].as_mut_ptr(), r) } }
    }
}

/// Double-precision SYRK with CBLAS semantics: `C <- alpha * A * A^T + beta * C` (`NoTrans`, `A` is `n x k`) or
/// `C <- alpha * A^T * A + beta * C` (`Trans`, `A` is `k x n`). Only the `uplo` triangle of `C` (diagonal included)
/// is read and written. `beta == 0` never reads `C`; `alpha == 0` or `k == 0` never reads `A`.
///
/// # Panics
/// Exactly where [`crate::gemm_f64`] with `op(B) = op(A)^T` would (same validation, messages and storage contract).
#[allow(clippy::too_many_arguments)]
pub fn syrk_f64(layout: Layout, uplo: Uplo, trans: Transpose, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize,
                beta: f64, c: &mut [f64], ldc: usize) {
    let _timer = crate::monitor::enter("syrk_f64");
    crate::pool::with_scratch(&S64, |s| syrk(crate::gemm_f64, crate::blis::syrk_f64, s, (layout, uplo, trans), n, k, [alpha, beta, 1.0], a, lda, c, ldc))
}

/// Single-precision SYRK. Same contract as [`syrk_f64`].
#[allow(clippy::too_many_arguments)]
pub fn syrk_f32(layout: Layout, uplo: Uplo, trans: Transpose, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize,
                beta: f32, c: &mut [f32], ldc: usize) {
    let _timer = crate::monitor::enter("syrk_f32");
    crate::pool::with_scratch(&S32, |s| syrk(crate::gemm_f32, crate::blis::syrk_f32, s, (layout, uplo, trans), n, k, [alpha, beta, 1.0], a, lda, c, ldc))
}

/// Checks like gemm, maps row-major to column-major (flip uplo and trans), handles alpha == 0 / k == 0, recurses.
#[allow(clippy::too_many_arguments)]
fn syrk<T>(g: Gemm<T>, packed: fn(bool, bool, usize, usize, T, &[T], usize, T, &mut [T], usize) -> bool,
           s: &mut Vec<T>, (layout, uplo, trans): (Layout, Uplo, Transpose), n: usize, k: usize,
           [alpha, beta, one]: [T; 3], a: &[T], lda: usize, c: &mut [T], ldc: usize)
where T: Copy + PartialEq + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Send + Sync {
    crate::check(layout, trans, if trans == Trans { NoTrans } else { Trans }, n, n, k, a.len(), lda, a.len(), lda, c.len(), ldc);
    let row = layout == Layout::RowMajor;
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let (lower, tr, zero) = ((uplo == Uplo::Lower) != row, (trans == Trans) != row, one - one);
    if n == 0 || alpha == zero || k == 0 { // C = beta * C on the triangle, A unread
        if beta == one { return }
        for j in 0..n { for x in &mut c[j * ldc..][tri(lower, n, j)] { *x = if beta == zero { zero } else { beta * *x } } }
        return;
    }
    // The diagonal leaves add beta*C after the full reduction. Adding it to an
    // earlier K panel instead can overflow before subsequent panels cancel.
    if beta == zero && packed(lower, tr, n, k, alpha, a, lda, beta, c, ldc) { return; }
    let (p, t) = ((lower, tr, alpha, beta, one), if n >= 256 && k >= 64 && n.saturating_mul(n).saturating_mul(k) < 1 << 35 { crate::pool::threads() } else { 1 }); // 1 inside a job
    if t > 1 { // disjoint column strips of C: each gets one serial GEMM for its rectangle, then its diagonal triangle
        let cw = (n / (3 * t)).clamp(32, 64) / 16 * 16; // strip i holds columns [i * cw, i * cw + cw.min(n - i * cw))
        let (ta, tb, off) = (if tr { Trans } else { NoTrans }, if tr { NoTrans } else { Trans }, |j| if tr { j * lda } else { j });
        let mut v = crate::gather(n.div_ceil(cw), c.chunks_mut(cw * ldc).take(n.div_ceil(cw)).enumerate());
        if !lower { v.reverse() } // largest rectangles first
        let pieces = std::sync::Mutex::new(v.into_iter());
        return crate::pool::run(t, &|| { let mut s = Vec::new(); loop {
            let Some((i, x)) = ({ let x = pieces.lock().unwrap().next(); x }) else { break }; // lock released before work
            let (j, w) = (i * cw, cw.min(n - i * cw)); // rows of C are global, columns local to the strip
            if lower && j + w < n { g(Layout::ColMajor, ta, tb, n - j - w, w, k, alpha, &a[off(j + w)..], lda, &a[off(j)..], lda, beta, &mut x[j + w..], ldc) }
            if !lower && j > 0 { g(Layout::ColMajor, ta, tb, j, w, k, alpha, a, lda, &a[off(j)..], lda, beta, x, ldc) }
            syrk_rec(g, &mut s, p, w, k, &a[off(j)..], lda, &mut x[j..], ldc);
        } });
    }
    syrk_rec(g, s, p, n, k, a, lda, c, ldc);
}

fn tri(lower: bool, n: usize, j: usize) -> std::ops::Range<usize> { if lower { j..n } else { 0..j + 1 } } // column j's rows

/// Column-major SYRK; `p` = (lower, op(A) = A^T, alpha, beta, one). Leaf: full product in scratch; else C11, gemm, C22.
#[allow(clippy::too_many_arguments)]
fn syrk_rec<T>(g: Gemm<T>, s: &mut Vec<T>, p: (bool, bool, T, T, T), n: usize, k: usize, a: &[T], lda: usize,
               c: &mut [T], ldc: usize)
where T: Copy + PartialEq + Add<Output = T> + Sub<Output = T> + Mul<Output = T> {
    #[expect(clippy::eq_op, reason = "Subtracting the typed one gives positive zero.")]
    let ((lower, tr, alpha, beta, _), zero) = (p, p.4 - p.4);
    let (ta, tb) = if tr { (Trans, NoTrans) } else { (NoTrans, Trans) };
    if n <= 64 {
        if s.len() < n * n { crate::extend(s, n * n, zero) }
        g(Layout::ColMajor, ta, tb, n, n, k, alpha, a, lda, a, lda, zero, &mut s[..n * n], n);
        // A nonunit scale can overflow before the final beta*C cancellation.
        // In that case retry with the ordinary GEMM epilogue on a private copy.
        // Keep every finite delayed result, including across multiple K panels.
        let nonfinite = |v: T| v * zero != zero;
        let retry = beta != zero && alpha != p.4 && alpha != zero-p.4
            && s[..n*n].iter().any(|&v| nonfinite(v));
        if retry {
            if s.len() < 2*n*n { crate::extend(s, 2*n*n, zero); }
            let copy = &mut s[n*n..2*n*n];
            copy.fill(zero);
            for j in 0..n { for i in tri(lower,n,j) { copy[j*n+i] = c[j*ldc+i]; } }
            g(Layout::ColMajor, ta, tb, n, n, k, alpha, a, lda, a, lda, beta, copy, n);
        }
        for j in 0..n { for i in tri(lower, n, j) {
            let (t, x) = (s[i + j * n], &mut c[i + j * ldc]);
            *x = if beta == zero { t }
                else if retry && nonfinite(t) && !nonfinite(s[n*n+j*n+i]) { s[n*n+j*n+i] }
                else { t + beta * *x };
        } }
        return;
    }
    let n1 = n / 2 / 16 * 16;
    let a2 = &a[if tr { n1 * lda } else { n1 }..];
    let (c0, c1) = c.split_at_mut(n1 * ldc); // columns [0, n1): C11 and C21; [n1, n): C12 and C22
    syrk_rec(g, s, p, n1, k, a, lda, c0, ldc);
    if lower { g(Layout::ColMajor, ta, tb, n - n1, n1, k, alpha, a2, lda, a, lda, beta, &mut c0[n1..], ldc) }
    else { g(Layout::ColMajor, ta, tb, n1, n - n1, k, alpha, a, lda, a2, lda, beta, c1, ldc) }
    syrk_rec(g, s, p, n - n1, k, a2, lda, &mut c1[n1..], ldc);
}

#[test]
fn normalized_solve_cancels_the_first_column() {
    // Keep the entire RHS group in one leaf, even on a multicore host.
    // Rounding the strict inverse to f32 would discard the 2^-39 term.
    crate::pool::run(1, &|| {
        let (n, cols, ld) = (16, 257, 19);
        let (p, q) = (2f32.powi(-7), 2f32.powi(-39));
        let mut a = [0f32; 256];
        for j in 0..n { a[j*n..][..=j].fill(f32::NAN) }
        a[1] = p;
        a[n+2] = p;
        a[2] = q;
        let mut b = vec![0f32; (cols-1)*ld+n];
        for col in b.chunks_mut(ld) {
            col[..3].copy_from_slice(&[1.,p,q]);
            col[n..].fill(-123.);
        }
        trsm_f32(Layout::ColMajor, Side::Left, Uplo::Lower, NoTrans, Diag::Unit,
                 n, cols, 1., &a, n, &mut b, ld);
        for col in b.chunks(ld) {
            assert_eq!(col[0], 1.);
            assert!(col[1..n].iter().all(|&x| x == 0.));
            assert!(col[n..].iter().all(|&x| x == -123.));
        }
    });
}

#[test]
fn sixteen_row_leaf_gives_each_column_the_same_bits_in_any_company() {
    // Groups of eight columns, a last group of four beside zeros, and the columns after it on the halving path.
    let (d, ld) = (16, 19);
    for up in [Uplo::Lower, Uplo::Upper] {
        for diag in [Diag::NonUnit, Diag::Unit] {
            let a: Vec<f32> = (0..d * d).map(|e| if e % (d + 1) == 0 { 1.5 } else { ((e * 37) % 101) as f32 / 517.0 - 0.09 }).collect();
            let rhs: Vec<f32> = (0..ld * 21).map(|e| ((e * 53) % 211) as f32 / 97.0 - 1.0).collect();
            let solve = |columns: usize, from: usize| {
                let mut b = rhs[from * ld..(from + columns) * ld].to_vec();
                trsm_f32(Layout::ColMajor, Side::Left, up, NoTrans, diag, d, columns, 1.0, &a, d, &mut b, ld);
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            for columns in [4, 8, 12, 13, 20, 21] {
                let together = solve(columns, 0);
                // Four columns at a time never leave the leaf, one column at a time never enters it.
                for from in (0..columns / 4 * 4).step_by(4) {
                    assert_eq!(together[from * ld..(from + 4) * ld], solve(4, from), "{up:?} {diag:?} {columns} from {from}");
                }
            }
        }
    }
}

#[test]
fn parallel_substitution_does_not_split_the_dot() {
    // At 256 rows and 192 columns the 128-term update is a single reduction.
    // The last two terms overflow if a worker starts a fresh sum at 64.
    let (d, n, ld) = (256, 192, 259);
    let mut a = vec![0f32; (d-1)*ld+d];
    for j in 0..d { a[j*ld+j] = f32::NAN; }
    let h = 2f32.powi(127);
    for (j, v) in [(0,-h), (64,h), (65,h)] { a[j*ld+128] = v; }
    for row in [false, true] {
        let mut b = vec![f32::NAN; (n-1)*ld+d];
        for x in b.chunks_mut(ld) {
            x[..d].fill(0.);
            for j in [0,64,65] { x[j] = 1.; }
        }
        let (layout, side, up, m, n) = if row { (Layout::RowMajor, Side::Right, Uplo::Upper, n, d) }
            else { (Layout::ColMajor, Side::Left, Uplo::Lower, d, n) };
        trsm_f32(layout, side, up, NoTrans, Diag::Unit, m, n, 1., &a, ld, &mut b, ld);
        for x in b.chunks(ld) {
            assert_eq!(x[128], -h);
            assert!(x[..d].iter().all(|v| v.is_finite()));
            assert!(x[d..].iter().all(|v| v.is_nan()));
        }
    }
}

#[test]
fn right_solve_preserves_unsplit_rhs_reductions() {
    // Right Trans needs one dot. Right NoTrans needs two partials on full
    // AVX2 tiles. Changing either grouping makes a finite solution overflow.
    let (d, m, ld) = (256, 192, 259);
    let h = 2f32.powi(127);
    for tr in [Trans, NoTrans] {
        let single = tr == Trans || !crate::avx2_fma();
        let up = if tr == Trans { Uplo::Lower } else { Uplo::Upper };
        let mut a = vec![0.; (d-1)*ld+d];
        for i in 0..d { a[i*ld+i] = f32::NAN; }
        for (i,v) in [(0, if single { -h } else { h }), (64,h), (65, if single { h } else { -h })] {
            a[if tr == Trans { i*ld+128 } else { 128*ld+i }] = v;
        }
        let mut b = vec![f32::NAN; (d-1)*ld+m];
        for (j, col) in b.chunks_mut(ld).enumerate() {
            col[..m].fill(match j { 0|64|65 => 1., 128 if !single => h, _ => 0. });
        }
        trsm_f32(Layout::ColMajor, Side::Right, up, tr, Diag::Unit, m, d, 1., &a, ld, &mut b, ld);
        for (j, col) in b.chunks(ld).enumerate() {
            let expected = match j { 0|64|65 => 1., 128 if single => -h, _ => 0. };
            assert!(col[..m].iter().all(|&v| v == expected), "{tr:?} column {j}");
            assert!(col[m..].iter().all(|v| v.is_nan()));
        }
    }
}

#[test]
fn left_solve_keeps_long_dots_in_short_rhs_strips() {
    // At 144 terms the full update keeps one dot. Restarting at 64 or 128
    // would lose the final unit in a strip of at most 32 RHS columns.
    let (d, ld) = (288, 293);
    for up in [Uplo::Lower, Uplo::Upper] {
        let (src, dst) = if up == Uplo::Lower { (0, 144) } else { (144, 0) };
        let mut a = vec![0.; (d-1)*ld+d];
        for i in 0..d { a[i*(ld+1)] = f64::NAN }
        let h = 2f64.powi(55);
        for (i, v) in [(0,h), (128,-h), (129,1.)] { a[(src+i)*ld+dst] = v; }
        for n in [132,133] {
            let mut b = vec![f64::NAN; (n-1)*ld+d];
            for x in b.chunks_mut(ld) {
                x[..d].fill(0.);
                for i in [0,128,129] { x[src+i] = 1.; }
            }
            trsm_f64(Layout::ColMajor, Side::Left, up, NoTrans, Diag::Unit, d, n, 1., &a, ld, &mut b, ld);
            for x in b.chunks(ld) {
                assert_eq!(x[dst], -1.);
                assert!(x[d..].iter().all(|v| v.is_nan()));
            }
        }
    }
}

#[test]
fn incomplete_solve_keeps_one_dot_through_both_edges() {
    // Cutting after 64 terms loses the small contribution in the second sum.
    // Vary it across both indices to detect a missed or repeated edge write.
    crate::pool::run(1, &|| {
        for (d, n) in [(247, 96), (256, 99), (257, 96), (257, 132), (247, 101)] {
            let (ld, mid) = (d + 5, d / 16 * 8);
            for up in [Uplo::Upper, Uplo::Lower] {
                // 257 by 96 already checks the lower split in both precisions.
                if (d, n, up) == (247, 96, Uplo::Lower) { continue }
                let (s, r) = if up == Uplo::Lower { (0, mid..d) } else { (mid, 0..mid) };
                let mut a = vec![0.; (d-1)*ld+d];
                for i in 0..d { a[i*(ld+1)] = f64::NAN }
                for i in r.clone() {
                    // At 247 by 96 the upper f64 tile is complete and can split.
                    // Use a value that loses the unit only in f32 for that shape.
                    let h = 2f64.powi(if (d,n) == (247,96) { 40 } else { 70 });
                    for (p, v) in [(0,h), (64,-h), (65,(i+1) as f64)] { a[(s+p)*ld+i] = v }
                }
                let mut b = vec![f64::NAN; (n-1)*ld+d];
                for (j, x) in b.chunks_mut(ld).enumerate() {
                    x[..d].fill(0.);
                    x[s] = 1.; x[s+64] = 1.; x[s+65] = (j+1) as f64;
                }
                let mut c = b.iter().map(|&v| v as f32).collect::<Vec<_>>();
                let f = a.iter().map(|&v| v as f32).collect::<Vec<_>>();
                trsm_f64(Layout::ColMajor, Side::Left, up, NoTrans, Diag::Unit, d, n, 1., &a, ld, &mut b, ld);
                trsm_f32(Layout::ColMajor, Side::Left, up, NoTrans, Diag::Unit, d, n, 1., &f, ld, &mut c, ld);
                for (j, (x, y)) in b.chunks(ld).zip(c.chunks(ld)).enumerate() {
                    for i in r.clone() {
                        let expect = -(((i+1)*(j+1)) as f64);
                        assert_eq!((x[i], f64::from(y[i])), (expect, expect));
                    }
                    assert!(x[d..].iter().all(|v| v.is_nan()) && y[d..].iter().all(|v| v.is_nan()));
                }
            }
        }
    })
}

#[test]
fn scaled_diagonal_preserves_finite_cancellations() {
    if !crate::avx2_fma() { return; }
    // A one-column leaf and a two-panel leaf. With the latter, adding C
    // early saves the first diagonal but overflows the off-diagonal entry.
    let f = f64::MAX;
    let mut single = [-f];
    syrk_f64(Layout::ColMajor,Uplo::Lower,NoTrans,1,3,f,&[1.,0.5,0.5],1,1.,&mut single,1);
    assert_eq!(single, [f/2.]);
    let mut a = vec![0.; 2*513];
    a[..5].copy_from_slice(&[1.,0.75,0.5,0.,0.5]);
    a[1024..].copy_from_slice(&[0.5,-0.25]);
    let off = f.mul_add(-0.125, f*0.75) + f*0.3125;
    assert!(off.is_finite() && f.mul_add(0.75, f*0.3125).is_infinite());
    let mut c = [-f,f*0.3125,-7.,-7.,0.];
    syrk_f64(Layout::ColMajor,Uplo::Lower,NoTrans,2,513,f,&a,2,1.,&mut c,3);
    assert_eq!(c, [f.mul_add(0.25,f/2.),off,-7.,-7.,f.mul_add(0.0625,f*0.5625)]);
}

#[test]
fn small_solves_stay_on_the_calling_thread() {
    // These end before a woken worker could take its share.
    for (d, o) in [(1, 128), (4, 128), (4, 1000), (16, 128), (16, 1000)] { assert_eq!(team(d, o, 24), 1, "{} x {}", d, o) }
    for (d, o) in [(64, 1000), (1000, 1000), (usize::MAX, usize::MAX)] { assert_eq!(team(d, o, 24), 24) }
}
