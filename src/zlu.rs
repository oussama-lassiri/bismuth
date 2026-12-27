//! Double-complex LU with partial pivoting (`zgetrf`) and solves (`zgetrs`) on interleaved `[re, im]` column-major
//! storage. The factorization halves columns recursively (Toledo, Gustavson): almost all flops go to [`zgemm`]; only
//! panels with at most 8 pivots use rank-one updates. Triangular solves bisect the triangle and update with [`zgemm`]
//! for wide right-hand sides, and use scalar substitution for narrow ones or small blocks.
#![allow(clippy::too_many_arguments)]
use crate::{zgemm, CTranspose::{self, ConjTrans, NoTrans, Trans}, Layout::ColMajor};
type C = [f64; 2];
const ZERO: C = [0.0, 0.0]; const ONE: C = [1.0, 0.0]; const NEG: C = [-1.0, 0.0];
fn mul(a: C, b: C) -> C { [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] }
fn sub(a: C, b: C) -> C { [a[0] - b[0], a[1] - b[1]] }
fn cabs1(a: C) -> f64 { a[0].abs() + a[1].abs() }
/// Smith division with a shared power-of-two scale to keep the two-term sums in range.
pub(crate) fn div(a: C, b: C) -> C {
    let mag = |z: C| z[0].abs().max(z[1].abs());
    let peak = mag(a).max(mag(b));
    let scale = if peak > f64::MAX / 2. && mag(b) >= f64::MIN_POSITIVE { 0.5 }
        else if peak < f64::MIN_POSITIVE { 2f64.powi(54) } else { 1. };
    let (a,b) = (a.map(|x| x*scale),b.map(|x| x*scale));
    if b[1].abs() <= b[0].abs() { let (r, d) = (b[1] / b[0], b[0] + b[1] * (b[1] / b[0])); [(a[0] + a[1] * r) / d, (a[1] - a[0] * r) / d] }
    else { let (r, d) = (b[0] / b[1], b[0] * (b[0] / b[1]) + b[1]); [(a[0] * r + a[1]) / d, (a[1] * r - a[0]) / d] }
}
/// Panics unless `ld >= max(1, rows)` and `len` covers the minimal LAPACK length of a `rows x cols` operand.
fn chk(f: &str, x: &str, len: usize, ld: usize, rows: usize, cols: usize) {
    assert!(ld >= rows.max(1), "bismuth::{f}: ld{x}={ld} < {}", rows.max(1));
    let need = if rows == 0 || cols == 0 { Some(0) } else { ld.checked_mul(cols - 1).and_then(|v| v.checked_add(rows)) }
        .unwrap_or_else(|| panic!("bismuth::{f}: ld{x}={ld} * {} + {rows} overflows usize", cols - 1));
    assert!(len >= need, "bismuth::{}: {} has {} elements, needs {}", f, x, len, need);
}
/// Independent column groups. Read only the logical columns even if the last slice has a suffix.
fn columns(x: &mut [C], ld: usize, n: usize, width: usize, f: impl Fn(usize, &mut [C]) + Sync) {
    let count = n.div_ceil(width);
    if count <= 1 || crate::pool::threads() == 1 { return f(n, x) }
    let it = std::sync::Mutex::new(x.chunks_mut(width * ld).take(count).enumerate());
    crate::pool::run(count.min(crate::pool::threads()), &|| loop {
        let Some((q, y)) = it.lock().unwrap().next() else { break };
        f(width.min(n - q * width), y)
    })
}
/// Swaps row `k0 + i` with row `piv[i]` in the first `cols` columns, `i` ascending (`rev`: descending).
fn laswp(a: &mut [C], lda: usize, cols: usize, piv: &[usize], k0: usize, rev: bool) {
    let order = |k: usize| if rev { piv.len() - 1 - k } else { k };
    let width = if piv.len() >= 64 && cols >= 64 { 8 } else { cols };
    columns(a, lda, cols, width, |n, x| for col in x.chunks_mut(lda).take(n) {
        for i in (0..piv.len()).map(order) { col.swap(k0 + i, piv[i]) }
    });
}
/// NoTrans solve up to 64 rows. Keep the 16-row leaves, but evaluate each
/// intervening update with the full scalar complex sum for every RHS. The choice
/// never depends on a group's values, width or position (including a 1-column tail).
fn short_left(lower: bool, unit: bool, n: usize, nrhs: usize, a: &[C], lda: usize, b: &mut [C], ldb: usize) {
    if n <= 16 { return trs(&mut Vec::new(), lower, unit, NoTrans, n, nrhs, a, lda, b, ldb) }
    let h = n / 2;
    let (src, dst, k, m) = if lower { (0, h, h, n - h) } else { (h, 0, n - h, h) };
    short_left(lower, unit, k, nrhs, &a[src * (lda + 1)..], lda, &mut b[src..], ldb);
    for col in b.chunks_mut(ldb).take(nrhs) {
        let mut sum = [ZERO; 32];
        for p in 0..k {
            let f = col[src + p];
            for (s, &v) in sum[..m].iter_mut().zip(&a[dst + (src + p) * lda..][..m]) {
                let q = mul(v, f);
                s[0] += q[0]; s[1] += q[1];
            }
        }
        for (y, &s) in col[dst..][..m].iter_mut().zip(&sum) {
            let q = mul(NEG, s);
            y[0] += q[0]; y[1] += q[1];
        }
    }
    short_left(lower, unit, m, nrhs, &a[dst * (lda + 1)..], lda, &mut b[dst..], ldb);
}
/// Untransposed substitution for a few right-hand sides. Forward, it sweeps the columns. Backward, each sum must
/// still run upwards, so it gathers 32 rows of the triangle at a time into `rows` and runs the row sums there.
fn few(rows: &mut Vec<C>, lower: bool, unit: bool, n: usize, nrhs: usize, a: &[C], lda: usize, b: &mut [C], ldb: usize) {
    if lower {
        for x in b.chunks_mut(ldb).take(nrhs) {
            for j in 0..n {
                let col = &a[j * lda..][..n];
                let f = if unit { x[j] } else { div(x[j], col[j]) }; x[j] = f;
                for (y, &v) in x[j + 1..n].iter_mut().zip(&col[j + 1..]) { *y = sub(*y, mul(v, f)) }
            }
        }
        return;
    }
    // An odd number of cache lines from row to row: with a power of two the rows would evict each other.
    let step = (n.div_ceil(4) | 1) * 4;
    if rows.len() < 32 * step { rows.resize(32 * step, ZERO) }
    for start in (0..n).step_by(32).rev() {
        let end = n.min(start + 32);
        for j in start..n {
            for (row, &v) in rows.chunks_mut(step).zip(&a[j * lda..][start..end.min(j + 1)]) { row[j] = v }
        }
        for x in b.chunks_mut(ldb).take(nrhs) {
            for i in (start..end).rev() {
                let row = &rows[(i - start) * step..][..n];
                let v = row[i + 1..].iter().zip(&x[i + 1..n]).fold(x[i], |v, (&t, &y)| sub(v, mul(t, y)));
                x[i] = if unit { v } else { div(v, row[i]) };
            }
        }
    }
}
/// Solves `op(T) X = B` in place, `T` the `n x n` lower (`lower`) or upper triangle of `a`, unit diagonal if `unit`.
/// Precondition (unchecked; callers validate): `n >= 1`, `nrhs >= 1`, `lda >= n`, `ldb >= n`,
/// `a.len() >= (n - 1) * lda + n` and `b.len() >= (nrhs - 1) * ldb + n`. `scratch` is reusable workspace.
pub(crate) fn trs(scratch: &mut Vec<C>, lower: bool, unit: bool, t: CTranspose, n: usize, nrhs: usize, a: &[C], lda: usize, b: &mut [C], ldb: usize) {
    let (nt, fwd) = (t == NoTrans, lower == (t == NoTrans)); // fwd: op(T) is lower triangular, substitute forward
    if nt && n > 32 && nrhs < 4 { return few(scratch, fwd, unit, n, nrhs, a, lda, b, ldb) }
    if n <= 16 || nrhs < 4 {
        let get = |i: usize, j: usize| match t { NoTrans => a[i + j * lda], Trans => a[j + i * lda],
                                                 ConjTrans => [a[j + i * lda][0], -a[j + i * lda][1]] };
        let w = if nrhs >= 128 && n >= 8 { 16 } else { nrhs };
        columns(b, ldb, nrhs, w, |cols, b| {
            let mut cols = b.chunks_mut(ldb).take(cols);
            // Load one triangle element for four independent recurrences. The order
            // of subtractions and each RHS's Smith scaling remain unchanged.
            while cols.len() >= 4 {
                let x = std::array::from_fn::<_, 4, _>(|_| &mut cols.next().unwrap()[..n]);
                for s in 0..n {
                    let i = if fwd { s } else { n - 1 - s };
                    let mut v = x.each_ref().map(|col| col[i]);
                    for j in if fwd { 0..i } else { i + 1..n } {
                        let f = get(i, j);
                        for q in 0..4 { v[q] = sub(v[q], mul(f, x[q][j])) }
                    }
                    for q in 0..4 { x[q][i] = if unit { v[q] } else { div(v[q], get(i, i)) } }
                }
            }
            for col in cols {
                let x = &mut col[..n];
                for s in 0..n {
                    let (i, mut v) = if fwd { (s, x[s]) } else { (n - 1 - s, x[n - 1 - s]) };
                    for j in if fwd { 0..i } else { i + 1..n } { v = sub(v, mul(get(i, j), x[j])) }
                    x[i] = if unit { v } else { div(v, get(i, i)) };
                }
            }
        });
        return;
    }
    if nt && n <= 64 && nrhs >= 64 && crate::pool::threads() > 1 {
        return columns(b, ldb, nrhs, 8, |cols, x| short_left(lower, unit, n, cols, a, lda, x, ldb));
    }
    let n1 = n / 2; // solve block `src` (size `cols`), subtract its product from block `dst` (size `rows`), solve `dst`
    let (src, dst, cols, rows) = if fwd { (0, n1, n1, n - n1) } else { (n1, 0, n - n1, n1) };
    trs(scratch, lower, unit, t, cols, nrhs, &a[src * (lda + 1)..], lda, &mut b[src..], ldb);
    let off = if nt { dst + src * lda } else { src + dst * lda };
    crate::complex::update_rows(scratch, t, rows, nrhs, cols, &a[off..], lda, src, dst, b, ldb, false);
    trs(scratch, lower, unit, t, rows, nrhs, &a[dst * (lda + 1)..], lda, &mut b[dst..], ldb);
}
/// Double-complex LU with partial pivoting of the column-major `m x n` matrix `A`: `A = P L U` in place (`L` unit
/// lower, diagonal not stored; `U` upper). Step `i < min(m, n)` swapped row `i` with row `ipiv[i] >= i` (0-based), the
/// first row of largest `|re| + |im|`. `Err(j)`: `U[j][j]` is exactly zero (the first such `j`); the factorization
/// still completes. Panics on `lda < max(1, m)`, `ipiv.len() < min(m, n)`, or `a` shorter than the minimal length.
pub fn zgetrf(m: usize, n: usize, a: &mut [[f64; 2]], lda: usize, ipiv: &mut [usize]) -> Result<(), usize> {
    let _timer = crate::monitor::enter("zgetrf");
    chk("zgetrf", "a", a.len(), lda, m, n);
    assert!(ipiv.len() >= m.min(n), "bismuth::zgetrf: ipiv has {} elements, needs {}", ipiv.len(), m.min(n));
    if m == 0 || n == 0 { Ok(()) } else { rec(&mut Vec::new(), m, n, a, lda, &mut ipiv[..m.min(n)], &mut true) }
}
fn rec(s: &mut Vec<C>, m: usize, n: usize, a: &mut [C], lda: usize, ipiv: &mut [usize], bounded: &mut bool) -> Result<(), usize> {
    let k = m.min(n);
    if k <= 8 { // unblocked: pivot, swap the panel's rows, scale below the pivot, rank-1 update the panel's rest
        let mut info = Ok(());
        #[cfg(target_arch = "x86_64")]
        let vector = m >= 16 && crate::avx2_fma();
        for j in 0..k {
            let col = &a[j * lda..][..m];
            let (mut p, mut best) = (j, cabs1(col[j]));
            // Long columns: 8 independent max lanes, then the first entry equal to the maximum. z sums x - x, so it
            // stays 0 only when every magnitude is finite; otherwise (inf, overflow, NaN) the serial scan below runs.
            let mut z = f64::NAN;
            if m - j >= 32 {
                let (mut v, mut s, w) = ([best; 8], [0.; 8], col[j..].chunks_exact(8));
                let r = w.remainder(); // folded in after the lanes, so all eight lanes stay packed in the loop
                #[expect(clippy::eq_op, reason = "Accumulate NaN for nonfinite magnitudes without branching in the packed lanes.")]
                for w in w {
                    for l in 0..8 { let x = cabs1(w[l]); v[l] = if x > v[l] { x } else { v[l] }; s[l] += x - x }
                }
                let r = r.iter().map(|&x| cabs1(x));
                let mx = IntoIterator::into_iter(v).chain(r.clone()).fold(v[0], |m, x| if x > m { x } else { m });
                #[expect(clippy::eq_op, reason = "Apply the same nonfinite check to the remainder.")]
                let finite_sum = IntoIterator::into_iter(s).chain(r.map(|x| x - x)).sum();
                z = finite_sum;
                if z == 0. { best = mx; p = col.iter().skip(j).position(|&x| cabs1(x) == mx).unwrap() + j }
            }
            let mut finite = z == 0. || best.is_finite();
            for (i, &v) in col.iter().enumerate().skip(if z == 0. { m } else { j + 1 }) {
                let mag = cabs1(v);
                finite &= mag.is_finite();
                if mag > best || (best.is_infinite() && mag.is_infinite()
                    && cabs1(v.map(|x| x * 0.5)) > cabs1(col[p].map(|x| x * 0.5))) {
                    (p, best) = (i, mag);
                }
            }
            ipiv[j] = p;
            if p != j { for c in 0..n { a.swap(j + c * lda, p + c * lda) } }
            let panel = &mut a[j * lda..];
            let (col, trailing) = panel.split_at_mut(lda.min(panel.len()));
            let (d, below) = (col[j], &mut col[j + 1..m]);
            if d == ZERO { *bounded = false; info = info.and(Err(j)) }
            // Pivoting bounds every component by best. With a normal pivot and that
            // upper bound, every Smith division uses scale 1. The numerator is at most
            // best up to rounding, and |den| >= max(|d.re|, |d.im|) >= best/2.
            // Thus L stays small even after row swaps. Any exception revokes this
            // bound for the rest of the factorization, so narrow rechecks its inputs.
            else if finite && best <= f64::MAX / 2. && d[0].abs().max(d[1].abs()) >= f64::MIN_POSITIVE {
                if d[1].abs() <= d[0].abs() {
                    let r = d[1] / d[0];
                    let den = d[0] + d[1] * r;
                    for v in &mut *below { *v = [(v[0] + v[1] * r) / den, (v[1] - v[0] * r) / den] }
                } else {
                    let r = d[0] / d[1];
                    let den = d[0] * r + d[1];
                    for v in &mut *below { *v = [(v[0] * r + v[1]) / den, (v[1] * r - v[0]) / den] }
                }
            } else { *bounded = false; for v in &mut *below { *v = div(*v, d) } }
            for c in trailing.chunks_mut(lda).take(n - 1 - j) {
                let f = c[j];
                let out = &mut c[j+1..m];
                #[cfg(target_arch = "x86_64")]
                let copied = if vector {
                    // SAFETY: AVX2 and FMA checked above. Rows match and come from disjoint columns.
                    unsafe { crate::ukr::bismuth_ukr_c64_2x1_sub(out, below, f) }
                    out.len() / 2 * 2
                } else { 0 };
                #[cfg(not(target_arch = "x86_64"))]
                let copied = 0;
                for (x, &l) in out[copied..].iter_mut().zip(&below[copied..]) { *x = sub(*x, mul(l, f)) }
            }
        }
        return info;
    }
    let n1 = (k / 2 / 8 * 8).max(8); // split on min(m, n), so n1 < m and n1 < n
    let n1 = if crate::pool::threads() > 1 { n1.min(if k <= 512 { 64 } else { 128 }) } else { n1 };
    let n2 = n - n1; // A = [A11 A12; A21 A22] with A11 n1 x n1
    let (l, r) = a.split_at_mut(n1 * lda);
    let e1 = rec(s, m, n1, l, lda, &mut ipiv[..n1], bounded);
    if n1 <= 64 && n2 >= 64 && crate::pool::threads() > 1 {
        let piv = &ipiv[..n1];
        columns(r, lda, n2, 8, |cols, x| {
            for col in x.chunks_mut(lda).take(cols) { for (i, &p) in piv.iter().enumerate() { col.swap(i, p) } }
            short_left(true, true, n1, cols, l, lda, x, lda);
        });
    } else {
        laswp(r, lda, n2, &ipiv[..n1], 0, false);
        trs(s, true, true, NoTrans, n1, n2, l, lda, r, lda);
    }
    crate::complex::update_rows(s, NoTrans, m-n1, n2, n1, &l[n1..], lda, 0, n1, r, lda, *bounded);
    let e2 = rec(s, m - n1, n2, &mut r[n1..], lda, &mut ipiv[n1..], bounded).map_err(|j| j + n1);
    for p in &mut ipiv[n1..] { *p += n1 }
    laswp(l, lda, n1, &ipiv[n1..], n1, false);
    e1.and(e2)
}
/// Solves `op(A) X = B` (`op` = as stored, transposed or conjugate-transposed) with the `n x n` factorization from
/// [`zgetrf`]; `B` is `n x nrhs`, `X` overwrites it. Checks both leading dimensions, then returns on empty solves
/// (`n == 0` or `nrhs == 0`). Otherwise panics unless `a`, `ipiv` (`>= n`) and `b` cover their minimal lengths.
pub fn zgetrs(trans: crate::CTranspose, n: usize, nrhs: usize, a: &[[f64; 2]], lda: usize, ipiv: &[usize], b: &mut [[f64; 2]], ldb: usize) {
    let _timer = crate::monitor::enter("zgetrs");
    chk("zgetrs", "a", a.len(), lda, n, if nrhs == 0 { 0 } else { n });
    chk("zgetrs", "b", b.len(), ldb, n, nrhs);
    if n == 0 || nrhs == 0 { return }
    assert!(ipiv.len() >= n, "bismuth::zgetrs: ipiv has {} elements, needs {n}", ipiv.len());
    assert!(ipiv[..n].iter().enumerate().all(|(i,&p)| (i..n).contains(&p)), "invalid zgetrs pivot");
    let nt = trans == NoTrans; // NoTrans: P^T B, L, U; otherwise op(U), op(L), then P
    if nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, false) }
    let mut s = Vec::new();
    for d in if nt { [true, false] } else { [false, true] } { trs(&mut s, d, d, trans, n, nrhs, a, lda, b, ldb) } // (lower, unit)
    if !nt { laswp(b, ldb, nrhs, &ipiv[..n], 0, true) }
}
/// Inverts `A` in place from the `n x n` factorization `A = P L U` of [`zgetrf`] (LAPACK `zgetri`): `U` is inverted by
/// recursive diagonal bisection, then `X L = U^-1` is solved by column blocks right to left (block update by [`zgemm`],
/// recursive unit triangular solve) and the column swaps are undone. Only rows `0..n` of the first `n` columns are written.
/// `Err(j)`: `U[j][j]` is exactly zero (the first such `j`); `A` is then unchanged.
/// Panics on `lda < max(1, n)`, `a` shorter than the minimal LAPACK length, `ipiv.len() < n` or `ipiv[i]` outside `i..n`.
pub fn zgetri(n: usize, a: &mut [[f64; 2]], lda: usize, ipiv: &[usize]) -> Result<(), usize> {
    let _timer = crate::monitor::enter("zgetri");
    chk("zgetri", "a", a.len(), lda, n, n);
    assert!(ipiv.len() >= n, "bismuth::zgetri: ipiv has {} elements, needs {n}", ipiv.len());
    if let Some(i) = (0..n).find(|&i| ipiv[i] < i || ipiv[i] >= n) { panic!("bismuth::zgetri: ipiv[{i}]={} outside {i}..{n}", ipiv[i]) }
    if let Some(j) = (0..n).find(|&j| a[j + j * lda] == ZERO) { return Err(j) }
    if n == 0 { return Ok(()) }
    ztrtri(&mut Vec::new(), n, a, lda);
    let nb = (n / 4 / 32 * 32).clamp(64, 1024).min(n); // W = strict lower of L's column block, rows j..n, ld n
    let mut w = vec![ZERO; n * nb];
    let mut j = (n - 1) / nb * nb;
    loop { // X[:, j..j+jb] = (U^-1[:, j..j+jb] - X[:, j+jb..] L[j+jb.., j..j+jb]) L[j..j+jb, j..j+jb]^-1
        let jb = nb.min(n - j);
        let tile = 8.min(jb);
        let chunks = a[j * lda..].chunks_mut(tile*lda).zip(w.chunks_mut(tile*n))
            .enumerate().take(jb.div_ceil(tile));
        let jobs = std::sync::Mutex::new(chunks);
        let threads = if n*jb >= 1<<17 { crate::pool::threads().min(jb.div_ceil(tile)) } else { 1 };
        crate::pool::run(threads, &|| loop {
            let Some((q,(cols, buf))) = jobs.lock().unwrap().next() else { break };
            for (p,(col, dst)) in cols.chunks_mut(lda).zip(buf.chunks_mut(n)).take(jb-q*tile).enumerate() {
                let i = j + q*tile + p + 1;
                dst[i..].copy_from_slice(&col[i..n]);
                col[i..n].fill(ZERO);
            }
        });
        let (l, r) = a.split_at_mut(if j + jb == n { a.len() } else { (j + jb) * lda });
        if j + jb < n { zgemm(ColMajor, NoTrans, NoTrans, n, jb, n - j - jb, NEG, r, lda, &w[j + jb..], n, ONE, &mut l[j * lda..], lda) }
        trsm_rlu(n, jb, &mut l[j * lda..], lda, &w[j..], n);
        if j == 0 { break }
        j -= nb;
    }
    if n >= 512 && crate::pool::threads() > 1 {
        // Replay the reverse permutation on independent row strips. Workers
        // take disjoint slices of every column, including the last short strip.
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
        for j in (0..n - 1).rev() {
            let p = ipiv[j];
            if p != j {
                let (lo, hi) = a.split_at_mut(p * lda);
                lo[j * lda..][..n].swap_with_slice(&mut hi[..n]);
            }
        }
    }
    Ok(())
}
// x contains D live columns of m rows; the last h-row strip may be short.
fn row_solve<const D: usize>(m: usize, h: usize, x: &mut [C], ldx: usize, t: &[C], ldt: usize) {
    let mut cols = x.chunks_mut(ldx);
    let chunks = std::array::from_fn::<_,D,_>(|_| cols.next().unwrap()[..m].chunks_mut(h));
    let jobs = std::sync::Mutex::new(chunks);
    crate::pool::run(m.div_ceil(h).min(crate::pool::threads()), &|| {
        let mut strip = vec![ZERO; D*h];
        loop {
            let rows = {
                let mut lock = jobs.lock().unwrap();
                if lock[0].len() == 0 { break }
                lock.each_mut().map(|col| col.next().unwrap())
            };
            let live = rows[0].len();
            for (col, row) in strip.chunks_mut(h).zip(&rows) { col[..live].copy_from_slice(row) }
            trsm_rlu(live, D, &mut strip, h, t, ldt);
            for (row, col) in IntoIterator::into_iter(rows).zip(strip.chunks(h)) { row.copy_from_slice(&col[..live]) }
        }
    });
}
/// Solves `X T = B` in place, `X`/`B` `m x n` in `x`, `T` the unit lower `n x n` triangle of `t` (strict part read).
/// Recursion: solve the right half, subtract `X2 T21` from the left half by [`zgemm`], solve the left half.
fn trsm_rlu(m: usize, n: usize, x: &mut [C], ldx: usize, t: &[C], ldt: usize) {
    // Keep an entire subtree on the worker. At most 112 scalar stages (growth
    // < 8 each) and 15 three-product updates (growth < 1024 each) preserve
    // the full-width 3M choice. Every real dot has at most 64 terms.
    if matches!(n,64|80|96|128) && (256..=2048).contains(&m) && crate::pool::threads() > 1
        && crate::avx2_fma()
        && (0..n-1).all(|j| t[j*ldt..][j+1..n].iter().flatten().all(|v| v.abs() <= 2.))
        && x.chunks(ldx).take(n).all(|c| c[..m].iter().flatten().all(|v| v.abs() <= 1e75)) {
        let h = if m / 64 < crate::pool::threads() { 32 } else { 64 };
        let solve = match n { 128 => row_solve::<128>, 96 => row_solve::<96>, 80 => row_solve::<80>, _ => row_solve::<64> };
        return solve(m, h, x, ldx, t, ldt);
    }
    if n == 8 && m >= 512 && crate::pool::threads() > 1 {
        // Columns are sequential in a right solve, but each row is independent.
        // Hand out whole groups of eight short column slices, preserving the
        // scalar recurrence and keeping all eight columns resident in L1.
        let mut cols = x.chunks_mut(ldx);
        let chunks = std::array::from_fn::<_,8,_>(|_| cols.next().unwrap()[..m].chunks_mut(128));
        let jobs = std::sync::Mutex::new(chunks);
        return crate::pool::run(m.div_ceil(128).min(crate::pool::threads()), &|| loop {
            let mut rows = {
                let mut lock = jobs.lock().unwrap();
                if lock[0].len() == 0 { break }
                lock.each_mut().map(|col| col.next().unwrap())
            };
            for c in (0..7).rev() {
                let (l,r) = rows.split_at_mut(c+1);
                for (col,&f) in r.iter().zip(&t[c*ldt+c+1..][..7-c]) {
                    for (y,&v) in l[c].iter_mut().zip(col.iter()) { *y = sub(*y,mul(v,f)); }
                }
            }
        });
    }
    if n <= 8 { // X[:, c] -= sum_{k > c} X[:, k] T[k, c], columns as disjoint contiguous slices
        for c in (0..n.saturating_sub(1)).rev() { let (lo, hi) = x.split_at_mut((c + 1) * ldx);
            let xc = &mut lo[c * ldx..][..m];
            for k in c + 1..n { let (f, xk) = (t[k + c * ldt], &hi[(k - c - 1) * ldx..][..m]);
                for (y, &v) in xc.iter_mut().zip(xk) { *y = sub(*y, mul(v, f)) } } }
        return;
    }
    let n1 = (n / 2 / 8 * 8).max(8);
    let (l, r) = x.split_at_mut(n1 * ldx);
    trsm_rlu(m, n - n1, r, ldx, &t[n1 * (ldt + 1)..], ldt);
    zgemm(ColMajor, NoTrans, NoTrans, m, n1, n - n1, NEG, r, ldx, &t[n1..], ldt, ONE, l, ldx);
    trsm_rlu(m, n1, l, ldx, t, ldt);
}
/// `u v d` in the order that keeps the product of the first two in range, as in `lu.rs`.
fn scaled_product(u: C, v: C, d: C) -> C {
    let mag = |z: C| z[0].abs().max(z[1].abs());
    let (small, large) = if mag(u) < mag(v) { (u, v) } else { (v, u) };
    if mag(d) < mag(small) { mul(mul(d, large), small) } else if mag(d) > mag(large) { mul(mul(d, small), large) } else { mul(mul(u, v), d) }
}
/// Inverts the upper triangle of the `n x n` block in place (non-unit); the strict lower part stays. Recursion: invert
/// `U22`, `U12 := -U12 U22^-1` by [`zgemm`] on zero-padded copies, `U12 := U11^-1 U12` by [`trs`], then invert `U11`.
fn ztrtri(s: &mut Vec<C>, n: usize, a: &mut [C], lda: usize) {
    if n <= 8 { // column j: U^-1[i][j] = -(sum_{l=i..j} U^-1[i][l] U[l][j]) / U[j][j], i ascending in place
        for j in 0..n {
            let d = div(ONE, a[j + j * lda]);
            a[j + j * lda] = d;
            for i in 0..j {
                let s = (i..j).fold(ZERO, |acc, l| sub(acc, scaled_product(a[i + l * lda], a[l + j * lda], d)));
                a[i + j * lda] = s;
            }
        }
        return;
    }
    let n1 = (n / 2 / 8 * 8).max(8);
    let n2 = n - n1;
    let (l, r) = a.split_at_mut(n1 * lda);
    ztrtri(s, n2, &mut r[n1..], lda);
    if !crate::complex::inplace_upper(n1, n2, r, lda) {
        s.clear(); s.reserve(n1 * n2);
        let mut t = vec![ZERO; n2 * n2]; // U12 and upper U22^-1 copied out
        for j in 0..n2 { s.extend_from_slice(&r[j * lda..][..n1]); t[j * n2..][..=j].copy_from_slice(&r[n1 + j * lda..][..=j]) }
        crate::complex::neg_upper(n1, n2, s, &t, r, lda);
    }
    trs(s, false, false, NoTrans, n1, n2, l, lda, r, lda);
    ztrtri(s, n1, l, lda);
}

#[test]
fn right_solve_preserves_global_range_and_minimum_pitch() {
    for (m,n,huge) in [(512,64,false),(512,64,true),(1024,128,false),(2048,128,true),(2112,128,false),(301,64,false),(321,80,false),(417,96,false),(479,128,true)] {
        let (ld, dt, h) = (m+3, n+5, n/2);
        let mut t = vec![[f64::NAN;2]; (n-1)*dt+n];
        for j in 0..n { t[j*dt..][j+1..n].fill(ZERO) }
        t[h] = ONE;
        let mut x = vec![[-0.;2]; (n-1)*ld+m];
        for i in 0..m { x[i+h*ld] = [1.+i as f64,1e-20]; x[i+3*ld] = [0.25,i as f64] }
        // A split in the middle of this dot would lose its last unit.
        for (k,v) in [(h+1,2f64.powi(55)),(h+h/2,-2f64.powi(55)),(h+h/2+1,1.)] {
            t[dt+k] = ONE;
            x[k*ld..][..m].fill([v,0.]);
        }
        if huge { x[m-1+h*ld] = [f64::MAX/4.,0.] }
        let mut reference = x.clone();
        let (l,r) = reference.split_at_mut(h*ld);
        trsm_rlu(m,h,r,ld,&t[h*(dt+1)..],dt);
        zgemm(ColMajor,NoTrans,NoTrans,m,h,h,NEG,r,ld,&t[h..],dt,ONE,l,ld);
        trsm_rlu(m,h,l,ld,&t,dt);
        trsm_rlu(m,n,&mut x,ld,&t,dt);
        for (u,v) in x.iter().zip(reference) { assert_eq!(u.map(f64::to_bits),v.map(f64::to_bits)) }
        assert_eq!(x[ld][0], -1.);
        if huge { assert_eq!(x[0][1], -1e-20) }
    }
}

#[test]
fn scaled_division_and_bad_pivot() {
    let mut col = [[1e308,1e308];2];
    zgetrf(2,1,&mut col,2,&mut [0]).unwrap();
    assert_eq!(col[1],[1.,0.]);
    zgetri(1,&mut col,1,&[0]).unwrap();
    assert_eq!(col[0],[5e-309,-5e-309]);
    let mut b = [[1.,0.],[2.,0.],[3.,0.]];
    let orig = b;
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
        zgetrs(NoTrans,2,1,&[[1.,0.];4],2,&[2,1],&mut b,3)));
    assert!(err.is_err());
    assert_eq!(b,orig);
}

#[test]
fn short_left_keeps_small_final_column() {
    for n in [32, 63, 64] {
        let (cols, ld, h) = (129, n + 3, n / 2);
        let piv = (0..n).collect::<Vec<_>>();
        let (e, big) = (2f64.powi(-55), f64::MAX / 4.);
        for (src, dst) in [(0, h), (h, 0)] {
            let mut a = vec![ZERO; ld * (n - 1) + n];
            for i in 0..n { a[i * (ld + 1)] = ONE }
            a[src * ld + dst] = ONE;
            let mut b = vec![ZERO; ld * (cols - 1) + n];
            b[src] = [big, 0.];
            b[(cols - 1) * ld + src] = [1., e];
            b[n] = [3., 4.];
            zgetrs(NoTrans, n, cols, &a, ld, &piv, &mut b, ld);
            assert_eq!(b[dst], [-big, 0.]);
            assert_eq!(b[(cols - 1) * ld + dst], [-1., -e]);
            assert_eq!(b[n], [3., 4.]);
        }
    }
}

#[test]
fn padded_parallel_solves_keep_the_full_update_range() {
    let (n, cols, ld) = (128, 132, 131);
    let mut a = vec![ZERO; ld * (n - 1) + n];
    for i in 0..n { a[i * (ld + 1)] = ONE }
    a[64] = ONE;
    let (e, h) = (2f64.powi(-55), f64::MAX / 4.);
    let piv = (0..n).collect::<Vec<_>>();
    for op in [NoTrans, Trans, ConjTrans] {
        let (src, dst) = if op == NoTrans { (0, 64) } else { (64, 0) };
        let mut b = vec![ZERO; ld * (cols - 1) + n];
        b[src] = [1., e];
        b[(cols - 1) * ld + src] = [h, 0.];
        b[n] = [3., 4.];
        zgetrs(op, n, cols, &a, ld, &piv, &mut b, ld);
        assert_eq!(b[dst], [-1., -e]);
        assert_eq!(b[(cols - 1) * ld + dst], [-h, 0.]);
        assert_eq!(b[n], [3., 4.]);
        let swaps = vec![n - 1; n];
        let saved = b.clone();
        laswp(&mut b, ld, cols, &swaps, 0, false);
        assert_eq!(b[0], saved[n - 1]);
        laswp(&mut b, ld, cols, &swaps, 0, true);
        assert!(b == saved);
    }
    let mut x = vec![ZERO; (cols + 1) * n - 1];
    x[64 * (cols + 1)] = [1., e];
    x[64 * (cols + 1) + cols - 1] = [h, 0.];
    trsm_rlu(cols, n, &mut x, cols + 1, &a, ld);
    assert_eq!(x[0], [-1., -e]);
    assert_eq!(x[cols - 1], [-h, 0.]);
}

#[test]
fn grouped_and_scalar_columns_agree() {
    let (n, cols, ld) = (15, 131, 18);
    let mut a = vec![[-0.03125, 0.1]; ld * (n - 1) + n];
    for i in 0..n { a[i * (ld + 1)] = [1., -0.75] }
    let piv = vec![n - 1; n];
    for op in [NoTrans, Trans, ConjTrans] {
        let mut b: Vec<_> = (0..ld * (cols - 1) + n).map(|i| [i as f64, 0.3]).collect();
        let mut single = b.clone();
        for col in single.chunks_mut(ld) { zgetrs(op, n, 1, &a, ld, &piv, col, ld) }
        zgetrs(op, n, cols, &a, ld, &piv, &mut b, ld);
        assert!(b == single);
    }
}

#[test]
fn few_right_hand_sides_match_the_row_loop() {
    let mut seed = 1u64;
    // Small values, mostly zeros of both signs.
    let mut z = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); [0., -0., 0., -0., 0., -0., 1., -1.][(seed >> 61) as usize] };
    for (n, lower, unit) in [33, 40, 70].into_iter().flat_map(|n| [(n, true, true), (n, true, false), (n, false, true), (n, false, false)]) {
        let (ld, nrhs) = (n + 3, 1 + n % 3);
        let a: Vec<C> = (0..ld * n).map(|i| if i % (ld + 1) == 0 { [1., -0.] } else { [z(), z()] }).collect();
        let mut b: Vec<C> = (0..ld * nrhs).map(|_| [z(), z()]).collect();
        let mut want = b.clone();
        for x in want.chunks_mut(ld) { for s in 0..n {
                let i = if lower { s } else { n - 1 - s };
                let v = (if lower { 0..i } else { i + 1..n }).fold(x[i], |v, j| sub(v, mul(a[i + j * ld], x[j])));
                x[i] = if unit { v } else { div(v, a[i * (ld + 1)]) };
        } }
        trs(&mut Vec::new(), lower, unit, NoTrans, n, nrhs, &a, ld, &mut b, ld);
        assert!(b.iter().flatten().map(|v| v.to_bits()).eq(want.iter().flatten().map(|v| v.to_bits())), "{n} {lower} {unit}");
    }
}

#[test]
fn pivot_ties_and_smith_scales() {
    let (tiny, small, h) = (f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX);
    for d in [[1., -2.], [3., 1.], [-tiny, tiny], [small, -tiny], [h * 0.5, 0.], [h, h]] {
        let v = [d[1], -d[0]];
        let mut a = [d, v, [0., 0.]];
        let mut piv = [2];
        zgetrf(3, 1, &mut a, 17, &mut piv).unwrap();
        assert_eq!(piv, [0]);
        assert_eq!(a[1].map(f64::to_bits), div(v, d).map(f64::to_bits));
    }
    let mut a = [[h, h * 0.25], [h * 0.75, h], [h, h * 0.75]];
    let mut piv = [0];
    zgetrf(3, 1, &mut a, 3, &mut piv).unwrap();
    assert_eq!(piv, [1]);
}

#[test]
fn narrow_multiplier_bound() {
    // At the first recursive split the trailing update has 72 rows and eight columns.
    let (m, n, ld) = (80, 16, 83);
    for (d, expected) in [(2.,true), (0.,false), (f64::from_bits(1),false),
                          (f64::MAX,false), (f64::INFINITY,false), (f64::NAN,false)] {
        let mut a = vec![[f64::NAN; 2]; (n-1)*ld+m];
        for (j, col) in a.chunks_mut(ld).enumerate() {
            col[..m].fill(ZERO);
            col[j] = [8.,0.];
        }
        a[0] = [d,0.];
        a[m-1] = [d*0.5,0.];
        a[8*ld] = [4.,0.];
        let mut bounded = true;
        let result = rec(&mut Vec::new(), m, n, &mut a, ld, &mut [0;16], &mut bounded);
        assert_eq!(bounded, expected);
        if d == 0. { assert_eq!(result, Err(0)) }
        if expected {
            assert_eq!(result, Ok(()));
            assert_eq!(a[8*ld+m-1], [-0.25,0.]);
        }
        for col in a.chunks(ld) { assert!(col[m..].iter().flatten().all(|v| v.is_nan())) }
    }
}

#[test]
fn inverse_entries_in_range_survive_their_products() {
    // As in `lu.rs`: the product of the first two factors of an entry leaves the range, the entry does not.
    for (x,y,z,want) in [(1e150,1e-200,1e-150,-1e-200), (1e-300,1e100,1e200,-1e200)] { for turn in [[1.,0.],[0.,1.]] {
        let mut a = [[x,0.],ZERO,mul([y,0.],turn),[z,0.]];
        zgetri(2,&mut a,2,&[0,1]).unwrap();
        let got = mul(a[2],[turn[0],-turn[1]]);
        assert!((got[0]/want-1.).abs() < 1e-14 && got[1].abs() <= 1e-14*want.abs(), "{a:?}");
    } }
}
