use super::*;
use crate::pool;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

fn bad_gemv(name: Routine, order: c_int, trans: c_int, m: BlasInt, n: BlasInt,
    ld: BlasInt, ix: BlasInt, iy: BlasInt) -> bool {
    let (m, n) = row_major_pair(order, m, n);
    invalid(name, &[(0, layout(order).is_none()), (1, operation(trans).is_none()),
        (2, m < 0), (3, n < 0), (6, ld < m.max(1)), (8, ix == 0), (11, iy == 0)])
}

/// `wide_sum` can only answer `None` if `start`, `f` or a number of its pairs is not finite, but it is slow to reach the
/// pair. This finds such a number fast among the pairs that `pair` gives for `places`. The next row of Y often has it in
/// the same place, which `seen` keeps.
pub(super) fn hopeless<T: Scalar>(start: T, f: T, mut places: Range<usize>, seen: &AtomicUsize, pair: impl Fn(usize) -> Option<(T, T)>) -> bool {
    let bad = |v: T| v.add(v.neg()) != T::default();
    if bad(start) || bad(f) { return true }
    let spoils = |j: usize| pair(j).is_some_and(|(a, x)| bad(a) || bad(x));
    let last = seen.load(Relaxed);
    if places.contains(&last) && spoils(last) { return true }
    places.find(|&j| spoils(j)).map(|j| seen.store(j, Relaxed)).is_some()
}

/// `y = alpha op(A) x + beta y`, where the element (i, j) of op(A) is at `first + i * rs + j * cs` and `rs` or `cs` is one.
/// Elements with `j > i + right` or `i > j + down` are not read.
/// # Safety
/// The other elements and the vectors are live; `y` need not be initialized when `beta` is zero.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matrix_vector<T: Scalar>(
    m: BlasInt, n: BlasInt, alpha: T, beta: T, a: *const T, (first, rs, cs): (usize, usize, usize), (right, down): (usize, usize),
    x: *const T, ix: BlasInt, y: *mut T, iy: BlasInt, conjugate: bool,
) {
    let zero = T::default();
    if alpha == zero && beta == T::ONE { return }
    let Some(vy) = Vector::new(m, y, iy) else { return };
    let vx = if alpha == zero { None } else { Vector::new(n, x, ix) };
    if alpha != zero && (vx.is_none() || !readable(a)) { return }
    if beta != T::ONE {
        // SAFETY: Y's live cells are writable and initialized only when beta is nonzero.
        for i in vy.indices() { unsafe {
            let p = y.add(i);
            p.write_unaligned(if beta == zero { zero } else { beta.mul(p.read_unaligned()) });
        } }
    }
    let Some(vx) = vx else { return };
    let ((x, sx), (y, sy)) = (vx.line(x), vy.line_mut(y));
    let element = |i: usize, j: usize| a.wrapping_add(first + i * rs + j * cs);
    let near = |k: usize, before: usize, after: usize, within: Range<usize>| {
        let start = within.start.max(k.saturating_sub(before));
        start..within.end.min(k.saturating_add(after).saturating_add(1)).max(start)
    };
    // SAFETY: only live elements of A and X are addressed.
    let row = |i: usize| unsafe {
        let part = near(i, down, right, 0..vx.len);
        let (a, x) = ((element(i, part.start), cs as isize), (x.wrapping_offset(part.start as isize * sx), sx));
        if conjugate { sum(zero, part.len(), a, x, |a, x| a.conj().mul(x)) } else { sum(zero, part.len(), a, x, T::mul) }
    };
    // With `alpha` first, or with it last, products can leave the range of the numbers though the result is in it.
    let seen = AtomicUsize::new(0);
    let wide = |i: usize, old: T| {
        // SAFETY: as in `row`.
        let pair = |j: usize| unsafe { (element(i, j).read_unaligned(), x.offset(j as isize * sx).read_unaligned()) };
        let part = near(i, down, right, 0..vx.len);
        if hopeless(old, alpha, part.clone(), &seen, |j| Some(pair(j))) { return None }
        wide_sum(old, alpha, part.map(pair).map(|(a, x)| (if conjugate { a.conj() } else { a }, x)))
    };
    let huge = { let [a, b] = alpha.pair(); a.abs().max(b.abs()) > 1e15 };
    // Each loop runs along the adjacent elements of A.
    // SAFETY: only live elements of A, X and Y are addressed, and `sums` holds one number for each row of a part.
    let rows = |rows: Range<usize>| unsafe {
        if cs == 1 {
            for i in rows {
                let p = y.offset(i as isize * sy);
                let (old, sum) = (p.read_unaligned(), row(i));
                let new = old.add(alpha.mul(sum));
                p.write_unaligned(if new.add(new.neg()) != zero || huge && sum.lost() { wide(i, old).unwrap_or(new) } else { new });
            }
            return
        }
        let mut sums = vec![zero; rows.len().min(2048)];
        for start in rows.clone().step_by(2048) {
            let rows = start..rows.end.min(start + 2048);
            let sums = &mut sums[..rows.len()];
            for (i, sum) in rows.clone().zip(&mut *sums) { *sum = y.offset(i as isize * sy).read_unaligned() }
            // Four columns of a matrix without a band go together, unless the products of one lose digits.
            let whole = right.min(down) == usize::MAX;
            let kept = |j: usize| { let x = x.offset(j as isize * sx).read_unaligned(); let f = alpha.mul(x); (x == zero || !f.lost()).then_some(f) };
            let mut columns = rows.start.saturating_sub(down)..vx.len.min(rows.end.saturating_add(right));
            while let Some(j) = columns.next() {
                let part = near(j, right, down, rows.clone());
                let to = &mut sums[part.start - rows.start..][..part.len()];
                if whole && columns.len() > 2 {
                    if let [Some(f0), Some(f1), Some(f2), Some(f3)] = [j, j + 1, j + 2, j + 3].map(kept) {
                        add_four(to.len(), [f0, f1, f2, f3], conjugate, [0, 1, 2, 3].map(|k| element(part.start, j + k)), to.as_mut_ptr());
                        columns.nth(2);
                        continue
                    }
                }
                let (x, a) = (x.offset(j as isize * sx).read_unaligned(), element(part.start, j));
                let factor = alpha.mul(x);
                if x == zero || !factor.lost() { add_scaled(to.len(), factor, conjugate, (a, 1), (to.as_mut_ptr(), 1)); continue }
                for (k, to) in to.iter_mut().enumerate() {
                    let a = a.add(k).read_unaligned();
                    *to = to.add(alpha.mul(if conjugate { a.conj() } else { a }.mul(x)));
                }
            }
            for (i, &sum) in rows.zip(&*sums) {
                let p = y.offset(i as isize * sy);
                p.write_unaligned(if sum.add(sum.neg()) != zero { wide(i, p.read_unaligned()).unwrap_or(sum) } else { sum });
            }
        }
    };
    // Threads take whole rows, of which each has the same result in any split, but not parts of short columns.
    let cells = vy.len.saturating_mul(vx.len.min(right.saturating_add(down).saturating_add(1)));
    let threads = if cells < 1 << 18 { 1 } else { pool::threads() };
    let step = if threads == 1 { vy.len } else if cs == 1 { vy.len.div_ceil(4 * threads) } else { vy.len.div_ceil(threads).max(256) };
    let (rows, next) = (Shared(&rows), AtomicUsize::new(0));
    pool::run(threads.min(vy.len.div_ceil(step)), &|| loop {
        let start = next.fetch_add(step, Relaxed);
        if start >= vy.len { break }
        rows.get()(start..vy.len.min(start + step));
    });
}

struct Shared<'a, F>(&'a F);
impl<'a, F> Shared<'a, F> { fn get(&self) -> &'a F { self.0 } }
// SAFETY: only `matrix_vector` uses this. Its threads read A and X and write different elements of Y, and all end before it does.
unsafe impl<F> Sync for Shared<'_, F> {}

macro_rules! gemv {
    ($t:ty, $mode:ident, $cblas:ident, $fortran:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, trans: c_int, m: BlasInt, n: BlasInt, al: scalar_type!($mode, $t),
            a: *const $t, ld: BlasInt, x: *const $t, ix: BlasInt, be: scalar_type!($mode, $t), y: *mut $t, iy: BlasInt,
        ) {
            ffi(|| {
                if bad_gemv(const { routine(stringify!($cblas)) }, order, trans, m, n, ld, ix, iy) { return }
                let (Some((rs, cs)), Some((transpose, conjugate))) = (matrix::<$t>(order, m, n, ld), operation(trans)) else { return };
                let (m, n, rs, cs) = if transpose { (n, m, cs, rs) } else { (m, n, rs, cs) };
                let (alpha, beta) = (scalar!($mode, al), scalar!($mode, be));
                // SAFETY: the stored matrix extent was checked; only logical elements are addressed.
                unsafe { matrix_vector(m, n, alpha, beta, a, (0, rs, cs), (usize::MAX, usize::MAX), x, ix, y, iy, conjugate) }
            });
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            trans: *const c_char, m: *const BlasInt, n: *const BlasInt, al: *const $t, a: *const $t, ld: *const BlasInt,
            x: *const $t, ix: *const BlasInt, be: *const $t, y: *mut $t, iy: *const BlasInt,
        ) {
            ffi(|| {
                if ![m, n, ld, ix, iy].into_iter().all(given) { return }
                // SAFETY: Fortran caller provides the flag, dimension, and increment pointers.
                let (m, n, ld, ix, iy, trans) = unsafe { (*m, *n, *ld, *ix, *iy, f_blas_tr(rd_ch(trans)).unwrap_or(0)) };
                if bad_gemv(const { routine(stringify!($fortran)) }, 102, trans, m, n, ld, ix, iy) { return }
                if m <= 0 || n <= 0 { return }
                let (al, be) = (forward!($mode, al), forward!($mode, be));
                // SAFETY: operands are passed through to the validated column-major CBLAS entry point.
                unsafe { $cblas(102, trans, m, n, al, a, ld, x, ix, be, y, iy) }
            });
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four columns per pass give the bits of one column after the other.
    #[test]
    fn four_columns_match_single_columns() {
        fn run<T: Scalar>(conjugate: bool) {
            let (m, n) = (7, 11);
            let value = |k: usize| T::new([0, 1].map(|p| if (k + p) % 5 == 0 { if k % 2 == 0 { 0.0 } else { -0.0 } } else { ((k * 7 + p * 3) % 13) as f64 * 0.3 - 1.7 }));
            let mut a: Vec<T> = (0..m * n).map(value).collect();
            let (mut x, mut y): (Vec<T>, Vec<T>) = ((0..n).map(|k| value(k + 2)).collect(), (0..m).map(|k| value(k + 4)).collect());
            let alpha = T::new([0.7, 0.0]);
            // The factor of column 5 loses digits. Nothing else reaches row 6, so the loss would show.
            for j in 0..n { a[j * m + 6] = T::default() }
            (x[5], a[5 * m + 6], y[6]) = (T::new([1e-310, 0.0]), T::new([1e300, 0.0]), T::default());
            (a[m + 4], a[2 * m + 3]) = (T::new([5e-324, 0.0]), T::new([f64::INFINITY, 0.0]));
            let mut want = y.clone();
            for j in 0..n {
                let factor = alpha.mul(x[j]);
                for i in 0..m {
                    let v = if conjugate { a[j * m + i].conj() } else { a[j * m + i] };
                    want[i] = want[i].add(if x[j] == T::default() || !factor.lost() { factor.mul(v) } else { alpha.mul(v.mul(x[j])) });
                }
            }
            // SAFETY: the vectors and the matrix have the extents given.
            unsafe { matrix_vector(m as BlasInt, n as BlasInt, alpha, T::ONE, a.as_ptr(), (0, 1, m), (usize::MAX, usize::MAX), x.as_ptr(), 1, y.as_mut_ptr(), 1, conjugate) }
            let bits = |v: &[T]| v.iter().flat_map(|v| v.pair()).map(|v| if v.is_nan() { u64::MAX } else { v.to_bits() }).collect::<Vec<_>>();
            assert_eq!(bits(&y), bits(&want));
        }
        run::<f64>(false);
        run::<[f64; 2]>(false);
        run::<[f64; 2]>(true);
    }
}

gemv!(f32, val, cblas_sgemv, sgemv_);
gemv!(f64, val, cblas_dgemv, dgemv_);
gemv!([f32; 2], ptr, cblas_cgemv, cgemv_);
gemv!([f64; 2], ptr, cblas_zgemv, zgemv_);

#[cfg(test)]
mod nonfinite_tests {
    use super::*;

    #[test]
    fn nonfinite_number_is_found_at_once_in_the_next_row() {
        let (seen, looks) = (AtomicUsize::new(0), std::cell::Cell::new(0));
        let pair = |j: usize| { looks.set(looks.get() + 1); Some((1.0f32, if j == 499 { f32::NAN } else { 1.0 })) };
        assert!(hopeless(0.0, 1.0, 0..500, &seen, pair) && looks.get() <= 501);
        looks.set(0);
        for _ in 0..500 { assert!(hopeless(0.0, 1.0, 0..500, &seen, pair)) }
        assert_eq!(looks.get(), 500);
        assert!(!hopeless(0.0, 1.0, 0..499, &seen, pair));
    }

    #[test]
    fn nonfinite_numbers_reach_every_row_they_touch() {
        const N: usize = 500;
        for trans in [111, 112] {
            let (mut a, mut x, mut y) = (vec![1.0f32; N * N], vec![1.0f32; N], vec![0.0f32; N]);
            let mut check = |a: &[f32], x: &[f32], want: f32| {
                // SAFETY: A holds N * N numbers and the vectors hold N.
                unsafe { cblas_sgemv(102, trans, N as BlasInt, N as BlasInt, 1.0, a.as_ptr(), N as BlasInt, x.as_ptr(), 1, 0.0, y.as_mut_ptr(), 1) }
                assert!(y.iter().all(|&v| v == want || v.is_nan() && want.is_nan()));
            };
            check(&a, &x, N as f32);
            x[N - 1] = f32::NAN;
            check(&a, &x, f32::NAN);
            // The last column of op(A).
            x[N - 1] = 1.0;
            for i in 0..N { a[if trans == 111 { (N - 1) * N + i } else { i * N + N - 1 }] = f32::INFINITY }
            check(&a, &x, f32::INFINITY);
        }
    }
}
