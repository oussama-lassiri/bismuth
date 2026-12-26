use super::*;
use crate::loops::Scalar;

/// Columns of the right side in one tile.
const W: usize = 4;

/// `b = alpha t b` for a triangle `t` with `d` rows, taken from `a`, and `n` columns `b`. Each address comes with the step
/// to the next row and to the next column. Every element of the result is a sum from +0.0 of the products in ascending
/// order, each rounded on its own, so tiles and threads change no bit. The other half of `t` is never used, because a zero
/// times infinity is not zero.
/// # Safety
/// The triangle, without a `unit` diagonal, is readable, `b` is writable, and both are initialized.
unsafe fn multiply<T: Scalar + Send + Sync, const H: usize>(
    upper: bool, unit: bool, conj: bool, d: usize, n: usize, alpha: T,
    (a, down, right): (*const T, usize, usize), (b, below, beside): (*mut T, usize, usize),
) {
    // `AtomicPtr` only makes the two base addresses shareable between workers.
    let (a, b) = (AtomicPtr::new(a.cast_mut()), AtomicPtr::new(b));
    let threads = if d.saturating_mul(d).saturating_mul(n) >= 1 << 20 { crate::pool::threads() } else { 1 };
    let run = |jobs: usize, work: &(dyn Fn() + Sync)| if threads.min(jobs) > 1 { crate::pool::run(threads.min(jobs), work) } else { work() };
    // `H` rows at a time. Fewer are left for the corner of the triangle, where no column has them all.
    let rows = |tile: usize| if upper { tile * H..d.min(tile * H + H) } else { (d - tile * H).saturating_sub(H)..d - tile * H };
    let mut tiles = vec![[T::default(); H]; d.div_ceil(H) * d];
    let unpacked = Mutex::new(tiles.chunks_mut(d).enumerate());
    run(d.div_ceil(H), &|| loop {
        let Some((tile, t)) = ({ let next = unpacked.lock().unwrap().next(); next }) else { break };
        for k in if upper { tile * H..d } else { 0..d - tile * H } {
            for (i, v) in rows(tile).zip(&mut t[k]) {
                if (if upper { i > k } else { i < k }) || unit && i == k { continue }
                // SAFETY: a cell of the triangle, readable per the caller.
                let x = unsafe { a.load(Relaxed).add(i * down + k * right).read_unaligned() };
                *v = if conj { x.conj() } else { x };
            }
        }
    });
    let (share, next) = (n.div_ceil(3 * threads).next_multiple_of(W).min(8 * W), AtomicUsize::new(0));
    run(n.div_ceil(share), &|| {
        let mut x = vec![[T::default(); W]; share.min(n).div_ceil(W) * d];
        loop {
            let first = next.fetch_add(share, Relaxed);
            if first >= n { break }
            // SAFETY: a cell of `b`, per the caller. Each column is claimed once.
            let cell = |k: usize, j: usize| unsafe { b.load(Relaxed).add(k * below + j * beside) };
            let columns = || (first..n.min(first + share)).step_by(W);
            for (j, x) in columns().zip(x.chunks_mut(d)) {
                // SAFETY: as above. The last column fills up its tile.
                for (k, x) in x.iter_mut().enumerate() { for c in 0..W { x[c] = unsafe { cell(k, (j + c).min(n - 1)).read_unaligned() } } }
            }
            for (tile, t) in tiles.chunks(d).enumerate() {
                for (j, x) in columns().zip(x.chunks(d)) {
                    // SAFETY: the macro checks for AVX2.
                    let sums = unsafe { fastest!(product(upper, unit, alpha, rows(tile), t, x)) };
                    for (j, sums) in (j..n).zip(&sums) {
                        // SAFETY: as above.
                        for (i, &v) in rows(tile).zip(sums) { unsafe { cell(i, j).write_unaligned(v) } }
                    }
                }
            }
        }
    });
}

/// `alpha t x` for the `rows` of a triangle, both given by columns `k` of `t`.
#[inline(always)]
fn product<T: Scalar, const H: usize>(upper: bool, unit: bool, alpha: T, rows: Range<usize>, t: &[[T; H]], x: &[[T; W]]) -> [[T; H]; W] {
    #[inline(always)]
    fn add<T: Scalar, const H: usize>(mut sums: [[T; H]; W], t: &[[T; H]], x: &[[T; W]]) -> [[T; H]; W] {
        for (t, x) in t.iter().zip(x) {
            // With the loops the other way round, the compiler takes complex numbers apart.
            for (i, t) in t.iter().enumerate() { for (sums, x) in sums.iter_mut().zip(x) { sums[i] = sums[i].add(t.mul(*x)) } }
        }
        sums
    }
    let mut sums = [[T::default(); H]; W];
    if !upper { sums = add(sums, &t[..rows.start], &x[..rows.start]) }
    for (i, (t, x)) in t[rows.clone()].iter().zip(&x[rows.clone()]).enumerate() {
        for (sums, &x) in sums.iter_mut().zip(x) {
            sums[i] = sums[i].add(if unit { x } else { t[i].mul(x) });
            let others = if upper { 0..i } else { i + 1..rows.len() };
            for (s, &t) in sums[others.clone()].iter_mut().zip(&t[others]) { *s = s.add(t.mul(x)) }
        }
    }
    if upper { sums = add(sums, &t[rows.end..], &x[rows.end..]) }
    if alpha != T::ONE { for s in sums.as_flattened_mut() { *s = alpha.mul(*s) } }
    sums
}

macro_rules! trmm { ($cblas:ident, $fortran:ident, $ty:ty, $mode:ident, $rows:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, sd: c_int, up: c_int, ta: c_int, dg: c_int, m: BlasInt, n: BlasInt,
        al: scalar_type!($mode, $ty), a: *const $ty, lda: BlasInt, b: *mut $ty, ldb: BlasInt,
    ) {
        ffi(|| {
            if bad_triangular_mm(const { routine(stringify!($cblas)) }, order, sd, up, ta, dg, m, n, lda, ldb) { return }
            let conj_only = ta == 114;
            let (Some(lay), Some(sd), Some(up), Some(ta), Some(dg)) =
                (layout(order), side(sd), uplo(up), ctrans(if conj_only { 111 } else { ta }), diag(dg)) else { return };
            if m <= 0 || n <= 0 { return }
            let (Ok(m), Ok(n), Ok(lda), Ok(ldb)) =
                (usize::try_from(m), usize::try_from(n), usize::try_from(lda), usize::try_from(ldb)) else { return };
            let d = if sd == Side::Left { m } else { n };
            let (minor, major) = storage(lay, m, n);
            if lda < d || ldb < minor { return }
            if !valid(b, minor, major, ldb) { return }
            let zero = <$ty>::default();
            // SAFETY: ABI caller provides scalar alpha, live B cells and, after validation, the triangle of A.
            unsafe {
                let alpha = value!($mode, al);
                if alpha == zero { scale_rect(lay, m, n, ldb, b, zero, true, |x| x); return }
                let unit = dg == Diag::Unit;
                if (!unit || d > 1) && !valid(a, d, d, lda) { return }
                // X A is the transpose of A^T X^T, and a row-major matrix is the transpose of a column-major one.
                let (left, along) = (sd == Side::Left, (sd == Side::Left) == (lay == Layout::ColMajor));
                let transposed = ta != CTranspose::NoTrans;
                let conjugate = conj_only || ta == CTranspose::ConjTrans;
                multiply::<$ty, $rows>(((up == Uplo::Upper) != transposed) == left, unit, conjugate, d, if left { n } else { m }, alpha,
                    if transposed != along { (a, 1, lda) } else { (a, lda, 1) }, if along { (b, 1, ldb) } else { (b, ldb, 1) });
            }
        });
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        sd: *const c_char, up: *const c_char, ta: *const c_char, dg: *const c_char, m: *const BlasInt, n: *const BlasInt,
        al: *const $ty, a: *const $ty, lda: *const BlasInt, b: *mut $ty, ldb: *const BlasInt,
    ) {
        if [m, n, lda, ldb].iter().any(|&p| !given(p)) { return }
        // SAFETY: ABI caller supplies the non-null scalar arguments; CBLAS validates matrix storage.
        unsafe {
            let s = f_flag(rd_ch(sd), b'L', b'R', (141, 142)).unwrap_or(0);
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            let t = f_blas_tr(rd_ch(ta)).unwrap_or(0);
            let d = f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0);
            let (m, n, lda, ldb) = (*m, *n, *lda, *ldb);
            if bad_triangular_mm(const { routine(stringify!($fortran)) }, 102, s, u, t, d, m, n, lda, ldb)
                || m == 0 || n == 0 { return }
            $cblas(102, s, u, t, d, m, n, forwarded!($mode, al), a, lda, b, ldb);
        }
    }
}; }

trmm!(cblas_strmm, strmm_, f32, val, 16);
trmm!(cblas_dtrmm, dtrmm_, f64, val, 8);
trmm!(cblas_ctrmm, ctrmm_, [f32; 2], ptr, 8);
trmm!(cblas_ztrmm, ztrmm_, [f64; 2], ptr, 4);

#[test]
fn products_add_up_in_order() {
    type Routine<T> = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *const c_char, *const BlasInt, *const BlasInt,
        *const T, *const T, *const BlasInt, *mut T, *const BlasInt);
    fn check<T: Scalar>(routine: Routine<T>) {
        let mut seed = 1u32;
        let mut part = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match seed >> 23 { 0 => f64::INFINITY, 1..=16 => 0.0, 17..=32 => -0.0, _ => f64::from(seed as i32) / 3e9 }
        };
        let bits = |v: T| v.pair().map(|x| if x.is_nan() { 1 } else { x.to_bits() });
        for ((m, n), flags) in [(1, 1), (3, 17), (17, 3), (20, 9), (70, 230)].into_iter().flat_map(|size| (0..32).map(move |f| (size, f))) {
            let (left, upper, unit, op) = (flags & 1 == 0, flags & 2 == 0, flags & 4 == 0, b"NTCR"[flags >> 3]);
            let (d, turned, alpha) = (if left { m } else { n }, op == b'T' || op == b'C', T::new([[1.0, 0.0], [-0.7, 0.3]][flags >> 1 & 1]));
            let live = |i, k| if i == k { !unit } else { (i < k) == upper };
            // Whatever must not be read is not a number.
            let a: Vec<T> = (0..d * d).map(|p| T::new(if live(p % d, p / d) { [part(), part()] } else { [f64::NAN; 2] })).collect();
            let b: Vec<T> = (0..m * n).map(|_| T::new([part(), part()])).collect();
            let expected = (0..m * n).map(|p| {
                let (i, j) = (p % m, p / m);
                let sum = (0..d).fold(T::default(), |sum, k| {
                    let (row, column, x) = if left { (i, k, b[j * m + k]) } else { (k, j, b[k * m + i]) };
                    let (row, column) = if turned { (column, row) } else { (row, column) };
                    if unit && row == column { return sum.add(x) }
                    if !live(row, column) { return sum }
                    let t = a[column * d + row];
                    sum.add(if op == b'C' || op == b'R' { t.conj() } else { t }.mul(x))
                });
                bits(if alpha == T::ONE { sum } else { alpha.mul(sum) })
            });
            let mut out = b.clone();
            let [side, uplo, op, diag] = [b"RL"[left as usize], b"LU"[upper as usize], op, b"NU"[unit as usize]].map(|c| c as c_char);
            // SAFETY: the arrays have the sizes given.
            unsafe { routine(&side, &uplo, &op, &diag, &(m as BlasInt), &(n as BlasInt), &alpha, a.as_ptr(), &(d as BlasInt), out.as_mut_ptr(), &(m as BlasInt)) };
            assert!(out.into_iter().map(bits).eq(expected), "{m} x {n}, flags {flags}");
        }
    }
    check(strmm_);
    check(dtrmm_);
    check(ctrmm_);
    check(ztrmm_);
}
