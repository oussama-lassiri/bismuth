//! Products with triangular matrices, and solves, in dense, packed and band storage.
use super::*;
use super::triangle::{Shape, Triangle};
use super::super::{diag, f_flag, uplo};
use crate::Diag;

#[allow(clippy::too_many_arguments)]
fn bad_triangular(name: Routine, order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, shape: Shape, inc: BlasInt) -> bool {
    let (bad_k, ld_arg, bad_ld, inc_arg) = match shape {
        Shape::Dense(ld) => (false, 6, ld < n.max(1), 8),
        Shape::Packed => (false, 0, false, 7),
        Shape::Banded(k, ld) => (k < 0, 7, ld <= k, 9),
    };
    invalid(name, &[(0, layout(order).is_none()), (1, uplo(up).is_none()), (2, operation(trans).is_none()),
        (3, diag(dg).is_none()), (4, n < 0), (5, bad_k), (ld_arg, bad_ld), (inc_arg, inc == 0)])
}

/// `x = op(A) x`, or the solution of `op(A) x = b` in place of `b`.
/// # Safety
/// The vector and the stored triangle are initialized; a unit diagonal and what lies outside the band need not be.
#[allow(clippy::too_many_arguments)]
unsafe fn apply<T: Scalar>(order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, shape: Shape, a: *const T, x: *mut T, inc: BlasInt, solve: bool) {
    let (Some((transpose, conjugate)), Some(dg), Some(tri)) = (operation(trans), diag(dg), Triangle::new::<T>(order, up, n, shape)) else { return };
    let unit = dg == Diag::Unit;
    if (tri.n == 1 && unit) || !readable(a) { return }
    let Some(v) = Vector::new(n, x, inc) else { return };
    let (x, step) = v.line_mut(x);
    // The lines of the storage are rows or columns of op(A). A row takes the sum of what other elements add to its own,
    // a column adds its element to the others. Every element is used before the product, or after the solve, replaces it.
    let rows = tri.row_major != transpose;
    let upward = (tri.upper != rows) == solve;
    // Four columns together add what they share to the other elements, unless a write could change a column.
    let mut done = 0;
    if !rows && step == 1 && !tri.banded && tri.n >= 64 && !super::super::overlaps(a, tri.line(tri.n - 1).1 + tri.n, x, tri.n) {
        done = tri.n / 4 * 4;
        for k in (0..done).step_by(4) {
            let first = if upward { tri.n - 4 - k } else { k };
            let shared = if tri.upper { 0..first } else { first + 4..tri.n };
            let mut held = [(T::default(), a); 4];
            // SAFETY: as below, in the order of the single columns for every element.
            unsafe {
                for (h, held) in held.iter_mut().enumerate() {
                    let j = first + if upward { 3 - h } else { h };
                    let line = a.wrapping_add(tri.line(j).1);
                    let entry = |i: usize| { let v = line.add(i).read_unaligned(); if conjugate { v.conj() } else { v } };
                    let mut value = x.add(j).read_unaligned();
                    if solve && !unit { value = value.div(entry(j)) }
                    let factor = if solve { value.neg() } else { value };
                    for i in if tri.upper { first..j } else { j + 1..first + 4 } { let p = x.add(i); p.write_unaligned(p.read_unaligned().add(factor.mul(entry(i)))) }
                    if !solve && !unit { value = entry(j).mul(value) }
                    x.add(j).write_unaligned(value);
                    *held = (factor, line.wrapping_add(shared.start));
                }
                add_four(shared.len(), held.map(|h| h.0), conjugate, held.map(|h| h.1), x.wrapping_add(shared.start));
            }
        }
    }
    for k in done..tri.n {
        let j = if upward { tri.n - 1 - k } else { k };
        let (off, start) = tri.line(j);
        // SAFETY: the triangle and the vector were validated; only stored elements and live vector cells are used.
        unsafe {
            let (line, others) = ((a.wrapping_add(start + off.start), 1), (x.wrapping_offset(off.start as isize * step), step));
            let diagonal = || { let d = a.add(start + j).read_unaligned(); if conjugate { d.conj() } else { d } };
            let p = x.offset(j as isize * step);
            let mut value = p.read_unaligned();
            if rows {
                if !solve && !unit { value = diagonal().mul(value) }
                let others = (others.0.cast_const(), step);
                value = match (solve, conjugate) {
                    (false, false) => sum(value, off.len(), line, others, T::mul),
                    (false, true) => sum(value, off.len(), line, others, |a, x| a.conj().mul(x)),
                    (true, false) => sum(value, off.len(), line, others, |a, x| a.mul(x).neg()),
                    (true, true) => sum(value, off.len(), line, others, |a, x| a.conj().mul(x).neg()),
                };
                if solve && !unit { value = value.div(diagonal()) }
            } else {
                if solve && !unit { value = value.div(diagonal()) }
                add_scaled(off.len(), if solve { value.neg() } else { value }, conjugate, line, others);
                if !solve && !unit { value = diagonal().mul(value) }
            }
            p.write_unaligned(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four columns per pass give the bits of one column after the other, also where x lies inside A.
    #[test]
    fn four_columns_match_single_columns() {
        fn run<T: Scalar>(trans: c_int) {
            let n = 67;
            let value = |k: usize| T::new([0, 1].map(|p| if (k + p) % 5 == 0 { if k % 2 == 0 { 0.0 } else { -0.0 } } else { ((k * 7 + p * 3) % 13) as f64 * 0.013 - 0.08 }));
            for (up, dg, solve) in [121, 122].into_iter().flat_map(|up| [(up, 131, false), (up, 131, true), (up, 132, false), (up, 132, true)]) {
                let (upper, unit) = (up == 121, dg == 132);
                // Dense and packed storage with x behind A, then x in the second or a later column of its four.
                for (packed, inside) in [(false, None), (true, None), (false, Some(5)), (false, Some(61))] {
                    let at = |i: usize, j: usize| i + if !packed { j * n } else if upper { j * (j + 1) / 2 } else { j * (2 * n - j - 1) / 2 };
                    let cells = if packed { n * (n + 1) / 2 } else { n * n };
                    let mut buf: Vec<T> = (0..cells + n).map(value).collect();
                    for j in 0..n { buf[at(j, j)] = T::new([1.5 + (j % 3) as f64 * 0.5, 0.25]) }
                    let (tiny, infinite) = if upper { (at(3, 7), at(1, 9)) } else { (at(7, 3), at(n - 2, 9)) };
                    (buf[tiny], buf[infinite]) = (T::new([5e-324, 0.0]), T::new([f64::INFINITY, 0.0]));
                    let x = inside.map_or(cells, |column| column * n);
                    let mut want = buf.clone();
                    for k in 0..n {
                        let j = if upper == solve { n - 1 - k } else { k };
                        let entry = |v: &[T], i: usize| if trans == 114 { v[at(i, j)].conj() } else { v[at(i, j)] };
                        let mut v = want[x + j];
                        if solve && !unit { v = v.div(entry(&want, j)) }
                        let factor = if solve { v.neg() } else { v };
                        for i in if upper { 0..j } else { j + 1..n } { want[x + i] = want[x + i].add(factor.mul(entry(&want, i))) }
                        if !solve && !unit { v = entry(&want, j).mul(v) }
                        want[x + j] = v;
                    }
                    let shape = if packed { Shape::Packed } else { Shape::Dense(n as BlasInt) };
                    let a = buf.as_mut_ptr();
                    // SAFETY: the triangle and the vector lie inside the buffer.
                    unsafe { apply(102, up, trans, dg, n as BlasInt, shape, a, a.add(x), 1, solve) }
                    let bits = |v: &[T]| v.iter().flat_map(|v| v.pair()).map(|v| if v.is_nan() { u64::MAX } else { v.to_bits() }).collect::<Vec<_>>();
                    assert_eq!(bits(&buf), bits(&want), "{up} {dg} {solve} {packed} {inside:?}");
                }
            }
        }
        run::<f64>(111);
        run::<[f64; 2]>(111);
        run::<[f64; 2]>(114);
    }
}

macro_rules! triangular {
    ($variant:ident [$($k:ident)?] [$($ld:ident)?], $cblas:ident, $fortran:ident, $t:ty, $solve:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, up: c_int, trans: c_int, dg: c_int, n: BlasInt, $($k: BlasInt,)? a: *const $t, $($ld: BlasInt,)? x: *mut $t, inc: BlasInt,
        ) {
            let shape = shape!($variant $(, $k)? $(, $ld)?);
            if bad_triangular(const { routine(stringify!($cblas)) }, order, up, trans, dg, n, shape, inc) { return }
            // SAFETY: apply validates the shape and accesses only the live cells supplied by the caller.
            unsafe { apply(order, up, trans, dg, n, shape, a, x, inc, $solve) }
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            up: *const c_char, trans: *const c_char, dg: *const c_char, n: *const BlasInt, $($k: *const BlasInt,)?
            a: *const $t, $($ld: *const BlasInt,)? x: *mut $t, inc: *const BlasInt,
        ) {
            if ![n, inc $(, $k)? $(, $ld)?].into_iter().all(given) { return }
            // SAFETY: Fortran caller provides the flags, dimensions and increment by reference.
            unsafe {
                let up = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
                let dg = f_flag(rd_ch(dg), b'N', b'U', (131, 132)).unwrap_or(0);
                let trans = f_blas_tr(rd_ch(trans)).unwrap_or(0);
                $cblas(102, up, trans, dg, *n, $(*$k,)? a, $(*$ld,)? x, *inc);
            }
        }
    };
}

triangular!(dense [] [ld], cblas_strmv, strmv_, f32, false);
triangular!(dense [] [ld], cblas_strsv, strsv_, f32, true);
triangular!(dense [] [ld], cblas_dtrmv, dtrmv_, f64, false);
triangular!(dense [] [ld], cblas_dtrsv, dtrsv_, f64, true);
triangular!(dense [] [ld], cblas_ctrmv, ctrmv_, [f32; 2], false);
triangular!(dense [] [ld], cblas_ctrsv, ctrsv_, [f32; 2], true);
triangular!(dense [] [ld], cblas_ztrmv, ztrmv_, [f64; 2], false);
triangular!(dense [] [ld], cblas_ztrsv, ztrsv_, [f64; 2], true);
triangular!(packed [] [], cblas_stpmv, stpmv_, f32, false);
triangular!(packed [] [], cblas_stpsv, stpsv_, f32, true);
triangular!(packed [] [], cblas_dtpmv, dtpmv_, f64, false);
triangular!(packed [] [], cblas_dtpsv, dtpsv_, f64, true);
triangular!(packed [] [], cblas_ctpmv, ctpmv_, [f32; 2], false);
triangular!(packed [] [], cblas_ctpsv, ctpsv_, [f32; 2], true);
triangular!(packed [] [], cblas_ztpmv, ztpmv_, [f64; 2], false);
triangular!(packed [] [], cblas_ztpsv, ztpsv_, [f64; 2], true);
triangular!(band [k] [ld], cblas_stbmv, stbmv_, f32, false);
triangular!(band [k] [ld], cblas_stbsv, stbsv_, f32, true);
triangular!(band [k] [ld], cblas_dtbmv, dtbmv_, f64, false);
triangular!(band [k] [ld], cblas_dtbsv, dtbsv_, f64, true);
triangular!(band [k] [ld], cblas_ctbmv, ctbmv_, [f32; 2], false);
triangular!(band [k] [ld], cblas_ctbsv, ctbsv_, [f32; 2], true);
triangular!(band [k] [ld], cblas_ztbmv, ztbmv_, [f64; 2], false);
triangular!(band [k] [ld], cblas_ztbsv, ztbsv_, [f64; 2], true);
