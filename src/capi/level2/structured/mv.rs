use super::*;

fn bad_mv(name: Routine, order: c_int, up: c_int, n: BlasInt, shape: Shape,
    ix: BlasInt, iy: BlasInt) -> bool {
    let (bad_k, ld_arg, bad_ld, ix_arg, iy_arg) = match shape {
        Shape::Dense(ld) => (false, 5, ld < n.max(1), 7, 10),
        Shape::Packed => (false, 0, false, 6, 9),
        Shape::Banded(k, ld) => (k < 0, 6, ld <= k, 8, 11),
    };
    invalid(name, &[(0, layout(order).is_none()), (1, uplo(up).is_none()), (2, n < 0),
        (3, bad_k), (ld_arg, bad_ld), (ix_arg, ix == 0), (iy_arg, iy == 0)])
}

/// Caller provides initialized cells in the selected triangle and live vector cells.
unsafe fn apply<T: Scalar>(tri: Triangle, n: BlasInt, alpha: T, a: *const T, x: *const T, ix: BlasInt, beta: T, y: *mut T, iy: BlasInt) {
    let zero = T::default();
    if alpha == zero && beta == T::ONE { return }
    let Some(vy) = Vector::new(n, y, iy) else { return };
    let mut product = Vec::new();
    if alpha != zero {
        let Some(vx) = Vector::new(n, x, ix) else { return };
        if !readable(a) { return }
        product.resize(tri.n, zero);
        let (x, sx) = vx.line(x);
        for j in 0..tri.n {
            let (off, start) = tri.line(j);
            // SAFETY: the triangle and the vector strides were validated. Line j holds elements of column j, or of row j
            // in a row-major matrix; conjugated, they are also those of the other. The diagonal is real.
            unsafe {
                let (len, line) = (off.len(), (a.wrapping_add(start + off.start), 1));
                let (xj, part) = (x.offset(j as isize * sx).read_unaligned(), (x.wrapping_offset(off.start as isize * sx), sx));
                add_scaled(len, xj, tri.row_major, line, (product[off].as_mut_ptr(), 1));
                let across = if tri.row_major { sum(T::default(), len, line, part, T::mul) } else { sum(T::default(), len, line, part, |a, x| a.conj().mul(x)) };
                product[j] = product[j].add(across).add(T::read_real(a.add(start + j)).mul(xj));
            }
        }
    }
    // Products can leave the range of the numbers though the result is in it.
    let huge = { let [a, b] = alpha.pair(); a.abs().max(b.abs()) > 1e15 };
    let wide = |i: usize, old: T| {
        let (x, sx) = Vector::new(n, x, ix)?.line(x);
        wide_sum(old, alpha, (0..tri.n).filter_map(|j| {
            let own = i == j || tri.line(i).0.contains(&j);
            let (line, k) = if own { (i, j) } else { (j, i) };
            let (off, start) = tri.line(line);
            if i != j && !off.contains(&k) { return None }
            // SAFETY: as above.
            let (v, x) = unsafe { (if i == j { T::read_real(a.add(start + k)) } else { a.add(start + k).read_unaligned() }, x.offset(j as isize * sx).read_unaligned()) };
            Some((if own == tri.row_major { v } else { v.conj() }, x))
        }))
    };
    for (i, yi) in vy.indices().enumerate() {
        // SAFETY: output cells are writable at validated offsets; only read when beta is nonzero.
        unsafe {
            let dst = y.add(yi);
            let old = if beta == zero { zero } else if beta == T::ONE { dst.read_unaligned() } else { beta.mul(dst.read_unaligned()) };
            dst.write_unaligned(if alpha == zero { old } else {
                let term = if alpha == T::ONE { product[i] } else { alpha.mul(product[i]) };
                let new = if beta == zero { term } else { term.add(old) };
                if new.add(new.neg()) != zero || huge && product[i].lost() { wide(i, old).unwrap_or(new) } else { new }
            });
        }
    }
}

macro_rules! mv {
    ($variant:ident [$($k:ident)?] [$($ld:ident)?], $cblas:ident, $fortran:ident, $ty:ty, $mode:ident) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, up: c_int, n: BlasInt, $($k: BlasInt,)? alpha: scalar_type!($mode, $ty),
        a: *const $ty, $($ld: BlasInt,)? x: *const $ty, ix: BlasInt, beta: scalar_type!($mode, $ty), y: *mut $ty, iy: BlasInt,
    ) {
        let shape = shape!($variant $(, $k)? $(, $ld)?);
        if bad_mv(const { routine(stringify!($cblas)) }, order, up, n, shape, ix, iy) { return }
        let Some(tri) = Triangle::new::<$ty>(order, up, n, shape) else { return };
        let (alpha, beta) = (scalar!($mode, alpha), scalar!($mode, beta));
        // SAFETY: the triangle validates storage extents; apply only accesses live caller-provided cells.
        unsafe { apply(tri, n, alpha, a, x, ix, beta, y, iy) };
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        up: *const c_char, n: *const BlasInt, $($k: *const BlasInt,)? alpha: *const $ty, a: *const $ty,
        $($ld: *const BlasInt,)? x: *const $ty, ix: *const BlasInt, beta: *const $ty, y: *mut $ty, iy: *const BlasInt,
    ) {
        if ![n, ix, iy $(, $k)? $(, $ld)?].into_iter().all(given) { return }
        // SAFETY: caller provides flag and dimensions; the CBLAS function checks extents.
        let (u, n, ix, iy $(, $k)? $(, $ld)?) = unsafe {
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            (u, *n, *ix, *iy $(, *$k)? $(, *$ld)?)
        };
        if bad_mv(const { routine(stringify!($fortran)) }, 102, u, n, shape!($variant $(, $k)? $(, $ld)?), ix, iy) || n <= 0 { return }
        let (alpha, beta) = (forward!($mode, alpha), forward!($mode, beta));
        // SAFETY: passes original live operands to the column-major entry point.
        unsafe { $cblas(102, u, n, $($k,)? alpha, a, $($ld,)? x, ix, beta, y, iy) };
    }
}; }

mv!(dense [] [ld], cblas_ssymv, ssymv_, f32, val);
mv!(dense [] [ld], cblas_dsymv, dsymv_, f64, val);
mv!(packed [] [], cblas_sspmv, sspmv_, f32, val);
mv!(packed [] [], cblas_dspmv, dspmv_, f64, val);
mv!(band [k] [ld], cblas_ssbmv, ssbmv_, f32, val);
mv!(band [k] [ld], cblas_dsbmv, dsbmv_, f64, val);
mv!(dense [] [ld], cblas_chemv, chemv_, [f32; 2], ptr);
mv!(dense [] [ld], cblas_zhemv, zhemv_, [f64; 2], ptr);
mv!(packed [] [], cblas_chpmv, chpmv_, [f32; 2], ptr);
mv!(packed [] [], cblas_zhpmv, zhpmv_, [f64; 2], ptr);
mv!(band [k] [ld], cblas_chbmv, chbmv_, [f32; 2], ptr);
mv!(band [k] [ld], cblas_zhbmv, zhbmv_, [f64; 2], ptr);
