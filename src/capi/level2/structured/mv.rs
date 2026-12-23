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
unsafe fn apply<T: Copy + Default + PartialEq>(
    tri: Triangle, n: BlasInt, alpha: T, a: *const T, x: *const T, ix: BlasInt,
    beta: T, y: *mut T, iy: BlasInt, one: T, add: fn(T, T) -> T, mul: fn(T, T) -> T,
    conj: fn(T) -> T, read_diag: unsafe fn(*const T) -> T,
) {
    let zero = T::default();
    if alpha == zero && beta == one { return }
    let Some(vy) = Vector::new(n, y, iy) else { return };
    let mut product = Vec::new();
    if alpha != zero {
        let Some(vx) = Vector::new(n, x, ix) else { return };
        if !readable(a) { return }
        product.resize(tri.n, zero);
        for (i, j, ij) in tri.cells() {
            // SAFETY: the triangle traversal and vector strides were validated;
            // each diagonal callback reads only the initialized components.
            unsafe {
                let src = a.add(ij);
                let v = if i == j { read_diag(src) } else { src.read_unaligned() };
                product[i] = add(product[i], mul(v, x.add(vx.at(j)).read_unaligned()));
                if i != j { product[j] = add(product[j], mul(conj(v), x.add(vx.at(i)).read_unaligned())); }
            }
        }
    }
    for (i, yi) in vy.indices().enumerate() {
        // SAFETY: output cells are writable at validated offsets; only read when beta is nonzero.
        unsafe {
            let dst = y.add(yi);
            let old = if beta == zero { zero } else if beta == one { dst.read_unaligned() } else { mul(beta, dst.read_unaligned()) };
            dst.write_unaligned(if alpha == zero { old } else {
                let term = if alpha == one { product[i] } else { mul(alpha, product[i]) };
                if beta == zero { term } else { add(term, old) }
            });
        }
    }
}

macro_rules! mv {
    ($variant:ident [$($k:ident)?] [$($ld:ident)?], $cblas:ident, $fortran:ident, $ty:ty, $mode:ident,
     $one:expr, $add:expr, $mul:expr, $conj:expr, $diag:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, up: c_int, n: BlasInt, $($k: BlasInt,)? alpha: scalar_type!($mode, $ty),
        a: *const $ty, $($ld: BlasInt,)? x: *const $ty, ix: BlasInt, beta: scalar_type!($mode, $ty), y: *mut $ty, iy: BlasInt,
    ) {
        let shape = shape!($variant $(, $k)? $(, $ld)?);
        if bad_mv(const { routine(stringify!($cblas)) }, order, up, n, shape, ix, iy) { return }
        let Some(tri) = Triangle::new::<$ty>(order, up, n, shape) else { return };
        let (alpha, beta) = (scalar!($mode, alpha), scalar!($mode, beta));
        // SAFETY: the triangle validates storage extents; apply only accesses live caller-provided cells.
        unsafe { apply(tri, n, alpha, a, x, ix, beta, y, iy, $one, $add, $mul, $conj, $diag) };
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

macro_rules! real {
    ($cb:ident, $f:ident, $ty:ty, $shape:ident [$($k:ident)?] [$($ld:ident)?]) => {
        mv!($shape [$($k)?] [$($ld)?], $cb, $f, $ty, val, 1.0, |a, b| a + b, |a, b| a * b, |x| x, std::ptr::read_unaligned);
    };
}
macro_rules! complex {
    ($cb:ident, $f:ident, $ty:ty, $shape:ident [$($k:ident)?] [$($ld:ident)?]) => {
        mv!($shape [$($k)?] [$($ld)?], $cb, $f, [$ty; 2], ptr, [1.0, 0.0], complex_add!($ty),
            complex_mul!($ty), complex_conj!($ty), read_real);
    };
}
real!(cblas_ssymv, ssymv_, f32, dense [] [ld]);
real!(cblas_dsymv, dsymv_, f64, dense [] [ld]);
real!(cblas_sspmv, sspmv_, f32, packed [] []);
real!(cblas_dspmv, dspmv_, f64, packed [] []);
real!(cblas_ssbmv, ssbmv_, f32, band [k] [ld]);
real!(cblas_dsbmv, dsbmv_, f64, band [k] [ld]);
complex!(cblas_chemv, chemv_, f32, dense [] [ld]);
complex!(cblas_zhemv, zhemv_, f64, dense [] [ld]);
complex!(cblas_chpmv, chpmv_, f32, packed [] []);
complex!(cblas_zhpmv, zhpmv_, f64, packed [] []);
complex!(cblas_chbmv, chbmv_, f32, band [k] [ld]);
complex!(cblas_zhbmv, zhbmv_, f64, band [k] [ld]);
