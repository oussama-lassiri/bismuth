use super::*;

fn bad_rank(name: Routine, order: c_int, up: c_int, n: BlasInt, shape: Shape,
    ix: BlasInt, iy: Option<BlasInt>) -> bool {
    let ld_arg = if iy.is_some() { 9 } else { 7 };
    let bad_ld = matches!(shape, Shape::Dense(ld) if ld < n.max(1));
    // Row-major HER2/HPR2 reverse the two vectors in OpenBLAS's error numbering.
    let (bad_ix, bad_iy) = row_major_pair(if name.0[1] == b'H' && iy.is_some() { order } else { 102 },
        ix == 0, iy == Some(0));
    invalid(name, &[(0, layout(order).is_none()), (1, uplo(up).is_none()), (2, n < 0),
        (5, bad_ix), (7, bad_iy), (ld_arg, bad_ld)])
}

macro_rules! rank {
    ($variant:ident [$($ld:ident)?] [$($y:ident, $iy:ident)?], $cblas:ident, $fortran:ident, $ty:ty, $scalar:ty, $mode:ident,
     $embed:expr, $add:expr, $mul:expr, $scale:expr, $conj:expr, $read_diag:expr, $diag:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, up: c_int, n: BlasInt, alpha: scalar_type!($mode, $scalar), x: *const $ty, ix: BlasInt,
        $($y: *const $ty, $iy: BlasInt,)? a: *mut $ty, $($ld: BlasInt,)?
    ) {
        let shape = shape!($variant $(, $ld)?);
        if bad_rank(const { routine(stringify!($cblas)) }, order, up, n, shape, ix, None $(.or(Some($iy)))?) { return }
        let Some(tri) = Triangle::new::<$ty>(order, up, n, shape) else { return };
        let alpha = ($embed)(scalar!($mode, alpha));
        let y = None $(.or(Some(($y, $iy))))?;
        // SAFETY: triangle traversal defines the output extent; apply checks vector extents.
        unsafe { apply(tri, n, alpha, x, ix, y, a, $add, $mul, $scale, $conj, $read_diag, $diag) };
    }

    #[no_mangle] pub unsafe extern "C" fn $fortran(
        up: *const c_char, n: *const BlasInt, alpha: *const $scalar, x: *const $ty, ix: *const BlasInt,
        $($y: *const $ty, $iy: *const BlasInt,)? a: *mut $ty, $($ld: *const BlasInt,)?
    ) {
        if ![n, ix $(, $iy)? $(, $ld)?].into_iter().all(given) { return }
        // SAFETY: caller provides flag and dimensions; the CBLAS function checks extents.
        let (u, n, ix $(, $iy)? $(, $ld)?) = unsafe {
            let u = f_flag(rd_ch(up), b'U', b'L', (121, 122)).unwrap_or(0);
            (u, *n, *ix $(, *$iy)? $(, *$ld)?)
        };
        if bad_rank(const { routine(stringify!($fortran)) }, 102, u, n, shape!($variant $(, $ld)?),
            ix, None $(.or(Some($iy)))?) || n <= 0 { return }
        let alpha = forward!($mode, alpha);
        // SAFETY: passes original live operands to the column-major entry point.
        unsafe { $cblas(102, u, n, alpha, x, ix, $($y, $iy,)? a, $($ld,)?) };
    }
}; }

macro_rules! real {
    ($cb:ident, $f:ident, $ty:ty, $shape:ident [$($ld:ident)?] [$($y:ident, $iy:ident)?]) => {
        rank!($shape [$($ld)?] [$($y, $iy)?], $cb, $f, $ty, $ty, val, |x| x, |a, b| a + b,
            |a, b| a * b, |a, b| a * b, |x| x, std::ptr::read_unaligned, |x| x);
    };
}
macro_rules! complex1 {
    ($cb:ident, $f:ident, $ty:ty, $shape:ident [$($ld:ident)?]) => {
        rank!($shape [$($ld)?] [], $cb, $f, [$ty; 2], $ty, val, |x| [x, 0.0], complex_add!($ty),
            complex_mul!($ty), |a: [$ty; 2], x: [$ty; 2]| [a[0] * x[0], a[0] * x[1]], complex_conj!($ty),
            read_real, |x| [x[0], 0.0]);
    };
}
macro_rules! complex2 {
    ($cb:ident, $f:ident, $ty:ty, $shape:ident [$($ld:ident)?], $y:ident, $iy:ident) => {
        rank!($shape [$($ld)?] [$y, $iy], $cb, $f, [$ty; 2], [$ty; 2], ptr, |x| x, complex_add!($ty),
            complex_mul!($ty), complex_mul!($ty), complex_conj!($ty), read_real, |x| [x[0], 0.0]);
    };
}
real!(cblas_ssyr, ssyr_, f32, dense [ld] []);
real!(cblas_dsyr, dsyr_, f64, dense [ld] []);
real!(cblas_sspr, sspr_, f32, packed [] []);
real!(cblas_dspr, dspr_, f64, packed [] []);
real!(cblas_ssyr2, ssyr2_, f32, dense [ld] [y, iy]);
real!(cblas_dsyr2, dsyr2_, f64, dense [ld] [y, iy]);
real!(cblas_sspr2, sspr2_, f32, packed [] [y, iy]);
real!(cblas_dspr2, dspr2_, f64, packed [] [y, iy]);
complex1!(cblas_cher, cher_, f32, dense [ld]);
complex1!(cblas_zher, zher_, f64, dense [ld]);
complex1!(cblas_chpr, chpr_, f32, packed []);
complex1!(cblas_zhpr, zhpr_, f64, packed []);
complex2!(cblas_cher2, cher2_, f32, dense [ld], y, iy);
complex2!(cblas_zher2, zher2_, f64, dense [ld], y, iy);
complex2!(cblas_chpr2, chpr2_, f32, packed [], y, iy);
complex2!(cblas_zhpr2, zhpr2_, f64, packed [], y, iy);
