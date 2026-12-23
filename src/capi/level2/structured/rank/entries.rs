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
    ($variant:ident [$($ld:ident)?] [$($y:ident, $iy:ident)?], $cblas:ident, $fortran:ident, $ty:ty, $scalar:ty, $mode:ident, $scale:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(
        order: c_int, up: c_int, n: BlasInt, alpha: scalar_type!($mode, $scalar), x: *const $ty, ix: BlasInt,
        $($y: *const $ty, $iy: BlasInt,)? a: *mut $ty, $($ld: BlasInt,)?
    ) {
        let shape = shape!($variant $(, $ld)?);
        if bad_rank(const { routine(stringify!($cblas)) }, order, up, n, shape, ix, None $(.or(Some($iy)))?) { return }
        let Some(tri) = Triangle::new::<$ty>(order, up, n, shape) else { return };
        let alpha = scalar!($mode, alpha);
        let y = None $(.or(Some(($y, $iy))))?;
        // SAFETY: triangle traversal defines the output extent; apply checks vector extents.
        unsafe { apply(tri, n, alpha, x, ix, y, a, $scale) };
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

rank!(dense [ld] [], cblas_ssyr, ssyr_, f32, f32, val, f32::mul);
rank!(dense [ld] [], cblas_dsyr, dsyr_, f64, f64, val, f64::mul);
rank!(packed [] [], cblas_sspr, sspr_, f32, f32, val, f32::mul);
rank!(packed [] [], cblas_dspr, dspr_, f64, f64, val, f64::mul);
rank!(dense [ld] [y, iy], cblas_ssyr2, ssyr2_, f32, f32, val, f32::mul);
rank!(dense [ld] [y, iy], cblas_dsyr2, dsyr2_, f64, f64, val, f64::mul);
rank!(packed [] [y, iy], cblas_sspr2, sspr2_, f32, f32, val, f32::mul);
rank!(packed [] [y, iy], cblas_dspr2, dspr2_, f64, f64, val, f64::mul);
rank!(dense [ld] [], cblas_cher, cher_, [f32; 2], f32, val, |a, x: [f32; 2]| x.map(|v| a * v));
rank!(dense [ld] [], cblas_zher, zher_, [f64; 2], f64, val, |a, x: [f64; 2]| x.map(|v| a * v));
rank!(packed [] [], cblas_chpr, chpr_, [f32; 2], f32, val, |a, x: [f32; 2]| x.map(|v| a * v));
rank!(packed [] [], cblas_zhpr, zhpr_, [f64; 2], f64, val, |a, x: [f64; 2]| x.map(|v| a * v));
rank!(dense [ld] [y, iy], cblas_cher2, cher2_, [f32; 2], [f32; 2], ptr, Scalar::mul);
rank!(dense [ld] [y, iy], cblas_zher2, zher2_, [f64; 2], [f64; 2], ptr, Scalar::mul);
rank!(packed [] [y, iy], cblas_chpr2, chpr2_, [f32; 2], [f32; 2], ptr, Scalar::mul);
rank!(packed [] [y, iy], cblas_zhpr2, zhpr2_, [f64; 2], [f64; 2], ptr, Scalar::mul);
