use super::{BlasInt, Vector};

unsafe fn dot<T: Copy, R>(
    n: BlasInt, x: *const T, ix: BlasInt, y: *const T, iy: BlasInt, initial: R, accumulate: impl Fn(R, T, T) -> R,
) -> R {
    let (Some(vx), Some(vy)) = (Vector::new(n, x, ix), Vector::new(n, y, iy)) else { return initial };
    // SAFETY: ABI caller provides initialized elements of X and Y at the validated live offsets.
    vx.indices().zip(vy.indices()).fold(initial, |sum, (i, j)| unsafe {
        accumulate(sum, x.add(i).read(), y.add(j).read())
    })
}

macro_rules! dot_wrappers { ($ty:ty, $ret:ty, $cblas:ident, $fortran:ident, $accumulate:expr) => {
    #[no_mangle] pub unsafe extern "C" fn $cblas(n: BlasInt, x: *const $ty, ix: BlasInt, y: *const $ty, iy: BlasInt) -> $ret {
        // SAFETY: vector storage is supplied by the caller and checked by dot for live offsets.
        unsafe { dot(n, x, ix, y, iy, <$ret>::default(), $accumulate) }
    }
    #[no_mangle] pub unsafe extern "C" fn $fortran(n: *const BlasInt, x: *const $ty, ix: *const BlasInt, y: *const $ty, iy: *const BlasInt) -> $ret {
        if [n, ix, iy].into_iter().any(|p| p.is_null() || !p.is_aligned()) { return <$ret>::default() }
        // SAFETY: Fortran caller provides the integer pointers by reference.
        unsafe { $cblas(*n, x, *ix, y, *iy) }
    }
}; }

dot_wrappers!(f32, f32, cblas_sdot, sdot_, |s, x, y| s + x * y);
dot_wrappers!(f64, f64, cblas_ddot, ddot_, |s, x, y| s + x * y);
dot_wrappers!(f32, f64, cblas_dsdot, dsdot_, |s, x, y| s + f64::from(x) * f64::from(y));

#[no_mangle]
pub unsafe extern "C" fn cblas_sdsdot(n: BlasInt, bias: f32, x: *const f32, ix: BlasInt, y: *const f32, iy: BlasInt) -> f32 {
    // SAFETY: CBLAS caller provides the live entries of X and Y, as required by dot.
    (unsafe { dot(n, x, ix, y, iy, f64::from(bias), |s, x, y| s + f64::from(x) * f64::from(y)) }) as f32
}

#[no_mangle]
pub unsafe extern "C" fn sdsdot_(n: *const BlasInt, bias: *const f32, x: *const f32, ix: *const BlasInt, y: *const f32, iy: *const BlasInt) -> f32 {
    if [n, ix, iy].into_iter().any(|p| p.is_null() || !p.is_aligned()) || bias.is_null() || !bias.is_aligned() { return 0.0 }
    // SAFETY: Fortran caller provides the scalar arguments by reference.
    unsafe { cblas_sdsdot(*n, *bias, x, *ix, y, *iy) }
}

// These homogeneous C aggregates match the complex return convention of the LP64 SysV ABI.
macro_rules! complex_dot { ($ty:ty, $result:ident, $cblas:ident, $fortran:ident, $out:ident, $conjugate:expr) => {
    dot_wrappers!([$ty; 2], $result, $cblas, $fortran, |s: $result, [xr, xi], [yr, yi]| {
        let xi = if $conjugate { -xi } else { xi };
        $result { re: s.re + (xr * yr - xi * yi), im: s.im + (xr * yi + xi * yr) }
    });

    #[no_mangle] pub unsafe extern "C" fn $out(n: BlasInt, x: *const [$ty; 2], ix: BlasInt, y: *const [$ty; 2], iy: BlasInt, out: *mut [$ty; 2]) {
        if out.is_null() || !out.is_aligned() { return }
        // SAFETY: out is writable and the dot implementation reads only the two input vectors.
        unsafe {
            let r = $cblas(n, x, ix, y, iy);
            out.write([r.re, r.im]);
        }
    }
}; }

#[repr(C)]
#[derive(Default)]
pub struct Complex32 { re: f32, im: f32 }
#[repr(C)]
#[derive(Default)]
pub struct Complex64 { re: f64, im: f64 }

complex_dot!(f32, Complex32, cblas_cdotu, cdotu_, cblas_cdotu_sub, false);
complex_dot!(f32, Complex32, cblas_cdotc, cdotc_, cblas_cdotc_sub, true);
complex_dot!(f64, Complex64, cblas_zdotu, zdotu_, cblas_zdotu_sub, false);
complex_dot!(f64, Complex64, cblas_zdotc, zdotc_, cblas_zdotc_sub, true);
