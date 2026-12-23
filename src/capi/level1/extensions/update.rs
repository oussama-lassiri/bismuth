use super::*;

unsafe fn axpby<T: Copy + Default + PartialEq>(
    n: BlasInt, alpha: T, x: *const T, ix: BlasInt, beta: T, y: *mut T, iy: BlasInt,
    one: T, mul: fn(T, T) -> T, add: fn(T, T) -> T, transform: fn(T) -> T,
) {
    let zero = T::default();
    if alpha == zero && beta == one { return }
    let Some(vy) = Vector::new(n, y, iy) else { return };
    let vx = if alpha == zero { None } else {
        let Some(v) = Vector::new(n, x, ix) else { return };
        Some(v)
    };
    for (i, j) in vy.indices().enumerate() {
        // SAFETY: ABI caller provides live vectors at validated offsets. Alpha zero
        // skips X, and beta zero permits Y's live cells to be initially uninitialized.
        unsafe {
            let p = y.add(j);
            let old = if beta == zero { zero } else if beta == one { p.read_unaligned() } else { mul(beta, p.read_unaligned()) };
            p.write_unaligned(match vx {
                None => old,
                Some(vx) => {
                    let value = transform(x.add(vx.at(i)).read_unaligned());
                    let v = if alpha == one { value } else { mul(alpha, value) };
                    if beta == zero { v } else { add(v, old) }
                }
            });
        }
    }
}

macro_rules! scalar_type {
    (val, $t:ty) => { $t };
    (ptr, $t:ty) => { *const $t };
}
macro_rules! scalar {
    (val, $x:expr) => { $x };
    (ptr, $x:expr) => {{
        if !given($x) { return }
        // SAFETY: the ABI caller supplies this initialized scalar.
        unsafe { $x.read_unaligned() }
    }};
}
macro_rules! forward {
    (val, $x:expr) => { scalar!(ptr, $x) };
    (ptr, $x:expr) => { $x };
}
macro_rules! updates {
    ($cb:ident, $f:ident, $t:ty, $mode:ident, $one:expr, $mul:expr, $add:expr, $transform:expr $(, $be:ident)?) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(
            n: BlasInt, al: scalar_type!($mode, $t), x: *const $t, ix: BlasInt,
            $($be: scalar_type!($mode, $t),)? y: *mut $t, iy: BlasInt,
        ) {
            if n <= 0 { return }
            let alpha = scalar!($mode, al);
            let beta = None $(.or(Some(scalar!($mode, $be))))?.unwrap_or($one);
            // SAFETY: ABI caller provides live vector storage; axpby validates the offsets.
            unsafe { axpby(n, alpha, x, ix, beta, y, iy, $one, $mul, $add, $transform) };
        }
        #[no_mangle] pub unsafe extern "C" fn $f(
            n: *const BlasInt, al: *const $t, x: *const $t, ix: *const BlasInt,
            $($be: *const $t,)? y: *mut $t, iy: *const BlasInt,
        ) {
            if ![n, ix, iy].into_iter().all(given) { return }
            // SAFETY: the Fortran scalar references are initialized by the caller.
            let (n, ix, iy) = unsafe { (*n, *ix, *iy) };
            if n <= 0 { return }
            let alpha = forward!($mode, al);
            $(let $be = forward!($mode, $be);)?
            // SAFETY: original vector operands are passed to CBLAS for validation.
            unsafe { $cb(n, alpha, x, ix, $($be,)? y, iy) };
        }
    };
}
updates!(cblas_saxpby, saxpby_, f32, val, 1.0, |a, b| a*b, |a, b| a+b, |x| x, beta);
updates!(cblas_daxpby, daxpby_, f64, val, 1.0, |a, b| a*b, |a, b| a+b, |x| x, beta);
macro_rules! complex {
    ($cb:ident, $f:ident, $t:ty, $conj:expr $(, $be:ident)?) => {
        updates!($cb, $f, [$t; 2], ptr, [1.0, 0.0],
            |[ar, ai]: [$t; 2], [br, bi]: [$t; 2]| [ar*br - ai*bi, ar*bi + ai*br],
            |[ar, ai]: [$t; 2], [br, bi]: [$t; 2]| [ar+br, ai+bi], $conj $(, $be)?);
    };
}
complex!(cblas_caxpby, caxpby_, f32, |x| x, beta);
complex!(cblas_zaxpby, zaxpby_, f64, |x| x, beta);
complex!(cblas_caxpyc, caxpyc_, f32, |[r, i]: [f32; 2]| [r, -i]);
complex!(cblas_zaxpyc, zaxpyc_, f64, |[r, i]: [f64; 2]| [r, -i]);
