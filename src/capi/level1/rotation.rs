use super::{given, BlasInt, Vector};

unsafe fn rotate<T: Copy>(
    n: BlasInt, x: *mut T, ix: BlasInt, y: *mut T, iy: BlasInt, turn: impl Fn(T, T) -> (T, T),
) {
    let (Some(vx), Some(vy)) = (Vector::new(n, x, ix), Vector::new(n, y, iy)) else { return };
    for (i, j) in vx.indices().zip(vy.indices()) {
        // SAFETY: caller provides initialized and writable live cells at the validated offsets.
        unsafe {
            let (x, y) = (x.add(i), y.add(j));
            let (a, b) = turn(x.read_unaligned(), y.read_unaligned());
            x.write_unaligned(a);
            y.write_unaligned(b);
        }
    }
}

macro_rules! vector_rotation {
    ($cb:ident, $f:ident, $t:ty, $r:ty, $turn:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(n: BlasInt, x: *mut $t, ix: BlasInt, y: *mut $t, iy: BlasInt, c: $r, s: $r) {
            // SAFETY: ABI caller provides live vectors; rotate checks their extents.
            unsafe { rotate(n, x, ix, y, iy, |a, b| ($turn)(a, b, c, s)) };
        }
        #[no_mangle] pub unsafe extern "C" fn $f(
            n: *const BlasInt, x: *mut $t, ix: *const BlasInt, y: *mut $t, iy: *const BlasInt, c: *const $r, s: *const $r,
        ) {
            if ![n, ix, iy].into_iter().all(given) { return }
            // SAFETY: n is an initialized Fortran scalar.
            if unsafe { n.read_unaligned() } <= 0 || !given(c) || !given(s) { return }
            // SAFETY: initialized Fortran scalars, and the same vector contract as CBLAS.
            unsafe { $cb(*n, x, *ix, y, *iy, *c, *s) };
        }
    };
}
vector_rotation!(cblas_srot, srot_, f32, f32, |x, y, c, s| (c*x + s*y, c*y - s*x));
vector_rotation!(cblas_drot, drot_, f64, f64, |x, y, c, s| (c*x + s*y, c*y - s*x));
macro_rules! complex_rotation {
    ($cb:ident, $f:ident, $r:ty) => {
        vector_rotation!($cb, $f, [$r; 2], $r, |[xr, xi]: [$r; 2], [yr, yi]: [$r; 2], c, s| {
            ([c*xr + s*yr, c*xi + s*yi], [c*yr - s*xr, c*yi - s*xi])
        });
    };
}
complex_rotation!(cblas_csrot, csrot_, f32);
complex_rotation!(cblas_zdrot, zdrot_, f64);

macro_rules! modified_rotation {
    ($cb:ident, $f:ident, $t:ty) => {
        #[no_mangle] pub unsafe extern "C" fn $cb(n: BlasInt, x: *mut $t, ix: BlasInt, y: *mut $t, iy: BlasInt, p: *const $t) {
            if n <= 0 || p.is_null() { return }
            // SAFETY: P contains flag and the initialized entries for that flag only; rotate checks live vectors.
            unsafe {
                let flag = p.read_unaligned();
                if flag == -2.0 { return }
                let h = |i| p.add(i).read_unaligned();
                let [h11, h21, h12, h22] = if flag < 0.0 { [h(1), h(2), h(3), h(4)] }
                    else if flag == 0.0 { [1.0, h(2), h(3), 1.0] }
                    else { [h(1), -1.0, 1.0, h(4)] };
                rotate(n, x, ix, y, iy, |a, b| (h11*a + h12*b, h21*a + h22*b));
            }
        }
        #[no_mangle] pub unsafe extern "C" fn $f(
            n: *const BlasInt, x: *mut $t, ix: *const BlasInt, y: *mut $t, iy: *const BlasInt, p: *const $t,
        ) {
            if ![n, ix, iy].into_iter().all(given) { return }
            // SAFETY: initialized Fortran scalars and the same vector/parameter contract as CBLAS.
            unsafe { $cb(*n, x, *ix, y, *iy, p) };
        }
    };
}
modified_rotation!(cblas_srotm, srotm_, f32);
modified_rotation!(cblas_drotm, drotm_, f64);

mod generate;
mod modified;
