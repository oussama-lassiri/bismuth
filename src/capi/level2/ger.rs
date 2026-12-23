use super::*;

fn bad_ger(name: Routine, order: c_int, m: BlasInt, n: BlasInt, ix: BlasInt,
    iy: BlasInt, ld: BlasInt) -> bool {
    let (m, n) = row_major_pair(order, m, n);
    let (ix, iy) = row_major_pair(order, ix, iy);
    invalid(name, &[(0, layout(order).is_none()), (1, m < 0), (2, n < 0),
        (5, ix == 0), (7, iy == 0), (9, ld < m.max(1))])
}

macro_rules! ger {
    ($t:ty, $mode:ident, $cblas:ident, $fortran:ident, $zero:expr, $add:expr, $mul:expr, $y:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, m: BlasInt, n: BlasInt, al: scalar_type!($mode, $t), x: *const $t, ix: BlasInt,
            y: *const $t, iy: BlasInt, a: *mut $t, ld: BlasInt,
        ) {
            if bad_ger(const { routine(stringify!($cblas)) }, order, m, n, ix, iy, ld) { return }
            let Some((rs, cs)) = matrix::<$t>(order, m, n, ld) else { return };
            let alpha = scalar!($mode, al);
            if alpha == $zero || !readable(a) { return }
            let (Some(vx), Some(vy)) = (Vector::new(m, x, ix), Vector::new(n, y, iy)) else { return };
            let (add, mul, transform_y) = ($add, $mul, $y);
            for (j, yi) in vy.indices().enumerate() {
                // SAFETY: Y is initialized at all validated live offsets.
                let yj = transform_y(unsafe { y.add(yi).read_unaligned() });
                if yj == $zero { continue }
                let amp = mul(alpha, yj);
                for (i, xi) in vx.indices().enumerate() {
                    // SAFETY: X and A are initialized at validated live offsets; A is writable.
                    unsafe {
                        let p = a.add(i * rs + j * cs);
                        p.write_unaligned(add(p.read_unaligned(), mul(x.add(xi).read_unaligned(), amp)));
                    }
                }
            }
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            m: *const BlasInt, n: *const BlasInt, al: *const $t, x: *const $t, ix: *const BlasInt,
            y: *const $t, iy: *const BlasInt, a: *mut $t, ld: *const BlasInt,
        ) {
            if ![m, n, ld, ix, iy].into_iter().all(readable) { return }
            // SAFETY: Fortran caller provides the dimension and increment pointers.
            let (m, n, ld, ix, iy) = unsafe { (*m, *n, *ld, *ix, *iy) };
            if bad_ger(const { routine(stringify!($fortran)) }, 102, m, n, ix, iy, ld) { return }
            if m <= 0 || n <= 0 { return }
            let al = forward!($mode, al);
            // SAFETY: operands are passed through to the validated column-major CBLAS entry point.
            unsafe { $cblas(102, m, n, al, x, ix, y, iy, a, ld) }
        }
    };
}

ger!(f32, val, cblas_sger, sger_, 0.0, |a, b| a + b, |a, b| a * b, |y| y);
ger!(f64, val, cblas_dger, dger_, 0.0, |a, b| a + b, |a, b| a * b, |y| y);
ger!([f32; 2], ptr, cblas_cgeru, cgeru_, [0.0; 2], complex_add!(f32), complex_mul!(f32), |y| y);
ger!([f32; 2], ptr, cblas_cgerc, cgerc_, [0.0; 2], complex_add!(f32), complex_mul!(f32), complex_conj!(f32));
ger!([f64; 2], ptr, cblas_zgeru, zgeru_, [0.0; 2], complex_add!(f64), complex_mul!(f64), |y| y);
ger!([f64; 2], ptr, cblas_zgerc, zgerc_, [0.0; 2], complex_add!(f64), complex_mul!(f64), complex_conj!(f64));
