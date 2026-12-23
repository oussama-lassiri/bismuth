use super::*;

fn bad_ger(name: Routine, order: c_int, m: BlasInt, n: BlasInt, ix: BlasInt,
    iy: BlasInt, ld: BlasInt) -> bool {
    let (m, n) = row_major_pair(order, m, n);
    let (ix, iy) = row_major_pair(order, ix, iy);
    invalid(name, &[(0, layout(order).is_none()), (1, m < 0), (2, n < 0),
        (5, ix == 0), (7, iy == 0), (9, ld < m.max(1))])
}

/// `A += alpha x y^T`, or with `conj(y)`, along the lines of adjacent elements of A.
/// # Safety
/// The matrix, whose rows are `rs` and columns `cs` elements apart, and the vectors are live and initialized.
#[allow(clippy::too_many_arguments)]
unsafe fn rank_one<T: Scalar>(m: BlasInt, n: BlasInt, alpha: T, (x, ix): (*const T, BlasInt), (y, iy): (*const T, BlasInt), conj: bool, a: *mut T, (rs, cs): (usize, usize)) {
    if alpha == T::default() || !readable(a) { return }
    let (Some(vx), Some(vy)) = (Vector::new(m, x, ix), Vector::new(n, y, iy)) else { return };
    let (columns, rows) = ((y, vy, conj), (x, vx, false));
    let ((outer, vo, conj_outer), (inner, vi, conj_inner), step) = if rs == 1 { (columns, rows, cs) } else { (rows, columns, rs) };
    for (k, i) in vo.indices().enumerate() {
        // SAFETY: both vectors are initialized at their live offsets, and line k of A holds as many elements as `inner`.
        unsafe {
            let v = outer.add(i).read_unaligned();
            if v == T::default() { continue }
            add_scaled(vi.len, alpha.mul(if conj_outer { v.conj() } else { v }), conj_inner, vi.line(inner), (a.add(k * step), 1));
        }
    }
}

macro_rules! ger {
    ($t:ty, $mode:ident, $cblas:ident, $fortran:ident, $conj:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, m: BlasInt, n: BlasInt, al: scalar_type!($mode, $t), x: *const $t, ix: BlasInt,
            y: *const $t, iy: BlasInt, a: *mut $t, ld: BlasInt,
        ) {
            if bad_ger(const { routine(stringify!($cblas)) }, order, m, n, ix, iy, ld) { return }
            let Some((rs, cs)) = matrix::<$t>(order, m, n, ld) else { return };
            let alpha = scalar!($mode, al);
            // SAFETY: the stored matrix extent was checked.
            unsafe { rank_one(m, n, alpha, (x, ix), (y, iy), $conj, a, (rs, cs)) }
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            m: *const BlasInt, n: *const BlasInt, al: *const $t, x: *const $t, ix: *const BlasInt,
            y: *const $t, iy: *const BlasInt, a: *mut $t, ld: *const BlasInt,
        ) {
            if ![m, n, ld, ix, iy].into_iter().all(given) { return }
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

ger!(f32, val, cblas_sger, sger_, false);
ger!(f64, val, cblas_dger, dger_, false);
ger!([f32; 2], ptr, cblas_cgeru, cgeru_, false);
ger!([f32; 2], ptr, cblas_cgerc, cgerc_, true);
ger!([f64; 2], ptr, cblas_zgeru, zgeru_, false);
ger!([f64; 2], ptr, cblas_zgerc, zgerc_, true);
