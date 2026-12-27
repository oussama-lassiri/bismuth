use super::*;
use super::grouped::batch_trans;
use crate::capi::diagnostic::{invalid, routine_with_space};

/// Reports an illegal shape with the numbers of GEMM, as OpenBLAS does, and then a negative count with its own number.
fn refused(name: Routine, shape: Shape, count: BlasInt) -> bool {
    if count == 0 && layout(shape.order).is_some() { return true }
    shape.invalid(name) || invalid(name, &[(17, count < 0)]) || count == 0
}

fn byte_step<T>(storage: (usize, usize, usize), stride: BlasInt, n: usize, units: usize) -> Option<isize> {
    if n == 1 { return Some(0) }
    let step = isize::try_from(stride).ok()?.checked_mul(units as isize)?;
    let last = step.checked_mul(isize::try_from(n - 1).ok()?)?.unsigned_abs();
    let (r, c, ld) = storage;
    let bytes = dims(Layout::ColMajor, r, c, ld) * size_of::<T>();
    (bytes.checked_add(last)? <= isize::MAX as usize).then_some(step)
}

unsafe fn run<T: Copy + Default + PartialEq>(
    shape: Shape, alpha: T, a: *const T, b: *const T, beta: T, c: *mut T,
    strides: [BlasInt; 3], count: BlasInt, ops: Ops<T>,
) {
    if count <= 0 { return }
    let (Some(stored), Ok(count)) = (shape.storage::<T>(), usize::try_from(count)) else { return };
    let active = alpha != T::default() && shape.size[2] != 0;
    let step = |i| byte_step::<T>(stored[i], strides[i], count, ops.stride_bytes);
    let Some(sc) = step(2) else { return };
    let (sa, sb) = if active {
        let (Some(sa), Some(sb)) = (step(0), step(1)) else { return };
        (sa, sb)
    } else { (0, 0) };
    for i in 0..count {
        let i = i as isize;
        // SAFETY: checked arithmetic bounds every displacement; the caller provides live storage for each member.
        unsafe { gemm(shape, stored, alpha, a.wrapping_byte_offset(i * sa), b.wrapping_byte_offset(i * sb),
            beta, c.wrapping_byte_offset(i * sc), ops) };
    }
}

macro_rules! scalar_type {
    (val, $t:ty) => { $t };
    (ptr, $t:ty) => { *const $t };
}
macro_rules! scalar {
    (val, $x:expr) => { $x };
    (ptr, $x:expr) => {{
        if !array_ok($x, 1) { return }
        // SAFETY: the caller passes a readable initialized scalar pointer.
        unsafe { $x.read_unaligned() }
    }};
}
macro_rules! forward {
    (val, $x:expr) => { scalar!(ptr, $x) };
    (ptr, $x:expr) => { $x };
}

macro_rules! strided {
    ($cblas:ident, $fortran:ident, $t:ty, $mode:ident, $ops:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, ta: c_int, tb: c_int, m: BlasInt, n: BlasInt, k: BlasInt,
            alpha: scalar_type!($mode, $t), a: *const $t, lda: BlasInt, sa: BlasInt,
            b: *const $t, ldb: BlasInt, sb: BlasInt, beta: scalar_type!($mode, $t), c: *mut $t, ldc: BlasInt, sc: BlasInt, count: BlasInt,
        ) {
            ffi(|| {
                let shape = Shape { order, trans: [ta, tb], size: [m, n, k], ld: [lda, ldb, ldc] };
                if refused(const { routine_with_space(stringify!($cblas)) }, shape, count) || m == 0 || n == 0 { return }
                let alpha = if k == 0 { <$t>::default() } else { scalar!($mode, alpha) };
                let beta = scalar!($mode, beta);
                // SAFETY: run validates member sizes before accessing caller-provided matrices.
                unsafe { run(shape, alpha, a, b, beta, c, [sa, sb, sc], count, $ops) };
            });
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            ta: *const c_char, tb: *const c_char, m: *const BlasInt, n: *const BlasInt, k: *const BlasInt,
            alpha: *const $t, a: *const $t, lda: *const BlasInt, sa: *const BlasInt,
            b: *const $t, ldb: *const BlasInt, sb: *const BlasInt, beta: *const $t,
            c: *mut $t, ldc: *const BlasInt, sc: *const BlasInt, count: *const BlasInt,
        ) {
            ffi(|| {
                if ![m, n, k, lda, ldb, ldc, sa, sb, sc, count].into_iter().all(given) { return }
                // SAFETY: the Fortran caller provides the dimensions and transposition flags by reference.
                let (ta, tb, m, n, k, lda, ldb, ldc, count) = unsafe {
                    (batch_trans(rd_ch(ta)), batch_trans(rd_ch(tb)), *m, *n, *k, *lda, *ldb, *ldc, *count)
                };
                let shape = Shape { order: 102, trans: [ta, tb], size: [m, n, k], ld: [lda, ldb, ldc] };
                if refused(const { routine_with_space(stringify!($fortran)) }, shape, count) || m == 0 || n == 0 { return }
                let unused = <$t>::default();
                let alpha = if k == 0 { &unused } else { alpha };
                let (alpha, beta) = (forward!($mode, alpha), forward!($mode, beta));
                // SAFETY: forward passes the referenced scalars to the checked column-major CBLAS routine.
                unsafe { $cblas(102, ta, tb, m, n, k, alpha, a, lda, *sa, b, ldb, *sb, beta, c, ldc, *sc, count) };
            });
        }
    };
}

strided!(cblas_sgemm_batch_strided, sgemm_batch_strided_, f32, val, S);
strided!(cblas_dgemm_batch_strided, dgemm_batch_strided_, f64, val, D);
strided!(cblas_cgemm_batch_strided, cgemm_batch_strided_, [f32; 2], ptr, C);
strided!(cblas_zgemm_batch_strided, zgemm_batch_strided_, [f64; 2], ptr, Z);

#[test]
fn an_illegal_count_is_reported() {
    use crate::capi::diagnostic::reported;
    let (x, mut out) = ([2.0f64; 2], [7.0f64; 2]);
    let mut call = |order, m, count| (reported(|| {
        // SAFETY: up to two products of 1 x 1 matrices, whose numbers lie next to each other.
        unsafe { cblas_dgemm_batch_strided(order, 111, 111, m, 1, 1, 1.0, x.as_ptr(), 1, 1, x.as_ptr(), 1, 1, 0.0, out.as_mut_ptr(), 1, 1, count) }
    }), out);
    let named = |number| vec![("DGEMM_BATCH_STRIDED".to_string(), number)];
    assert_eq!(call(102, 1, -1), (named(17), [7.0; 2]));
    assert_eq!(call(102, -1, -1), (named(3), [7.0; 2])); // the first illegal argument counts
    for count in [-1, 0, 1] { assert_eq!(call(99, 1, count), (named(0), [7.0; 2])) }
    assert_eq!(call(102, 1, 0), (vec![], [7.0; 2]));
    assert_eq!(call(102, 1, 2), (vec![], [4.0; 2]));
}
