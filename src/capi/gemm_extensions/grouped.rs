use super::*;
use crate::capi::diagnostic::{invalid, report, routine_with_space};

struct Grouped<T> {
    dimensions: [*const BlasInt; 3],
    ld: [*const BlasInt; 3],
    scalars: [*const T; 2],
    a: *const *const T,
    b: *const *const T,
    c: *const *mut T,
    sizes: *const BlasInt,
}

/// The number of groups, or nothing if there is no work or an illegal argument, which is reported.
fn groups(name: Routine, order: c_int, count: BlasInt) -> Option<usize> {
    if invalid(name, &[(0, layout(order).is_none()), (14, count < 0)]) { return None }
    usize::try_from(count).ok().filter(|&count| count > 0)
}

unsafe fn run<T: Copy + Default + PartialEq>(
    name: Routine, order: c_int, count: usize, data: Grouped<T>, flags: impl Fn(usize) -> [c_int; 2], ops: Ops<T>,
) {
    if !data.dimensions.into_iter().chain(data.ld).chain([data.sizes]).all(|p| array_ok(p, count)) { return }
    // SAFETY: ABI caller provides one initialized size per group, with validated array extent.
    let sizes: Vec<_> = (0..count).map(|group| unsafe { data.sizes.add(group).read_unaligned() }).collect();
    let Some(total) = sizes.iter().try_fold(0usize, |sum, &size| sum.checked_add(usize::try_from(size).ok()?))
        .filter(|&total| total <= isize::MAX as usize / size_of::<*const T>()) else {
        report(name, 15); // a negative or impossible group size
        return;
    };
    let shape = |group| {
        // SAFETY: each dimension and leading dimension table has one initialized entry per group.
        let (size, ld) = unsafe { (data.dimensions.map(|p| p.add(group).read_unaligned()), data.ld.map(|p| p.add(group).read_unaligned())) };
        Shape { order, trans: flags(group), size, ld }
    };
    // Validate the entire batch before computing any result, as OpenBLAS does.
    if (0..count).any(|group| shape(group).invalid(name)) { return }
    let mut start = 0;
    for (group, &count) in sizes.iter().enumerate() {
        let end = start + count as usize;
        if start != end {
            let shape = shape(group);
            let size = shape.size;
            if let Some(stored) = shape.storage::<T>() {
                let [al, be] = data.scalars;
                if !array_ok(be, sizes.len()) || (size[2] > 0 && !array_ok(al, sizes.len())) || !array_ok(data.c, total) { return }
                // SAFETY: caller provides initialized scalars for each active group.
                let (alpha, beta) = unsafe { (if size[2] == 0 { T::default() } else { al.add(group).read_unaligned() }, be.add(group).read_unaligned()) };
                let active = alpha != T::default();
                if active && (!array_ok(data.a, total) || !array_ok(data.b, total)) { return }
                for i in start..end {
                    // SAFETY: pointer tables contain one initialized pointer per member; A/B are ignored when no product is used.
                    unsafe {
                        let (a, b) = if active { (data.a.add(i).read_unaligned(), data.b.add(i).read_unaligned()) } else { (std::ptr::null(), std::ptr::null()) };
                        gemm(shape, stored, alpha, a, b, beta, data.c.add(i).read_unaligned(), ops);
                    }
                }
            }
        }
        start = end;
    }
}

macro_rules! grouped {
    ($cblas:ident, $fortran:ident, $t:ty, $ops:expr) => {
        #[no_mangle] pub unsafe extern "C" fn $cblas(
            order: c_int, ta: *const c_int, tb: *const c_int,
            m: *const BlasInt, n: *const BlasInt, k: *const BlasInt,
            alpha: *const $t, a: *const *const $t, lda: *const BlasInt, b: *const *const $t, ldb: *const BlasInt,
            beta: *const $t, c: *const *mut $t, ldc: *const BlasInt, count: BlasInt, sizes: *const BlasInt,
        ) {
            ffi(|| {
                let name = const { routine_with_space(stringify!($cblas)) };
                let Some(count) = groups(name, order, count) else { return };
                if ![ta, tb].into_iter().all(|p| array_ok(p, count)) { return }
                let data = Grouped { dimensions: [m, n, k], ld: [lda, ldb, ldc], scalars: [alpha, beta], a, b, c, sizes };
                // SAFETY: validated flag array extent; the caller initializes one entry per group.
                unsafe { run(name, order, count, data, |g| [ta.add(g).read_unaligned(), tb.add(g).read_unaligned()], $ops) };
            });
        }

        #[no_mangle] pub unsafe extern "C" fn $fortran(
            ta: *const c_char, tb: *const c_char, m: *const BlasInt, n: *const BlasInt, k: *const BlasInt,
            alpha: *const $t, a: *const *const $t, lda: *const BlasInt, b: *const *const $t, ldb: *const BlasInt,
            beta: *const $t, c: *const *mut $t, ldc: *const BlasInt, count: *const BlasInt, sizes: *const BlasInt,
        ) {
            ffi(|| {
                if !array_ok(count, 1) { return }
                // SAFETY: Fortran caller provides the group count by reference.
                let count = unsafe { count.read_unaligned() };
                let name = const { routine_with_space(stringify!($fortran)) };
                let Some(count) = groups(name, 102, count) else { return };
                if ![ta, tb].into_iter().all(|p| array_ok(p, count)) { return }
                let data = Grouped { dimensions: [m, n, k], ld: [lda, ldb, ldc], scalars: [alpha, beta], a, b, c, sizes };
                // SAFETY: validated flag array extent; the caller initializes one entry per group.
                unsafe { run(name, 102, count, data,
                    |g| [batch_trans(rd_ch(ta.add(g))), batch_trans(rd_ch(tb.add(g)))], $ops) };
            });
        }
    };
}

pub(super) fn batch_trans(flag: u8) -> c_int {
    f_blas_tr(flag).unwrap_or(0)
}

grouped!(cblas_sgemm_batch, sgemm_batch_, f32, S);
grouped!(cblas_dgemm_batch, dgemm_batch_, f64, D);
grouped!(cblas_cgemm_batch, cgemm_batch_, [f32; 2], C);
grouped!(cblas_zgemm_batch, zgemm_batch_, [f64; 2], Z);

#[test]
fn an_illegal_group_count_is_reported() {
    use crate::capi::diagnostic::reported;
    let (ops, one, x) = ([111; 1], [1 as BlasInt; 1], [1.0f64; 1]);
    let (inputs, mut value) = ([x.as_ptr()], 7.0);
    let outputs = [&raw mut value];
    let call = |order, count| reported(|| {
        // SAFETY: one group with one product of 1 x 1 matrices.
        unsafe {
            cblas_dgemm_batch(order, ops.as_ptr(), ops.as_ptr(), one.as_ptr(), one.as_ptr(), one.as_ptr(), x.as_ptr(), inputs.as_ptr(),
                one.as_ptr(), inputs.as_ptr(), one.as_ptr(), x.as_ptr(), outputs.as_ptr(), one.as_ptr(), count, one.as_ptr())
        }
    });
    let name = || "DGEMM_BATCH".to_string();
    assert_eq!(call(102, -1), [(name(), 14)]);
    for count in [-1, 0, 1] { assert_eq!(call(99, count), [(name(), 0)]) }
    assert_eq!(call(102, 0), []);
    // SAFETY: a negative count is refused before any other argument is used.
    let seen = reported(|| unsafe {
        use std::ptr::null;
        dgemm_batch_(null(), null(), null(), null(), null(), null(), null(), null(), null(), null(), null(), null(), null(), &-2, null())
    });
    assert_eq!(seen, [(name(), 14)]);
    // SAFETY: as in `call`.
    assert_eq!(unsafe { outputs[0].read() }, 7.0);
    assert_eq!(call(102, 1), []);
    // SAFETY: as in `call`.
    assert_eq!(unsafe { outputs[0].read() }, 8.0);
}
