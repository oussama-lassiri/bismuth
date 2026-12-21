//! OpenBLAS batch entry points on the same live-storage GEMM ABI as individual calls.
use super::*;

mod grouped;
mod strided;
mod three_m;

#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) order: c_int,
    pub(super) trans: [c_int; 2],
    pub(super) size: [BlasInt; 3],
    pub(super) ld: [BlasInt; 3],
}

impl Shape {
    fn invalid(self, name: Routine) -> bool {
        let [ta, tb] = self.trans;
        let [m, n, k] = self.size;
        let [lda, ldb, ldc] = self.ld;
        bad_gemm(name, self.order, ta, tb, m, n, k, lda, ldb, ldc)
    }

    fn storage<T>(self) -> Option<[(usize, usize, usize); 3]> {
        let lay = layout(self.order)?;
        let [m, n, k] = self.size;
        if m <= 0 || n <= 0 || k < 0 { return None }
        let [Ok(m), Ok(n), Ok(k)] = self.size.map(usize::try_from) else { return None };
        let ranges = [operand_shape(self.trans[0], m, k)?, operand_shape(self.trans[1], k, n)?, (m, n)];
        let mut stored = [(0, 0, 0); 3];
        for (i, (r, c)) in ranges.into_iter().enumerate() {
            let (r, c) = storage(lay, r, c);
            let ld = usize::try_from(self.ld[i]).ok()?;
            if !valid_extent::<T>(r, c, ld) { return None }
            stored[i] = (r, c, ld);
        }
        Some(stored)
    }
}

fn operand_shape(op: c_int, m: usize, n: usize) -> Option<(usize, usize)> {
    match op {
        111 | 114 => Some((m, n)),
        112 | 113 => Some((n, m)),
        _ => None,
    }
}

fn array_ok<T>(ptr: *const T, n: usize) -> bool {
    n == 0 || !ptr.is_null() && ptr.is_aligned() && n <= isize::MAX as usize / size_of::<T>()
}

type GemmCall<T> = unsafe fn(Shape, T, *const T, *const T, T, *mut T);
#[derive(Clone, Copy)]
pub(super) struct Ops<T> {
    gemm: GemmCall<T>,
    conj: fn(T) -> T,
    stride_bytes: usize,
}

/// Calls one GEMM after converting conjugate-without-transpose to compact ordinary storage if needed.
unsafe fn gemm<T: Copy + Default + PartialEq>(
    mut shape: Shape, packed: [(usize, usize, usize); 3], alpha: T, a: *const T, b: *const T, beta: T, c: *mut T, ops: Ops<T>,
) {
    let mut operands = [a, b];
    let mut copies = [None, None];
    for i in 0..2 {
        if shape.trans[i] != 114 { continue }
        shape.trans[i] = 111;
        if alpha == T::default() || shape.size[2] == 0 || size_of::<T>() == ops.stride_bytes { continue }
        let (r, n, ld) = packed[i];
        if operands[i].is_null() { return }
        // SAFETY: the caller supplies the initialized operand at its validated extent. col_ref stages live cells only.
        let mut copy = unsafe { col_ref(operands[i], r, n, ld) };
        for x in copy.to_mut() { *x = (ops.conj)(*x) }
        copies[i] = Some(copy);
        operands[i] = copies[i].as_ref().unwrap().as_ptr();
        shape.ld[i] = r as BlasInt;
    }
    // SAFETY: foreign operands are forwarded unchanged or point at initialized compact copies.
    unsafe { (ops.gemm)(shape, alpha, operands[0], operands[1], beta, c) };
}

pub(super) unsafe fn conj_no_trans<T: Copy + Default + PartialEq>(
    shape: Shape, alpha: impl FnOnce() -> T, a: *const T, b: *const T, beta: impl FnOnce() -> T, c: *mut T, ops: Ops<T>,
) {
    let Some(stored) = shape.storage::<T>() else { return };
    let alpha = if shape.size[2] == 0 { T::default() } else { alpha() };
    // SAFETY: the ABI caller supplies live cells of the validated shape.
    unsafe { gemm(shape, stored, alpha, a, b, beta(), c, ops) };
}

macro_rules! ops {
    ($name:ident, $gemm:ident, $ty:ty, $scalar:ty, $pass:expr, $conj:expr) => {
        pub(super) const $name: Ops<$ty> = Ops {
            gemm: |s, al, a, b, be, c| {
                let [m, n, k] = s.size;
                let [lda, ldb, ldc] = s.ld;
                // SAFETY: the dispatcher supplies validated shape and the caller's live cells.
                unsafe { $gemm(s.order, s.trans[0], s.trans[1], m, n, k, ($pass)(&al), a, lda, b, ldb, ($pass)(&be), c, ldc) };
            },
            conj: $conj,
            stride_bytes: size_of::<$scalar>(),
        };
    };
}
ops!(S, cblas_sgemm, f32, f32, |x: &f32| *x, |x| x);
ops!(D, cblas_dgemm, f64, f64, |x: &f64| *x, |x| x);
ops!(C, cblas_cgemm, [f32; 2], f32, |x: &[f32; 2]| x as *const _, |[r, i]| [r, -i]);
ops!(Z, cblas_zgemm, [f64; 2], f64, |x: &[f64; 2]| x as *const _, |[r, i]| [r, -i]);
