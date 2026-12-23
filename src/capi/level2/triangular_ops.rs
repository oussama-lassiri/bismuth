use super::Vector;

#[derive(Clone, Copy)]
pub(super) struct TriOps<T> {
    add: fn(T, T) -> T,
    sub: fn(T, T) -> T,
    mul: fn(T, T) -> T,
    div: fn(T, T) -> T,
    conj: fn(T) -> T,
}

pub(super) const REAL32: TriOps<f32> = TriOps { add: |a, b| a + b, sub: |a, b| a - b, mul: |a, b| a * b, div: |a, b| a / b, conj: |a| a };
pub(super) const REAL64: TriOps<f64> = TriOps { add: |a, b| a + b, sub: |a, b| a - b, mul: |a, b| a * b, div: |a, b| a / b, conj: |a| a };
pub(super) const COMPLEX32: TriOps<[f32; 2]> = TriOps {
    add: complex_add!(f32), sub: |[ar, ai], [br, bi]| [ar - br, ai - bi],
    mul: complex_mul!(f32), div: |a, b| crate::zlu::div(a.map(f64::from), b.map(f64::from)).map(|v| v as f32), conj: complex_conj!(f32),
};
pub(super) const COMPLEX64: TriOps<[f64; 2]> = TriOps {
    add: complex_add!(f64), sub: |[ar, ai], [br, bi]| [ar - br, ai - bi],
    mul: complex_mul!(f64), div: crate::zlu::div, conj: complex_conj!(f64),
};

/// The vector is initialized and writable. The referenced triangle is readable at
/// the offsets returned by `matrix_offset`; unit diagonal and absent bands are not read.
#[inline]
pub(super) unsafe fn apply<T: Copy>(
    a: *const T, x: *mut T, v: Vector, n: usize, width: usize,
    (upper, unit, conjugate, solve): (bool, bool, bool, bool),
    matrix_offset: impl Fn(usize, usize) -> usize, ops: TriOps<T>,
) {
    let read_a = |i, j| {
        // SAFETY: every requested A offset is in the referenced stored triangle.
        let z = unsafe { a.add(matrix_offset(i, j)).read_unaligned() };
        if conjugate { (ops.conj)(z) } else { z }
    };
    for k in 0..n {
        let i = if upper == solve { n - 1 - k } else { k };
        let cells = if upper { i + 1..n.min(i + 1 + width) } else { i.saturating_sub(width)..i };
        // SAFETY: only initialized vector cells at checked offsets are read and written.
        unsafe {
            let p = x.add(v.at(i));
            let mut total = p.read_unaligned();
            if !solve && !unit { total = (ops.mul)(read_a(i, i), total); }
            for j in cells {
                let contribution = (ops.mul)(read_a(i, j), x.add(v.at(j)).read_unaligned());
                total = if solve { (ops.sub)(total, contribution) } else { (ops.add)(total, contribution) };
            }
            if solve && !unit { total = (ops.div)(total, read_a(i, i)); }
            p.write_unaligned(total);
        }
    }
}
