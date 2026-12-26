use super::*;

/// Adds `alpha x x*`, or `alpha x y* + conj(alpha) y x*`. `scale` multiplies an element by `alpha`.
/// Caller provides initialized input vectors and an initialized, writable output
/// triangle (only real diagonal components need be initialized for Hermitian A).
#[allow(clippy::too_many_arguments)]
unsafe fn apply<T: Scalar, A: Copy + Default + PartialEq>(
    tri: Triangle, n: BlasInt, alpha: A, x: *const T, ix: BlasInt, y: Option<(*const T, BlasInt)>, a: *mut T, scale: fn(A, T) -> T,
) {
    if ix == 0 || y.is_some_and(|(_, iy)| iy == 0) || alpha == A::default() || !readable(a) { return }
    let Some(vx) = Vector::new(n, x, ix) else { return };
    let x = vx.line(x);
    let y = match y {
        Some((y, iy)) => {
            let Some(vy) = Vector::new(n, y, iy) else { return };
            Some(vy.line(y))
        }
        None => None,
    };
    for j in 0..tri.n {
        let (off, start) = tri.line(j);
        // Line j of A gains f v, or f conj(v) in a row-major matrix. The factor with alpha is formed first, as in
        // the loops of the reference BLAS, not the product of two elements. It can underflow or overflow itself.
        let update = |(v, sv): (*const T, isize), (w, sw): (*const T, isize), second: bool| {
            // SAFETY: all vector elements are initialized. Of a diagonal element only the real part is read.
            unsafe {
                let (vj, wj) = (v.offset(j as isize * sv).read_unaligned(), w.offset(j as isize * sw).read_unaligned());
                // conj(alpha) z is the conjugate of alpha conj(z).
                let f = match (tri.row_major, second) {
                    (false, false) => scale(alpha, wj.conj()),
                    (false, true) => scale(alpha, wj).conj(),
                    (true, false) => scale(alpha, wj),
                    (true, true) => scale(alpha, wj.conj()).conj(),
                };
                add_scaled(off.len(), f, tri.row_major, (v.wrapping_offset(off.start as isize * sv), sv), (a.wrapping_add(start + off.start), 1));
                let d = a.add(start + j);
                d.write_unaligned(T::read_real(d).add(f.mul(if tri.row_major { vj.conj() } else { vj })).real());
            }
        };
        let Some(y) = y else {
            // As in OpenBLAS, 0 leaves its line as it is, also next to infinite elements, but not in a Hermitian update,
            // whose alpha has another type.
            // SAFETY: all vector elements are initialized.
            let zero = size_of::<A>() == size_of::<T>() && unsafe { x.0.offset(j as isize * x.1).read_unaligned() } == T::default();
            if !zero { update(x, x, false) }
            continue
        };
        update(if tri.row_major { y } else { x }, if tri.row_major { x } else { y }, false);
        update(if tri.row_major { x } else { y }, if tri.row_major { y } else { x }, true);
    }
}

mod entries;
