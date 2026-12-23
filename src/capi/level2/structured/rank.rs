use super::*;

/// Caller provides initialized input vectors and an initialized, writable output
/// triangle (only real diagonal components need be initialized for Hermitian A).
unsafe fn apply<T: Copy + Default + PartialEq>(
    tri: Triangle, n: BlasInt, alpha: T, x: *const T, ix: BlasInt, y: Option<(*const T, BlasInt)>, a: *mut T,
    add: fn(T, T) -> T, mul: fn(T, T) -> T, scale: fn(T, T) -> T, conj: fn(T) -> T,
    read_diag: unsafe fn(*const T) -> T, real_diag: fn(T) -> T,
) {
    if ix == 0 || y.is_some_and(|(_, iy)| iy == 0) || alpha == T::default() || !readable(a) { return }
    let Some(vx) = Vector::new(n, x, ix) else { return };
    let y = match y {
        Some((y, iy)) => {
            let Some(vy) = Vector::new(n, y, iy) else { return };
            Some((y, vy))
        }
        None => None,
    };
    let adjoint = conj(alpha);
    for (i, j, ij) in tri.cells() {
        // SAFETY: accesses only validated live cells; for a Hermitian diagonal
        // read_diag loads just its real component, and real_diag writes +0 imaginary.
        unsafe {
            let xi = x.add(vx.at(i)).read_unaligned();
            let xj = conj(x.add(vx.at(j)).read_unaligned());
            let term = if let Some((y, vy)) = y {
                let yi = y.add(vy.at(i)).read_unaligned();
                let yj = conj(y.add(vy.at(j)).read_unaligned());
                add(mul(xi, scale(alpha, yj)), mul(yi, scale(adjoint, xj)))
            } else {
                // Scale before forming the product so x_i*x_j does not underflow
                // or overflow on its own when the scaled result is representable.
                mul(xi, scale(alpha, xj))
            };
            let dst = a.add(ij);
            if i == j {
                dst.write_unaligned(real_diag(add(read_diag(dst), term)));
            } else {
                dst.write_unaligned(add(dst.read_unaligned(), term));
            }
        }
    }
}

mod entries;
