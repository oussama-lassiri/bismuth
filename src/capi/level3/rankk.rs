use super::*;

type Gemm<T, Tr> = fn(Layout, Tr, Tr, usize, usize, usize, T, &[T], usize, &[T], usize, T, &mut [T], usize);

/// Updates the selected triangle, staging A and B before writing any potentially
/// aliased output. The diagonal callbacks let HER2K consume just the real part.
///
/// # Safety
/// The ABI caller supplies the initialized, used input cells and writable output triangle.
unsafe fn rankk<T: Copy + Default + PartialEq, Tr: Copy>(
    lay: Layout, up: Uplo, ta: Tr, tb: Tr, no_trans: bool, n: usize, k: usize, alpha: T,
    a: *const T, lda: usize, b: Option<(*const T, usize, T)>, beta: T, c: *mut T, ldc: usize,
    gemm: Gemm<T, Tr>, add: fn(T, T) -> T, mul: fn(T, T) -> T, one: T,
    read_diag: unsafe fn(*const T) -> T, real_diag: fn(T) -> T,
) {
    let zero = T::default();
    let product = alpha != zero && k != 0;
    if (!product && beta == one) || !valid(c, n, n, ldc) { return }
    let (ar, ac) = if no_trans { (n, k) } else { (k, n) };
    let (minor, major) = storage(lay, ar, ac);
    let mut result = Vec::new();
    if product {
        if !valid(a, minor, major, lda) || b.is_some_and(|(b, ldb, _)| !valid(b, minor, major, ldb)) { return }
        // SAFETY: the initialized matrix extents were validated; padding is not copied.
        let sa = unsafe { rect_ref(a, minor, major, lda) };
        // SAFETY: same invariants as for sa; only rank-2k references the second input.
        let sb = b.map(|(b, ldb, _)| unsafe { rect_ref(b, minor, major, ldb) });
        let rhs = sb.as_deref().unwrap_or(&sa);
        crate::extend(&mut result, n * n, zero);
        gemm(lay, ta, tb, n, n, k, alpha, &sa, minor, rhs, minor, zero, &mut result, n);
        if let Some((_, _, alpha2)) = b {
            gemm(lay, ta, tb, n, n, k, alpha2, rhs, minor, &sa, minor, one, &mut result, n);
        }
    }

    let part = stored_uplo(lay, up);
    for j in 0..n {
        for i in live_rows(Some(part), n, j) {
            // SAFETY: only the selected cells are accessed. Beta zero never reads them;
            // read_diag only loads the scalar component(s) declared initialized by the ABI.
            unsafe {
                let dst = c.add(j * ldc + i);
                let old = if beta == zero { zero } else {
                    mul(beta, if i == j { read_diag(dst) } else { dst.read_unaligned() })
                };
                let value = if product { add(result[j * n + i], old) } else { old };
                dst.write_unaligned(if i == j { real_diag(value) } else { value });
            }
        }
    }
}

mod symmetric;
mod hermitian;
