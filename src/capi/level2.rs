use super::{c_char, c_int, BlasInt, f_blas_tr, layout, rd_ch, storage, valid_extent, Layout};
use super::level1::Vector;

/// Positive nonempty matrix extents, returned as logical row and column strides.
fn matrix<T>(order: c_int, m: BlasInt, n: BlasInt, ld: BlasInt) -> Option<(usize, usize)> {
    let lay = layout(order)?;
    if m <= 0 || n <= 0 || ld <= 0 { return None }
    let (m, n, ld) = (usize::try_from(m).ok()?, usize::try_from(n).ok()?, usize::try_from(ld).ok()?);
    let (rows, cols) = storage(lay, m, n);
    if !valid_extent::<T>(rows, cols, ld) { return None }
    Some(if lay == Layout::RowMajor { (ld, 1) } else { (1, ld) })
}

fn operation(trans: c_int) -> Option<(bool, bool)> {
    match trans {
        111 => Some((false, false)),
        112 => Some((true, false)),
        113 => Some((true, true)),
        114 => Some((false, true)),
        _ => None,
    }
}

fn readable<T>(p: *const T) -> bool { !p.is_null() && p.is_aligned() }

macro_rules! scalar_type {
    (val, $ty:ty) => { $ty };
    (ptr, $ty:ty) => { *const $ty };
}
macro_rules! scalar {
    (val, $alpha:expr) => { $alpha };
    (ptr, $alpha:expr) => {{
        if !readable($alpha) { return }
        // SAFETY: ABI caller passes the initialized scalar by reference.
        unsafe { $alpha.read() }
    }};
}
macro_rules! forward {
    (val, $alpha:expr) => { scalar!(ptr, $alpha) };
    (ptr, $alpha:expr) => { $alpha };
}
macro_rules! complex_add {
    ($ty:ty) => { |[ar, ai]: [$ty; 2], [br, bi]: [$ty; 2]| [ar + br, ai + bi] };
}
macro_rules! complex_mul {
    ($ty:ty) => { |[ar, ai]: [$ty; 2], [br, bi]: [$ty; 2]| [ar * br - ai * bi, ar * bi + ai * br] };
}
macro_rules! complex_conj {
    ($ty:ty) => { |[r, i]: [$ty; 2]| [r, -i] };
}

mod gemv;
mod ger;
mod triangular;
mod triangular_ops;
mod triangular_storage;
mod triangular_compact;
mod structured;
mod gbmv;
