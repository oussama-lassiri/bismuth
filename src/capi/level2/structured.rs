//! Use a single live-triangle traversal for dense, packed, and banded BLAS.
use super::*;
use super::super::{f_flag, stored_uplo, uplo, Uplo};

#[derive(Clone, Copy)]
enum Shape {
    Dense(BlasInt),
    Packed,
    Banded(BlasInt, BlasInt),
}

struct Triangle {
    row_major: bool,
    upper: bool,
    n: usize,
    width: usize,
    stride: usize, // zero for packed storage
    banded: bool,
}

impl Triangle {
    fn new<T>(order: c_int, up: c_int, n: BlasInt, shape: Shape) -> Option<Self> {
        let lay = layout(order)?;
        let upper = stored_uplo(lay, uplo(up)?) == Uplo::Upper;
        let len = usize::try_from(n).ok()?;
        if len == 0 { return None }
        let (width, stride, banded) = match shape {
            Shape::Dense(ld) => {
                matrix::<T>(order, n, n, ld)?;
                (len - 1, usize::try_from(ld).ok()?, false)
            }
            Shape::Packed => {
                let cells = len.checked_mul(len.checked_add(1)?)? / 2;
                if cells > isize::MAX as usize / size_of::<T>() { return None }
                (len - 1, 0, false)
            }
            Shape::Banded(k, ld) => {
                let (k, ld) = (usize::try_from(k).ok()?, usize::try_from(ld).ok()?);
                let band = k.checked_add(1)?;
                let last = if upper { band } else { 1 };
                if ld < band || !valid_extent::<T>(last, len, ld) { return None }
                (k, ld, true)
            }
        };
        Some(Self { row_major: lay == Layout::RowMajor, upper, n: len, width, stride, banded })
    }

    fn cells(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..self.n).flat_map(move |j| {
            let rows = if self.upper { j.saturating_sub(self.width)..j + 1 }
                else { j..j.saturating_add(self.width).saturating_add(1).min(self.n) };
            let base = if self.stride != 0 { j * self.stride }
                else if self.upper { j * (j + 1) / 2 }
                else { j * self.n - j * j.saturating_sub(1) / 2 };
            rows.map(move |i| {
                let local = match (self.banded, self.stride == 0, self.upper) {
                    (true, _, true) => self.width - (j - i),
                    (true, _, false) | (false, true, false) => i - j,
                    _ => i,
                };
                let (row, col) = if self.row_major { (j, i) } else { (i, j) };
                (row, col, base + local)
            })
        })
    }
}

unsafe fn read_real<R: Copy + Default>(p: *const [R; 2]) -> [R; 2] {
    // SAFETY: caller provides the initialized real component only; it is first in the pair.
    unsafe { [p.cast::<R>().read_unaligned(), R::default()] }
}

macro_rules! shape {
    (dense, $ld:expr) => { Shape::Dense($ld) };
    (packed) => { Shape::Packed };
    (band, $k:expr, $ld:expr) => { Shape::Banded($k, $ld) };
}

mod mv;
mod rank;
