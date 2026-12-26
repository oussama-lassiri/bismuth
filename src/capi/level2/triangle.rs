//! A stored triangle, dense, packed or banded, for the triangular and the symmetric routines.
use super::*;
use std::ops::Range;
use super::super::{stored_uplo, uplo, Uplo};

#[derive(Clone, Copy)]
pub(super) enum Shape {
    Dense(BlasInt),
    Packed,
    Banded(BlasInt, BlasInt),
}

pub(super) struct Triangle {
    pub(super) row_major: bool,
    pub(super) upper: bool,
    pub(super) n: usize,
    width: usize,
    stride: usize, // zero for packed storage
    pub(super) banded: bool,
}

impl Triangle {
    pub(super) fn new<T>(order: c_int, up: c_int, n: BlasInt, shape: Shape) -> Option<Self> {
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

    /// Line `j` of the storage: the positions that it holds, from or up to the diagonal at `j`, and the offset to which
    /// a position is added. A line is a column of the triangle, or a row for a row-major one. `upper` holds for lines
    /// that end with the diagonal.
    pub(super) fn line(&self, j: usize) -> (Range<usize>, usize) {
        let start = match (self.stride, self.banded, self.upper) {
            (0, _, true) => j * (j + 1) / 2,
            (0, _, false) => j * (2 * self.n - j - 1) / 2,
            (ld, true, true) => j * (ld - 1) + self.width,
            (ld, true, false) => j * (ld - 1),
            (ld, false, _) => j * ld,
        };
        let off = if self.upper { j.saturating_sub(self.width)..j } else { j + 1..self.n.min(j.saturating_add(self.width).saturating_add(1)) };
        (off, start)
    }
}

macro_rules! shape {
    (dense, $ld:expr) => { Shape::Dense($ld) };
    (packed) => { Shape::Packed };
    (band, $k:expr, $ld:expr) => { Shape::Banded($k, $ld) };
}
