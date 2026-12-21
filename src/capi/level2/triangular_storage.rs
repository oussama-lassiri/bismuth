use super::{layout, valid_extent, BlasInt, Layout, c_int};

#[derive(Clone, Copy)]
pub(super) enum Compact {
    Band { k: BlasInt, ld: BlasInt },
    Packed,
}

pub(super) struct TriStorage {
    n: usize,
    ld: usize,
    k: usize,
    swap: bool,
    stored_upper: bool,
}

impl TriStorage {
    pub(super) fn new<T>(order: c_int, n: usize, upper: bool, transposed: bool, storage: Compact) -> Option<Self> {
        let row_major = layout(order)? == Layout::RowMajor;
        let (ld, k) = match storage {
            Compact::Band { k, ld } => {
                let (ld, k) = (usize::try_from(ld).ok()?, usize::try_from(k).ok()?);
                if !valid_extent::<T>(k.checked_add(1)?, n, ld) { return None }
                (ld, k)
            }
            Compact::Packed => {
                let len = n.checked_mul(n.checked_add(1)?)? / 2;
                if len > isize::MAX as usize / size_of::<T>() { return None }
                (0, n - 1)
            }
        };
        Some(Self { n, ld, k, swap: row_major != transposed, stored_upper: upper != row_major })
    }

    pub(super) fn width(&self) -> usize { self.k.min(self.n - 1) }

    /// The caller only requests entries of op(A) in its stored band.
    pub(super) fn at(&self, i: usize, j: usize) -> usize {
        let (i, j) = if self.swap { (j, i) } else { (i, j) };
        if self.ld != 0 {
            let within = if self.stored_upper { self.k - (j - i) } else { i - j };
            j * self.ld + within
        } else if self.stored_upper {
            j * (j + 1) / 2 + i
        } else {
            j * self.n - j * j.saturating_sub(1) / 2 + (i - j)
        }
    }
}
