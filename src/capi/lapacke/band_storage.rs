use super::*;
use crate::band_lu::Band;

pub(super) struct BandMatrix<T> {
    ptr: *mut T,
    layout: Layout,
    geometry: Band,
    ld: usize,
    height: usize,
    arg: BlasInt,
}

impl<T: Copy + Default> BandMatrix<T> {
    pub(super) fn new(
        ptr: *const T, layout: Layout, [m, n, kl, ku]: [BlasInt; 4], ld: BlasInt, arg: BlasInt,
    ) -> Result<Self, BlasInt> {
        let [Ok(m), Ok(n), Ok(kl), Ok(ku), Ok(ld)] = [m, n, kl, ku, ld].map(usize::try_from) else { return Err(arg - 1) };
        let height = Band::height(kl, ku).ok_or(arg - 1)?;
        let compact = Band::new(m, n, kl, ku, height).ok_or(arg - 1)?;
        let (r, c) = storage(layout, height, n);
        if !valid_extent::<T>(r, c, ld) { return Err(arg - 1) }
        if n > 0 && m > 0 && ptr.is_null() { return Err(arg) }
        Ok(Self { ptr: ptr.cast_mut(), layout, geometry: compact, ld, height, arg })
    }

    fn offset(&self, i: usize, j: usize) -> usize {
        let row = self.geometry.at(i, j) % self.height;
        if self.layout == Layout::RowMajor { row * self.ld + j } else { j * self.ld + row }
    }

    pub(super) unsafe fn scan(&self, factored: bool, nan: fn(T) -> bool) -> Result<(), BlasInt> {
        if self.geometry.m > 0 && nan_check() {
            for j in 0..self.geometry.n {
                for i in self.geometry.rows(j, factored) {
                    // SAFETY: the geometry describes initialized elements of the band supplied by the caller.
                    if nan(unsafe { self.ptr.add(self.offset(i, j)).read_unaligned() }) { return Err(UNREPORTED + self.arg) }
                }
            }
        }
        Ok(())
    }

    pub(super) unsafe fn col(&self, factored: bool) -> Result<(Vec<T>, *mut T, BlasInt), BlasInt> {
        if self.layout == Layout::ColMajor { return Ok((Vec::new(), self.ptr, self.ld as BlasInt)) }
        if self.geometry.m == 0 || self.geometry.n == 0 { return Ok((Vec::new(), self.ptr, self.height as BlasInt)) }
        let count = self.geometry.n.checked_mul(self.height).ok_or(TRANSPOSE_MEMORY_ERROR)?;
        let mut copy = zeros(count, TRANSPOSE_MEMORY_ERROR)?;
        for j in 0..self.geometry.n {
            for i in self.geometry.rows(j, factored) {
                // SAFETY: read only the validated initialized band, excluding original fill and padding.
                copy[self.geometry.at(i, j)] = unsafe { self.ptr.add(self.offset(i, j)).read_unaligned() };
            }
        }
        let ptr = copy.as_mut_ptr();
        Ok((copy, ptr, self.height as BlasInt))
    }

    pub(super) unsafe fn store(&self, copy: &[T]) {
        if copy.is_empty() { return }
        for j in 0..self.geometry.n {
            for i in self.geometry.rows(j, true) {
                // SAFETY: all factor band slots are writable; do not address holes or padding.
                unsafe { self.ptr.add(self.offset(i, j)).write_unaligned(copy[self.geometry.at(i, j)]) };
            }
        }
    }
}
