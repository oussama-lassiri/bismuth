use super::*;
use super::tridiagonal::{check_distinct, status, Span};
use crate::band_lu::{Band, *};

mod factor;
mod solve;

#[derive(Clone, Copy)]
struct Storage {
    foreign: Band,
    compact: Band,
    height: usize,
    span: usize,
}

impl Storage {
    fn new<T>(m: usize, n: usize, kl: usize, ku: usize, ld: *const BlasInt, arg: BlasInt) -> Result<Self, BlasInt> {
        if !given(ld) { return Err(arg) }
        // SAFETY: Fortran caller provides the leading dimension by reference.
        let ld = usize::try_from(unsafe { *ld }).map_err(|_| arg)?;
        let height = Band::height(kl, ku).ok_or(arg)?;
        if !valid_extent::<T>(height, n, ld) { return Err(arg) }
        let foreign = Band::new(m, n, kl, ku, ld).ok_or(arg)?;
        let compact = Band::new(m, n, kl, ku, height).ok_or(arg)?;
        let span = dims(Layout::ColMajor, height, n, ld);
        Ok(Self { foreign, compact, height, span })
    }

    /// The caller supplies initialized elements in the relevant original or factor band.
    unsafe fn load<T: Copy + Default>(&self, ab: *const T, factored: bool) -> Vec<T> {
        let mut copy = vec![T::default(); self.height * self.compact.n];
        for j in 0..self.compact.n {
            for i in self.compact.rows(j, factored) {
                // SAFETY: only initialized band entries are read at their validated offsets.
                copy[self.compact.at(i, j)] = unsafe { ab.add(self.foreign.at(i, j)).read_unaligned() };
            }
        }
        copy
    }

    /// The caller supplies writable factor-band elements; all padding stays untouched.
    unsafe fn store<T: Copy>(&self, ab: *mut T, copy: &[T]) {
        for j in 0..self.compact.n {
            for i in self.compact.rows(j, true) {
                // SAFETY: only live factor cells are written, including potentially uninitialized fill.
                unsafe { ab.add(self.foreign.at(i, j)).write_unaligned(copy[self.compact.at(i, j)]) };
            }
        }
    }
}

fn dimension(p: *const BlasInt, arg: BlasInt) -> Result<usize, BlasInt> {
    if !given(p) { return Err(arg) }
    // SAFETY: caller provides an initialized Fortran dimension by reference.
    usize::try_from(unsafe { p.read() }).map_err(|_| arg)
}

fn rhs<T>(n: usize, nrhs: usize, ldb: *const BlasInt, arg: BlasInt) -> Result<usize, BlasInt> {
    let ldb = dimension(ldb, arg)?;
    if valid_extent::<T>(n, nrhs, ldb) { Ok(ldb) } else { Err(arg) }
}

pub(super) use factor::{cgbtrf_, dgbtrf_, sgbtrf_, zgbtrf_};
pub(super) use solve::{cgbsv_, cgbtrs_, dgbsv_, dgbtrs_, sgbsv_, sgbtrs_, zgbsv_, zgbtrs_};
