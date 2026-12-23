use super::{dims, live_rows, nan_check, zeros, BlasInt, Layout, Uplo, TRANSPOSE_MEMORY_ERROR, UNREPORTED};

type ReadCell<T> = unsafe fn(*const T) -> T;

/// A validated LAPACKE matrix argument. Its raw storage may include uninitialized
/// padding and an uninitialized opposite triangle; neither is exposed as a slice.
pub(super) struct Matrix<T> {
    pub(super) p: *mut T,
    pub(super) layout: Layout,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) ld: usize,
    pub(super) arg: BlasInt,
}

impl<T: Copy + Default> Matrix<T> {
    pub(super) fn new(p: *const T, layout: Layout, shape: (BlasInt, BlasInt), ld: BlasInt, ld_arg: BlasInt) -> Result<Self, BlasInt> {
        let (m, n) = shape;
        let min_ld = if layout == Layout::RowMajor { n } else { m.max(1) };
        if ld < min_ld { return Err(ld_arg) }
        let arg = ld_arg + 1;
        let (Ok(m), Ok(n), Ok(ld)) = (usize::try_from(m), usize::try_from(n), usize::try_from(ld)) else { return Err(arg) };
        if dims(layout, m, n, ld) > isize::MAX as usize / size_of::<T>() { return Err(arg) }
        Ok(Self { p: p.cast_mut(), layout, m, n, ld, arg })
    }

    pub(super) fn require_storage(&self) -> Result<(), BlasInt> {
        if self.m != 0 && self.n != 0 && self.p.is_null() { Err(self.arg) } else { Ok(()) }
    }

    pub(super) fn offset(&self, i: usize, j: usize) -> usize {
        if self.layout == Layout::RowMajor { i * self.ld + j } else { j * self.ld + i }
    }

    pub(super) fn col_ld(&self) -> BlasInt {
        if self.layout == Layout::RowMajor { self.m.max(1) as BlasInt } else { self.ld as BlasInt }
    }

    /// # Safety
    /// The selected cells are readable, with diag supplying a narrowed read where required.
    pub(super) unsafe fn check_nan(&self, part: Option<Uplo>, diag: Option<ReadCell<T>>, is_nan: fn(T) -> bool) -> Result<(), BlasInt> {
        if !nan_check() || self.m == 0 { return Ok(()) }
        self.require_storage()?;
        for j in 0..self.n {
            for i in live_rows(part, self.m, j) {
                // SAFETY: this is a selected cell; the caller's diagonal reader may inspect only its real field.
                let v = unsafe { self.read(i, j, diag) };
                if is_nan(v) { return Err(UNREPORTED + self.arg) }
            }
        }
        Ok(())
    }

    pub(super) unsafe fn read(&self, i: usize, j: usize, diag: Option<ReadCell<T>>) -> T {
        // SAFETY: the caller guarantees this live cell is readable according to the reader used.
        unsafe {
            let at = self.p.add(self.offset(i, j));
            if let Some(read_diag) = diag.filter(|_| i == j) { read_diag(at) } else { at.read_unaligned() }
        }
    }

    /// # Safety
    /// Same live-cell requirements as check_nan. Column-major storage is passed through.
    pub(super) unsafe fn col(&self, part: Option<Uplo>, diag: Option<ReadCell<T>>) -> Result<(Vec<T>, *mut T), BlasInt> {
        self.require_storage()?;
        if self.layout == Layout::ColMajor || self.m == 0 || self.n == 0 { return Ok((Vec::new(), self.p)) }
        let mut copy = zeros(self.m * self.n, TRANSPOSE_MEMORY_ERROR)?;
        for j in 0..self.n {
            for i in live_rows(part, self.m, j) {
                // SAFETY: reads only the selected cells, using the narrowed diagonal reader when supplied.
                copy[j * self.m + i] = unsafe { self.read(i, j, diag) };
            }
        }
        let ptr = copy.as_mut_ptr();
        Ok((copy, ptr))
    }

    /// # Safety
    /// The selected cells are writable. An optional prefix includes the failed pivot on the diagonal.
    pub(super) unsafe fn store(&self, copy: &[T], part: Option<Uplo>, prefix: Option<usize>) {
        if copy.is_empty() { return }
        for j in 0..self.n {
            for i in live_rows(part, self.m, j) {
                if prefix.is_some_and(|p| i.min(j) >= p && (i != j || i != p)) { continue }
                // SAFETY: visits only the selected cells, in the validated layout and extent.
                unsafe { self.p.add(self.offset(i, j)).write_unaligned(copy[j * self.m + i]) };
            }
        }
    }
}
