//! Sparse matrices in compressed row storage, for real (`f64`) and complex (`[re, im]`) numbers.
use crate::iterative::each;
use core::ops::Range;
use std::sync::Arc;
mod coarsen;
mod multigrid;
mod product;
mod slices;
mod solve;
pub use self::solve::Method;

/// A checked sparse matrix: within every row the columns ascend and occur once.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr<T> { rows: usize, cols: usize, start: Arc<Vec<usize>>, col: Arc<Vec<u32>>, val: Vec<T> }

impl<T: Copy> Csr<T> {
    /// Takes the three usual arrays: row `i` owns the entries `start[i]..start[i + 1]` of `col` and `val`.
    pub fn new(rows: usize, cols: usize, start: Vec<usize>, col: Vec<u32>, val: Vec<T>) -> Result<Self, &'static str> {
        if cols > u32::MAX as usize { return Err("more than 2^32 - 1 columns") }
        if rows.checked_add(1) != Some(start.len()) || start[0] != 0 { return Err("start needs rows + 1 values from 0") }
        if start.windows(2).any(|s| s[0] > s[1]) { return Err("start must not decrease") }
        if start[rows] != col.len() || col.len() != val.len() { return Err("start, col and val disagree in length") }
        let ordered = |s: &[usize]| {
            let row = &col[s[0]..s[1]];
            row.windows(2).all(|c| c[0] < c[1]) && row.last().is_none_or(|&c| (c as usize) < cols)
        };
        if !start.windows(2).all(ordered) { return Err("columns must ascend within a row and be in range") }
        Ok(Self { rows, cols, start: start.into(), col: col.into(), val })
    }
    /// Rows and columns.
    pub fn shape(&self) -> (usize, usize) { (self.rows, self.cols) }
    /// Number of stored entries.
    pub fn stored(&self) -> usize { self.val.len() }
    /// Stored entries of row `i` as (column, value).
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, T)> + '_ {
        let at = self.start[i]..self.start[i + 1];
        self.col[at.clone()].iter().zip(&self.val[at]).map(|(&c, &v)| (c as usize, v))
    }
    fn collect(rows: usize, cols: usize, entries: &[(usize, usize, T)], add: fn(T, T) -> T) -> Result<Self, &'static str> {
        if entries.iter().any(|e| e.0 >= rows || e.1 >= cols) { return Err("entry outside the matrix") }
        if rows >= isize::MAX as usize / size_of::<usize>() { return Err("more rows than memory can hold") }
        let mut order: Vec<usize> = (0..entries.len()).collect();
        order.sort_by_key(|&e| (entries[e].0, entries[e].1)); // stable: duplicates add up in the given order
        let (mut start, mut col, mut val) = (vec![0; rows + 1], Vec::new(), Vec::<T>::new());
        let mut last = None;
        for (i, j, v) in order.into_iter().map(|e| entries[e]) {
            if last == Some((i, j)) {
                let sum = val.last_mut().unwrap();
                *sum = add(*sum, v);
            } else {
                last = Some((i, j));
                start[i + 1] += 1;
                col.push(j as u32);
                val.push(v);
            }
        }
        for i in 0..rows { start[i + 1] += start[i] }
        Self::new(rows, cols, start, col, val)
    }
}

macro_rules! numbers {
    ($t:ty, $build:ident, $parts:literal, $add:expr, $flat:expr, $flat_mut:expr) => {
        impl Csr<$t> {
            /// Builds the matrix from (row, column, value) in any order. Repeated positions are added up.
            pub fn $build(rows: usize, cols: usize, entries: &[(usize, usize, $t)]) -> Result<Self, &'static str> {
                Self::collect(rows, cols, entries, $add)
            }
            /// `Y = A X` for `k` vectors side by side: entry `i` of vector `l` is `x[i * k + l]`.
            pub fn mul(&self, k: usize, x: &[$t], y: &mut [$t]) {
                assert_eq!(Some(y.len()), self.rows.checked_mul(k), "bismuth::sparse: y must hold rows * k numbers");
                if y.is_empty() { return }
                let step = (self.rows * 16384 / (self.stored() * k + self.rows)).max(1); // about 16384 products a task
                each(y.chunks_mut(step * k).enumerate(), |(c, y)| self.mul_rows(c * step..c * step + y.len() / k, k, x, y));
            }
            /// The given rows of `A X`, on the calling thread. This is the operator the iterative solvers ask for.
            pub fn mul_rows(&self, rows: Range<usize>, k: usize, x: &[$t], y: &mut [$t]) {
                assert!(rows.start <= rows.end && rows.end <= self.rows, "bismuth::sparse: rows out of range");
                assert!(self.cols.checked_mul(k).is_some_and(|n| x.len() >= n), "bismuth::sparse: x is too short");
                assert_eq!(y.len(), rows.len() * k, "bismuth::sparse: y must hold rows * k numbers");
                self.product::<f64, _, $parts>($flat(&self.val), |v| v, rows, k * $parts, $flat(x), $flat_mut(y));
            }
        }
    };
}
numbers!(f64, from_entries, 1, |a, b| a + b, |x| x, |x| x);
numbers!([f64; 2], from_complex_entries, 2, |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]],
    <[[f64; 2]]>::as_flattened, <[[f64; 2]]>::as_flattened_mut);

/// A matrix with a second, compact copy that makes products with a single vector faster. See [`Csr::prepare`].
pub struct Prepared<'a> { matrix: &'a Csr<f64>, slices: slices::Slices<f64> }

impl Csr<f64> {
    /// Rearranges the matrix for many products. It pays off after about ten; the results are bit-identical.
    pub fn prepare(&self) -> Prepared<'_> { Prepared { matrix: self, slices: slices::Slices::new(self, &self.val) } }
}
impl Prepared<'_> {
    /// Same as [`Csr::mul`].
    pub fn mul(&self, k: usize, x: &[f64], y: &mut [f64]) {
        if k != 1 { return self.matrix.mul(k, x, y) }
        assert_eq!(y.len(), self.matrix.rows, "bismuth::sparse: y must hold rows * k numbers");
        let step = self.slices.step;
        each(y.chunks_mut(step).enumerate(), |(c, y)| self.mul_rows(c * step..c * step + y.len(), 1, x, y));
    }
    /// Same as [`Csr::mul_rows`].
    pub fn mul_rows(&self, rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]) {
        let a = self.matrix;
        if k != 1 || !self.slices.mul(a, &a.val, |v| v, rows.clone(), x, y) { a.mul_rows(rows, k, x, y) }
    }
}
