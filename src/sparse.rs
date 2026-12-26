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
        let mut start = vec![0; rows + 1];
        // Room for every entry at once keeps the peak memory low. What repeated positions leave over is given back.
        let (mut col, mut val) = (Vec::with_capacity(entries.len()), Vec::<T>::with_capacity(entries.len()));
        let mut last = None;
        // Takes the entries by row, then column, with duplicates in the given order.
        let mut put = |(i, j, v): (usize, usize, T)| {
            if last == Some((i, j)) {
                let sum = val.last_mut().unwrap();
                *sum = add(*sum, v);
            } else {
                last = Some((i, j));
                start[i + 1] += 1;
                col.push(j as u32);
                val.push(v);
            }
        };
        if entries.is_sorted_by_key(|e| (e.0, e.1)) {
            entries.iter().for_each(|&e| put(e));
        } else if rows > entries.len() { // mostly empty rows: not worth a pass over all of them
            let mut order: Vec<usize> = (0..entries.len()).collect();
            order.sort_by_key(|&e| (entries[e].0, entries[e].1)); // stable
            order.into_iter().for_each(|e| put(entries[e]));
        } else { // counting by row and then sorting each row is much faster than sorting everything at once
            let mut end = vec![0; rows + 1];
            for e in entries { end[e.0 + 1] += 1 }
            for i in 0..rows { end[i + 1] += end[i] } // end[i] is where row i begins
            let mut by_row: Vec<(usize, T)> = entries.iter().map(|e| (e.1, e.2)).collect();
            for &(i, j, v) in entries { by_row[end[i]] = (j, v); end[i] += 1 } // and now where it ends
            let mut from = 0;
            for (i, &to) in end[..rows].iter().enumerate() {
                let row = &mut by_row[from..to];
                from = to;
                row.sort_by_key(|e| e.0); // stable
                for &(j, v) in row.iter() { put((i, j, v)) }
            }
        }
        for i in 0..rows { start[i + 1] += start[i] }
        col.shrink_to_fit();
        val.shrink_to_fit();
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

#[cfg(test)]
mod tests {
    use super::*;

    type Arrays = (Vec<usize>, Vec<u32>, Vec<u64>);
    /// The plain way: one stable sort of all entries by position, then add up equal neighbours.
    fn plain(rows: usize, entries: &[(usize, usize, f64)]) -> Arrays {
        let mut sorted = entries.to_vec();
        sorted.sort_by_key(|e| (e.0, e.1));
        let mut sums: Vec<(usize, usize, f64)> = Vec::new();
        for (i, j, v) in sorted {
            match sums.last_mut() {
                Some(s) if (s.0, s.1) == (i, j) => s.2 += v,
                _ => sums.push((i, j, v)),
            }
        }
        let start = (0..=rows).map(|i| sums.iter().filter(|s| s.0 < i).count()).collect();
        (start, sums.iter().map(|s| s.1 as u32).collect(), sums.iter().map(|s| s.2.to_bits()).collect())
    }

    #[test]
    fn entries_give_the_plain_result_bit_for_bit() {
        let mut s = 1u64;
        let mut next = |n: usize| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % n as u64) as usize };
        // Sizes that make the order of addition visible, and signed zeros.
        let values = [1e16, 1.0, -1e16, 3.0, 1e-16, -0.0, 0.0, 0.1];
        for case in 0..400 {
            // Every tenth matrix has long rows with many repeated positions.
            let (rows, cols, n) = if case % 10 == 0 { (1 + next(4), 1 + next(40), next(3000)) } else { (1 + next(30), 1 + next(30), next(80)) };
            let mut entries: Vec<_> = (0..n).map(|_| (next(rows), next(cols), values[next(values.len())])).collect();
            match case % 4 { 1 => entries.sort_by_key(|e| e.0), 2 => entries.sort_by_key(|e| e.1), 3 => entries.sort_by_key(|e| (e.0, e.1)), _ => {} }
            let want = plain(rows, &entries);
            let a = Csr::<f64>::from_entries(rows, cols, &entries).unwrap();
            assert_eq!((a.start.to_vec(), a.col.to_vec(), a.val.iter().map(|v| v.to_bits()).collect()), want);
            let pairs: Vec<_> = entries.iter().map(|&(i, j, v)| (i, j, [v, -v])).collect();
            let z = Csr::<[f64; 2]>::from_complex_entries(rows, cols, &pairs).unwrap();
            let negated = plain(rows, &entries.iter().map(|&(i, j, v)| (i, j, -v)).collect::<Vec<_>>()).2;
            assert_eq!((z.start.to_vec(), z.col.to_vec()), (want.0, want.1));
            assert_eq!(z.val.iter().map(|v| (v[0].to_bits(), v[1].to_bits())).collect::<Vec<_>>(), want.2.into_iter().zip(negated).collect::<Vec<_>>());
        }
    }

    #[test]
    fn entries_outside_and_empty_matrices() {
        let outside = Err("entry outside the matrix");
        let wide = u32::MAX as usize + 1;
        for entries in [&[(2, 0, 1.0)][..], &[(0, 3, 1.0)], &[(0, 0, 1.0), (2, 3, 1.0)]] {
            assert_eq!(Csr::<f64>::from_entries(2, 3, entries), outside);
        }
        assert_eq!(Csr::<f64>::from_entries(2, wide, &[(2, 0, 1.0)]), outside);
        assert_eq!(Csr::<f64>::from_entries(2, wide, &[(0, wide - 1, 1.0)]), Err("more than 2^32 - 1 columns"));
        for rows in [0, 3] {
            let a = Csr::<f64>::from_entries(rows, 5, &[]).unwrap();
            assert_eq!((a.shape(), a.stored(), a.start.len()), ((rows, 5), 0, rows + 1));
        }
    }
}
