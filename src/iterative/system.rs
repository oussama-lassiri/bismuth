//! Interleaved vectors, the thread schedule and reproducible sums behind the iterative solvers.
use super::{loops::subtract, Rows};
use crate::pool;
use core::array::from_fn;
use std::sync::Mutex;

/// One number per position of a cache line. Position `j` belongs to vector `j % width / parts`.
pub(crate) type Line = [f64; 8];
pub(crate) const CHUNK: usize = 4096; // numbers per vector and task: 32 KiB in f64

/// `k` interleaved vectors of `n` numbers with `parts` f64 each (2 for complex). Vectors are padded to whole lines.
/// `T` is f64, or f32 for steps whose result is checked and corrected in f64; sums are always f64.
pub(crate) struct System<'a, T> { pub n: usize, pub k: usize, pub parts: usize, pub a: &'a Rows<'a, T>, pub whole: bool }

/// Runs `f` on every item. Threads claim items one by one, which suits cores of different speed.
pub(crate) fn each<I: ExactSizeIterator + Send>(items: I, f: impl Fn(I::Item) + Sync) {
    let (count, items) = (items.len(), Mutex::new(items));
    pool::run(pool::threads().min(count), &|| loop {
        let Some(item) = items.lock().unwrap().next() else { break }; // the lock ends here, before the work
        f(item);
    });
}

impl<T: Copy + Default + Send + Sync> System<'_, T> {
    pub fn width(&self) -> usize { self.k * self.parts }
    pub fn zeros(&self) -> Vec<T> { vec![T::default(); (self.n * self.width()).next_multiple_of(8)] }
    pub fn sums(&self) -> Vec<Mutex<Line>> { self.zeros().chunks(CHUNK).map(|_| Mutex::new([0.0; 8])).collect() }

    /// `y = op(x)`, then `then(task, y)` on every piece of `y` while it is still in cache.
    pub fn apply(&self, op: &Rows<T>, whole: bool, x: &[T], y: &mut [T], then: impl Fn(usize, &mut [T]) + Sync) {
        let (w, len) = (self.width(), self.n * self.width());
        if whole { op(0..self.n, self.k, &x[..len], &mut y[..len]) }
        each(y.chunks_mut(CHUNK).enumerate(), |(c, y)| {
            let (lo, hi) = (c * CHUNK / w, ((c + 1) * CHUNK / w).min(self.n));
            if !whole { op(lo..hi, self.k, &x[..len], &mut y[..(hi - lo) * w]) }
            then(c, y)
        });
    }

    /// Adds the tasks' sums in a fixed order and gives every position the total of its vector.
    pub fn total(&self, sums: &[Mutex<Line>]) -> Line {
        let mut s = [0.0; 8];
        for part in sums { let part = part.lock().unwrap(); for j in 0..8 { s[j] += part[j] } }
        let vector = |j: usize| j % self.width() / self.parts;
        from_fn(|j| (0..8).filter(|&i| vector(i) == vector(j)).map(|i| s[i]).sum())
    }
}

impl System<'_, f64> {
    /// Lays columns side by side, divided by `scale`. A power of two makes that exact and keeps squares in range.
    pub fn interleave(&self, from: &[f64], scale: &[f64], to: &mut [f64]) {
        let (w, parts) = (self.width(), self.parts);
        each(to.chunks_mut(CHUNK).enumerate(), |(c, to)| for (l, &s) in scale.iter().enumerate().filter(|(_, &s)| s > 0.0) {
            let column = from[l * self.n * parts..][..self.n * parts].chunks_exact(parts).skip(c * CHUNK / w);
            for (row, v) in to.chunks_exact_mut(w).zip(column) { for p in 0..parts { row[l * parts + p] = v[p] / s } }
        });
    }

    /// `r = b - A x`; returns `|r|^2`.
    pub fn residual(&self, x: &[f64], b: &[f64], r: &mut [f64], sums: &[Mutex<Line>]) -> Line {
        self.apply(self.a, self.whole, x, r, |c, r| *sums[c].lock().unwrap() = subtract(&b[c * CHUNK..], r));
        self.total(sums)
    }
}
