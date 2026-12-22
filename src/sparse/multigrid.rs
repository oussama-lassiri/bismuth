//! Algebraic multigrid: a preconditioner that removes smooth errors on ever smaller versions of the system.
//! It is built from the matrix alone. The cycles work in f32 where that is enough; the solver around them measures and
//! corrects in f64.
use super::{coarsen::{interpolation, multiply, transpose}, slices::Slices, Csr};
use crate::iterative::{each, CHUNK};
use core::ops::{Add, Mul, Sub};
use std::sync::Mutex;

/// A matrix in the precision `T` with its compact copy for one vector. `cast` rounds to `T`.
pub(super) struct Fast<T, F> { matrix: Csr<T>, slices: Slices<T>, cast: F }
impl<T: Copy + Default + PartialEq + Into<f64> + Send + Sync + 'static, F: Fn(f64) -> T + Copy + Sync> Fast<T, F> {
    pub fn new(a: &Csr<f64>, cast: F) -> Self {
        let mut val = vec![T::default(); a.val.len()];
        each(val.chunks_mut(CHUNK).zip(a.val.chunks(CHUNK)), |(to, from)| for (t, f) in to.iter_mut().zip(from) { *t = cast(*f) });
        let matrix = Csr { rows: a.rows, cols: a.cols, start: a.start.clone(), col: a.col.clone(), val };
        let slices = Slices::new(&matrix, &matrix.val);
        Self { matrix, slices, cast }
    }
    pub fn mul_rows(&self, rows: core::ops::Range<usize>, k: usize, x: &[T], y: &mut [T]) {
        let a = &self.matrix;
        if k != 1 || !self.slices.mul(a, &a.val, self.cast, rows.clone(), x, y) { a.product::<T, _, 1>(&a.val, self.cast, rows, k, x, y) }
    }
    /// `y = A x` for `k` vectors, then `then(first number, y)` on every piece while it is in cache.
    pub fn mul(&self, k: usize, x: &[T], y: &mut [T], then: impl Fn(usize, &mut [T]) + Sync) {
        let step = self.slices.step;
        each(y.chunks_mut(step * k).enumerate(), |(c, y)| {
            self.mul_rows(c * step..c * step + y.len() / k, k, x, y);
            then(c * step * k, y);
        });
    }
}

/// The way from one matrix to the next smaller one. `twice`: every visit of the larger one visits the smaller one twice.
struct Stage { up: Csr<f64>, down: Csr<f64>, coarse: Csr<f64>, weight: Vec<f64>, twice: bool }
/// Everything that depends on the matrix only. `last` is the inverse of the smallest matrix, of order `size`.
pub(super) struct Stages { stages: Vec<Stage>, last: Vec<f64>, size: usize }

/// Systems this small are inverted, and larger ones up to `MIDDLE` if they cannot be made smaller.
const SMALL: usize = 400;
const MIDDLE: usize = 2000;

impl Stages {
    /// None if the matrix does not lend itself to it.
    pub fn new(finest: &Csr<f64>, symmetric: bool) -> Option<Self> {
        let _timer = crate::monitor::enter("sparse.multigrid");
        let (mut stages, mut weak) = (Vec::<Stage>::new(), 0.35);
        // Normal systems need less than half of these limits. Without them, graphs whose coarse matrices fill in would exhaust
        // the memory, and slow coarsening would double the visits too often.
        let (most, room, mut held, mut visits, mut cost) = (64 * finest.stored(), 3 * finest.stored(), 0, 1, 0);
        loop {
            let a = stages.last().map_or(finest, |s| &s.coarse);
            if a.rows <= SMALL { break }
            let next = || {
                let up = interpolation(a, symmetric, weak).filter(|up| up.cols > 0 && up.cols * 10 <= a.rows * 8)?;
                let down = transpose(&up);
                let coarse = multiply(&down, &multiply(a, &up, most)?, most)?;
                let mut weight = vec![0.0; a.rows];
                each(weight.chunks_mut(CHUNK).enumerate(), |(c, w)| for (i, w) in w.iter_mut().enumerate() {
                    let (mut d, mut squares) = (0.0, 0.0);
                    for (j, v) in a.row(c * CHUNK + i) { squares += v * v; if j == c * CHUNK + i { d = v } }
                    *w = d / squares; // the best multiple of the residual in the row's own norm
                });
                let usable = held + coarse.stored() <= room && weight.iter().all(|w| w.is_finite());
                usable.then_some(Stage { up, down, coarse, weight, twice: false })
            };
            let mut stage = match next() {
                Some(stage) => stage,
                None if a.rows <= MIDDLE => break,
                None => return None,
            };
            let size = stage.coarse.rows;
            held += stage.coarse.stored();
            let once = visits * if size > SMALL { stage.coarse.stored() } else { size * size };
            stage.twice = !stages.is_empty() && cost + 2 * once <= room;
            if stage.twice { visits *= 2 }
            cost += if stage.twice { 2 * once } else { once };
            stages.push(stage);
            weak *= 0.5;
        }
        let a = stages.last().map_or(finest, |s| &s.coarse);
        let mut last = vec![0.0; a.rows * a.rows];
        for i in 0..a.rows { for (j, v) in a.row(i) { last[i + j * a.rows] = v } }
        let (last, _) = crate::invert_f64_checked(a.rows, &last).ok()?;
        let size = a.rows;
        Some(Self { stages, last, size })
    }
}

struct Level<T, F> { a: Fast<T, F>, up: Fast<T, F>, down: Fast<T, F>, weight: Vec<T>, twice: bool }
/// Residual of a level; right-hand side, solution and the same for a second visit of the next one.
struct Work<T> { r: Vec<T>, b: Vec<T>, x: Vec<T>, b2: Vec<T>, x2: Vec<T> }
/// The cycle in the precision `T`. In f32 it is much faster, but it only helps while `T` resolves the smoothest errors.
pub(super) struct Multigrid<T, F> { levels: Vec<Level<T, F>>, last: Vec<T>, size: usize, work: Mutex<(usize, Vec<Work<T>>)> }

impl<T, F> Multigrid<T, F>
where T: Copy + Default + PartialEq + Into<f64> + Send + Sync + 'static + Add<Output = T> + Sub<Output = T> + Mul<Output = T>, F: Fn(f64) -> T + Copy + Sync {
    pub fn new(finest: &Csr<f64>, from: &Stages, cast: F) -> Self {
        let round = |v: &[f64]| v.iter().map(|&v| cast(v)).collect::<Vec<T>>();
        let matrices = core::iter::once(finest).chain(from.stages.iter().map(|s| &s.coarse));
        let levels = matrices.zip(&from.stages).map(|(a, s)| Level {
            a: Fast::new(a, cast), up: Fast::new(&s.up, cast), down: Fast::new(&s.down, cast), weight: round(&s.weight), twice: s.twice,
        }).collect();
        Self { levels, last: round(&from.last), size: from.size, work: Mutex::default() }
    }

    /// `z = M r` for `k` vectors side by side.
    pub fn apply(&self, k: usize, r: &[T], z: &mut [T]) {
        let mut work = self.work.lock().unwrap();
        if work.0 != k {
            let zeros = |n: usize| vec![T::default(); n * k];
            let sizes: Vec<usize> = self.levels.iter().map(|l| l.weight.len()).chain([self.size]).collect();
            *work = (k, sizes.windows(2).map(|n| Work { r: zeros(n[0]), b: zeros(n[1]), x: zeros(n[1]), b2: zeros(n[1]), x2: zeros(n[1]) }).collect());
        }
        self.cycle(k, 0, r, z, &mut work.1);
    }

    /// Solves `A x = b` approximately on level `l`.
    fn cycle(&self, k: usize, l: usize, b: &[T], x: &mut [T], work: &mut [Work<T>]) {
        let Some(level) = self.levels.get(l) else { return inverse(&self.last, k, b, x) };
        let (here, below) = work.split_first_mut().unwrap();
        // One damped Jacobi step from zero, then the residual for the next level.
        each(x.chunks_mut(CHUNK).zip(b.chunks(CHUNK)).zip(level.weight.chunks(CHUNK / k)), |((x, b), w)| scale(k, w, b, x));
        let minus = |b: &[T], at: usize, y: &mut [T]| for (y, b) in y.iter_mut().zip(&b[at..]) { *y = *b - *y };
        level.a.mul(k, x, &mut here.r, |at, y| minus(b, at, y));
        level.down.mul(k, &here.r, &mut here.b, |_, _| {});
        self.cycle(k, l + 1, &here.b, &mut here.x, below);
        if let Some(next) = self.levels.get(l + 1).filter(|_| level.twice) {
            let given = &here.b;
            next.a.mul(k, &here.x, &mut here.b2, |at, y| minus(given, at, y));
            self.cycle(k, l + 1, &here.b2, &mut here.x2, below);
            for (x, more) in here.x.iter_mut().zip(&here.x2) { *x = *x + *more }
        }
        level.up.mul(k, &here.x, &mut here.r, |at, y| for (y, x) in y.iter_mut().zip(&x[at..]) { *y = *y + *x });
        level.a.mul(k, &here.r, x, |at, y| relax(k, &level.weight[at / k..], &b[at..], &here.r[at..], y));
    }
}

wide! {
/// `x = w b`, with one weight per row of `k` numbers.
fn scale [T: Copy + Mul<Output = T>] [T] (k: usize, w: &[T], b: &[T], x: &mut [T]) {
    if k == 1 { for ((x, b), w) in x.iter_mut().zip(b).zip(w) { *x = *w * *b } }
    else { for ((x, b), w) in x.chunks_exact_mut(k).zip(b.chunks_exact(k)).zip(w) { for (x, b) in x.iter_mut().zip(b) { *x = *w * *b } } }
} }

wide! {
/// Damped Jacobi step: `y = x + w (b - y)`, where `y` holds the product with `x`.
fn relax [T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>] [T] (k: usize, w: &[T], b: &[T], x: &[T], y: &mut [T]) {
    if k == 1 { for (((y, x), b), w) in y.iter_mut().zip(x).zip(b).zip(w) { *y = *x + *w * (*b - *y) } }
    else { for (((y, x), b), w) in y.chunks_exact_mut(k).zip(x.chunks_exact(k)).zip(b.chunks_exact(k)).zip(w) {
        for ((y, x), b) in y.iter_mut().zip(x).zip(b) { *y = *x + *w * (*b - *y) }
    } }
} }

wide! {
/// Product with the symmetric or general dense matrix `a`, stored by columns.
fn inverse [T: Copy + Default + Add<Output = T> + Mul<Output = T>] [T] (a: &[T], k: usize, b: &[T], x: &mut [T]) {
    let n = b.len() / k;
    x.fill(T::default());
    for j in 0..n { for l in 0..k {
        let v = b[j * k + l];
        if k == 1 { for (x, a) in x.iter_mut().zip(&a[j * n..][..n]) { *x = *x + *a * v } }
        else { for (x, a) in x.iter_mut().skip(l).step_by(k).zip(&a[j * n..][..n]) { *x = *x + *a * v } }
    } }
} }
