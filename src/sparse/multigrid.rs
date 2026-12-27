//! Algebraic multigrid: a preconditioner that removes smooth errors on ever smaller versions of the system.
//! It is built from the matrix alone. The cycles work in f32 where that is enough; the solver around them measures and
//! corrects in f64.
use super::{coarsen::{interpolation, multiply, transpose}, slices::Slices, Csr};
use crate::{iterative::{each, CHUNK}, Layout::ColMajor, Transpose::Trans, Uplo::Lower};
use core::{cell::Cell, ops::{Add, Mul, Sub}};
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
/// Everything that depends on the matrix only. `last` is the inverse or pseudoinverse of the smallest matrix, of order `size`.
/// `guess`: it takes small numbers for rounding, which can be wrong. `refused`: it was, so nobody should use this.
pub(super) struct Stages { stages: Vec<Stage>, last: Vec<f64>, size: usize, pub guess: bool, pub refused: Cell<bool> }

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
        // How much of each row of the current matrix may be nothing but rounding: where rows add up to 0, as without any
        // fixed point, nothing else is left of a part of the system that has shrunk to one unknown. This is a guess, so it
        // counts only for matrices that have an empty row or cannot be inverted in the end.
        let (mut noise, mut idle, mut empty) = (vec![0.0; finest.rows], Vec::new(), false);
        loop {
            let a = stages.last().map_or(finest, |s| &s.coarse);
            if a.rows <= SMALL { break }
            let mut next = || {
                let mut up = interpolation(a, symmetric, weak).filter(|up| up.cols > 0 && up.cols * 10 <= a.rows * 8)?;
                // An unknown that others refer to, but whose own row is empty, stays 0.
                let mut lost = false;
                for v in up.val.iter_mut().filter(|v| v.is_nan()) { (*v, lost) = (0.0, true) }
                let down = transpose(&up);
                let coarse = multiply(&down, &multiply(a, &up, most)?, most)?;
                let mut weight = vec![0.0; a.rows];
                let mut rest = vec![None; a.rows];
                let rows = weight.chunks_mut(CHUNK).zip(noise.chunks_mut(CHUNK)).zip(rest.chunks_mut(CHUNK));
                each(rows.enumerate(), |(c, ((w, noise), rest))| for (i, ((w, noise), rest)) in w.iter_mut().zip(noise).zip(rest).enumerate() {
                    // The unit, a power of two that changes no digit, keeps the squares in range.
                    let most = a.row(c * CHUNK + i).fold(0.0, |m: f64, e| m.max(e.1.abs()));
                    let unit = f64::from_bits(most.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);
                    let (mut d, mut squares, mut size) = (0.0, 0.0, 0.0);
                    for (j, v) in a.row(c * CHUNK + i) { let own = v / unit; squares += own * own; size += v.abs(); if j == c * CHUNK + i { d = own } }
                    *w = d / squares / unit; // the best multiple of the residual in the row's own norm
                    // A row without entries, or with nothing but zeros, has none.
                    if size <= *noise { *rest = Some(!w.is_finite()); if !w.is_finite() { *w = 0.0 } }
                    *noise += f64::EPSILON * size;
                });
                let mut passed = vec![0.0; down.rows];
                each(passed.chunks_mut(CHUNK).enumerate(), |(c, p)| for (g, p) in p.iter_mut().enumerate() {
                    *p = down.row(c * CHUNK + g).map(|(i, v)| v.abs() * noise[i]).sum();
                });
                let hole = rest.contains(&Some(true));
                let usable = held + coarse.stored() <= room && weight.iter().all(|w| w.is_finite()) && (hole || !lost);
                if usable { // or this matrix stays the last one
                    noise = passed;
                    empty |= hole;
                    idle.push(rest);
                }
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
        let size = a.rows;
        let last = match crate::invert_f64_checked(size, &last) {
            Ok((x, _)) if !empty => x,
            _ => { empty = true; invert_parts(a, &noise, symmetric)? }
        };
        if empty { for (s, idle) in stages.iter_mut().zip(&idle) { for (w, i) in s.weight.iter_mut().zip(idle) { if i.is_some() { *w = 0.0 } } } }
        Some(Self { stages, last, size, guess: empty, refused: Cell::new(false) })
    }
}

/// Inverts the parts of a matrix that no entry connects one by one, so that a singular part leaves all others alone. The
/// rows are known up to `noise`: a part counts as singular if changes of that size could make it so.
fn invert_parts(a: &Csr<f64>, noise: &[f64], symmetric: bool) -> Option<Vec<f64>> {
    fn first(part: &mut [usize], mut i: usize) -> usize { while part[i] != i { part[i] = part[part[i]]; i = part[i] } i }
    let n = a.rows;
    let (mut part, mut all) = ((0..n).collect::<Vec<_>>(), vec![0.0; n * n]);
    for i in 0..n { for (j, v) in a.row(i) { if v != 0.0 {
        let (p, q) = (first(&mut part, i), first(&mut part, j));
        part[p.max(q)] = p.min(q);
    } } }
    let of: Vec<usize> = (0..n).map(|i| first(&mut part, i)).collect();
    for p in 0..n {
        let rows: Vec<usize> = (p..n).filter(|&i| of[i] == p).collect();
        let (m, mut own) = (rows.len(), vec![0.0; rows.len() * rows.len()]);
        if m == 0 { continue }
        for (i, &row) in rows.iter().enumerate() { for (j, v) in a.row(row) { if v != 0.0 { own[i + m * rows.binary_search(&j).unwrap()] = v } } }
        let noise: Vec<f64> = rows.iter().map(|&i| noise[i]).collect();
        let most = |v: &[f64]| v.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let x = match crate::invert_f64_checked(m, &own) {
            Ok((x, _)) if x.chunks(m).zip(&noise).map(|(x, noise)| most(x) * noise).sum::<f64>() < 1.0 => x,
            _ => pseudoinverse(m, own, &noise, symmetric)?,
        };
        for (x, &j) in x.chunks(m).zip(&rows) { for (x, &i) in x.iter().zip(&rows) { all[i + j * n] = *x } }
    }
    Some(all)
}

/// Replaces the inverse of a matrix that is singular within the `noise` of its rows. The solver only asks for solutions
/// that exist, and gets the smallest one: directions that the matrix maps to 0 are left out.
fn pseudoinverse(n: usize, mut a: Vec<f64>, noise: &[f64], symmetric: bool) -> Option<Vec<f64>> {
    // Separate parts of the system may have very different units, so every unknown gets its own.
    let mut unit = vec![0.0; n];
    for (j, a) in a.chunks(n).enumerate() { for (i, v) in a.iter().enumerate() { for k in [i, j] { unit[k] = v.abs().max(unit[k]) } } }
    for (u, noise) in unit.iter_mut().zip(noise) { *u = if *u <= *noise { 0.0 } else { 1.0 / u.sqrt() } }
    let turned = |a: &[f64]| (0..n * n).map(|at| a[at / n + at % n * n]).collect::<Vec<_>>();
    let scale = |a: &mut [f64]| for (a, u) in a.chunks_mut(n).zip(&unit) { for (a, v) in a.iter_mut().zip(&unit) { *a = *a * u * v } }; // `u * v` can overflow
    scale(&mut a);
    // (A^T A + e)^-1 A^T has s / (s^2 + e) for every singular value s: 1 / s, but next to nothing where s is rounding.
    let norm = (0..n).map(|i| a.iter().skip(i).step_by(n).map(|v| v.abs()).sum()).fold(0.0, f64::max);
    let mut square = vec![0.0; n * n];
    crate::syrk_f64(ColMajor, Lower, Trans, n, n, 1.0, &a, n, 0.0, &mut square, n);
    for d in square.iter_mut().step_by(n + 1) { *d += 1e-13 * norm * norm + f64::MIN_POSITIVE }
    crate::potrf_f64(Lower, n, &mut square, n).ok()?;
    let mut x = turned(&a);
    crate::potrs_f64(Lower, n, n, &square, n, &mut x, n);
    scale(&mut x);
    if symmetric { // exactly, because conjugate gradients rely on it
        let other = turned(&x);
        for (x, y) in x.iter_mut().zip(other) { *x = 0.5 * (*x + y) }
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dirac::gauge::Rng, iterative::Settings};
    type Entries = Vec<(usize, usize, f64)>;

    fn numbers(n: usize, seed: u64) -> Vec<f64> { let mut r = Rng(seed); (0..n).map(|_| r.sym()).collect() }
    /// Diffusion on a box, stored from unknown `first` on. With a free edge every row adds up to 0.
    fn diffusion(first: usize, size: [usize; 3], fixed: bool) -> Entries {
        let step = [1, size[0], size[0] * size[1]];
        let mut e = Vec::new();
        for i in 0..size.iter().product() { for d in 0..3 {
            let inside = i / step[d] % size[d] + 1 < size[d];
            if inside { for (i, j) in [(i, i + step[d]), (i + step[d], i)] { e.extend([(first + i, first + j, -1.0), (first + i, first + i, 1.0)]) } }
            else if fixed && size[d] > 1 { e.push((first + i, first + i, 1.0)) }
        } }
        e
    }
    /// A flow around the centre of a square, with the coupling taken from upstream. Rows add up to 0, columns do not.
    fn swirl(m: usize, speed: f64) -> Entries {
        let mut e = Vec::new();
        for i in 0..m * m {
            let along = |at: usize| (at as f64 / m as f64 - 0.5) * 2.0 * speed;
            let (u, v) = (-along(i / m), along(i % m));
            let sides = [(i % m > 0, i.wrapping_sub(1), u), (i % m + 1 < m, i + 1, -u), (i >= m, i.wrapping_sub(m), v), (i + m < m * m, i + m, -v)];
            for (inside, j, flow) in sides { if inside { let c = 1.0 + f64::max(flow, 0.0); e.extend([(i, i, c), (i, j, -c)]) } }
        }
        e
    }
    /// Moves unknown `at` and all after it back by one, so that `at` is not used.
    fn insert(e: &Entries, at: usize) -> Entries { let to = |i| if i < at { i } else { i + 1 }; e.iter().map(|e| (to(e.0), to(e.1), e.2)).collect() }
    fn times(a: &Csr<f64>, x: &[f64]) -> Vec<f64> { (0..a.rows).map(|i| a.row(i).map(|(j, v)| v * x[j]).sum()).collect() }
    fn norm(v: &[f64]) -> f64 { v.iter().map(|v| v * v).sum::<f64>().sqrt() }

    /// Without multigrid all of these need several hundred steps or more.
    #[test]
    fn singular_systems_and_empty_rows_keep_multigrid() {
        let (flat, n) = ([150, 150, 1], 150 * 150);
        let grid = diffusion(0, flat, true);
        let both = |mut a: Entries, b: Entries| { a.extend(b); a };
        // Every unknown next to the unused one refers to it, but its own row stays empty.
        let referred = both(insert(&grid, n / 2), (1..5).map(|d| (n / 2 + d, n / 2, -1.0)).collect());
        // Free parts of three unknowns shrink to one each, with nothing but rounding in its row.
        let small = |parts: usize| {
            let c = numbers(2 * parts, 8);
            (0..2 * parts).flat_map(|e| { let (i, c) = (n + e / 2 * 3 + e % 2, 1.5 + c[e]); [(i, i, c), (i + 1, i + 1, c), (i, i + 1, -c), (i + 1, i, -c)] }).collect()
        };
        let cases = [("free edge", n, diffusion(0, flat, false), 90), ("free edge in 3D", 27_000, diffusion(0, [30, 30, 30], false), 90),
            ("free chain", 20_000, diffusion(0, [20_000, 1, 1], false), 90),
            ("two free grids", n + 14_000, both(diffusion(0, flat, false), diffusion(n, [140, 100, 1], false)), 90),
            ("free grid and small parts", n + 9000, both(diffusion(0, flat, false), small(3000)), 90),
            ("fixed grid and small parts", n + 60, both(grid.clone(), small(20)), 90),
            ("empty row in the middle", n + 1, insert(&grid, n / 2), 90), ("empty row at the end", n + 1, grid.clone(), 90),
            ("empty row with a used column", n + 1, referred, 90), ("empty row and free edge", n + 1, insert(&diffusion(0, flat, false), 7), 90),
            ("weak free flow", n, swirl(150, 0.1), 90), ("free flow", n, swirl(150, 3.0), 90)];
        for (name, n, entries, most) in cases {
            let a = Csr::from_entries(n, n, &entries).unwrap();
            for nrhs in [1, 3] {
                let b: Vec<f64> = (0..nrhs).flat_map(|l| times(&a, &numbers(n, 5 + l))).collect(); // so there is a solution
                let (x, report, method) = a.solve(nrhs as usize, &b, &Settings { max_steps: 400, ..Settings::default() });
                println!("{name}: {} steps for {nrhs}, {method:?}, {:?}", report.steps, report.residuals);
                assert!(report.converged && report.steps <= most, "{name} with {nrhs}: {method:?} {report:?}");
                for (b, x) in b.chunks(n).zip(x.chunks(n)) {
                    let r: Vec<f64> = times(&a, x).iter().zip(b).map(|(y, b)| b - y).collect();
                    assert!(norm(&r) <= 1.01e-10 * norm(b), "{name}");
                }
            }
        }
    }

    /// A power of two in front of the matrix changes no digit, however large or small it is.
    #[test]
    fn the_scale_of_the_matrix_changes_nothing() {
        for (n, entries) in [(90 * 90, diffusion(0, [90, 90, 1], true)), (90 * 90, swirl(90, 3.0))] {
            let solved = |unit: f64| {
                let a = Csr::from_entries(n, n, &entries.iter().map(|e| (e.0, e.1, unit * e.2)).collect::<Vec<_>>()).unwrap();
                let stages = Stages::new(&a, a.is_symmetric()).unwrap();
                let (ones, mut x) = (vec![unit; stages.size], vec![0.0; stages.size]);
                inverse(&stages.last, 1, &ones[..], &mut x);
                (stages.stages.iter().map(|stage| stage.weight.iter().map(|w| w * unit).collect::<Vec<_>>()).collect::<Vec<_>>(), stages.size, x)
            };
            let plain = solved(1.0);
            assert!(!plain.0.is_empty() && plain.2.iter().all(|x| x.is_finite()));
            for power in [-900, -560, 560, 900] {
                let (weights, size, x) = solved(2f64.powi(power));
                assert!(weights == plain.0 && size == plain.1, "2^{power}");
                // The dense inverse may round the last digit differently.
                assert!(x.iter().zip(&plain.2).all(|(x, plain)| (x - plain).abs() <= 1e-14 * plain.abs()), "2^{power}");
            }
        }
    }

    /// Where no solution exists, the answer must say so.
    #[test]
    fn inconsistent_systems_are_reported() {
        let (a, n) = (Csr::from_entries(10_001, 10_001, &diffusion(0, [100, 100, 1], false)).unwrap(), 10_000);
        let (fine, mut wrong, mut used) = (times(&a, &numbers(n + 1, 5)), numbers(n, 6), vec![0.0; n + 1]);
        wrong.push(0.0);
        used[n] = 1.0; // the row is empty
        let (_, report, _) = a.solve(3, &[&fine[..], &wrong, &used].concat(), &Settings { max_steps: 500, ..Settings::default() });
        assert!(!report.converged && report.residuals[0] <= 1e-10 && report.residuals[1..].iter().all(|&r| r > 1e-3 && r.is_finite()), "{report:?}");
    }

    /// `A X A = A` for a small matrix, which is kept whole. The parts have very different units, and one is empty.
    #[test]
    fn small_singular_matrices_get_a_pseudoinverse() {
        for flow in [false, true] {
            let part = |first: usize, unit: f64| if flow { swirl(9, 2.0) } else { diffusion(0, [9, 9, 1], false) }.into_iter().map(move |e| (first + e.0, first + e.1, unit * e.2));
            let n = 244;
            let a = Csr::from_entries(n, n, &part(0, 1.0).chain(part(82, 1e-12)).chain(part(163, 1e9)).collect::<Vec<_>>()).unwrap();
            let stages = Stages::new(&a, !flow).unwrap();
            assert!(stages.size == n && a.is_symmetric() != flow);
            for unit in 0..n {
                let mut x = vec![0.0; n];
                let column = times(&a, &(0..n).map(|i| f64::from(u8::from(i == unit))).collect::<Vec<_>>());
                inverse(&stages.last, 1, &column, &mut x);
                assert!(times(&a, &x).iter().zip(&column).all(|(y, b)| (y - b).abs() <= 1e-8 * norm(&column)), "column {unit}, flow {flow}");
            }
        }
    }
}
