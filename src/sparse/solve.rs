//! One call to solve a sparse system: picks the method, checks the answer, and falls back when it is not good enough.
use super::{multigrid::{Fast, Multigrid, Stages}, Csr, Prepared};
use crate::iterative::{drive, each, measure, Line, promising, residuals, Phase, Precond, Report, Settings, CHUNK};
use core::{cell::{Cell, OnceCell, RefCell}, ops::{Add, Mul, Range, Sub}};
use std::sync::{atomic::{AtomicBool, Ordering::Relaxed}, Mutex};

/// Method that produced the answer of [`Csr::solve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method { ConjugateGradients, BiCgStab, DenseLu }
/// Up to this order a dense factorization (at most 128 MiB) steps in when the iterations fail.
const DENSE: usize = 4096;

impl<T: Copy + Sync> Csr<T> {
    /// Whether `same(a_ij, a_ji)` holds for all stored entries.
    fn mirrored(&self, same: impl Fn(T, T) -> bool + Sync) -> bool {
        let all = AtomicBool::new(self.rows == self.cols);
        each((0..self.rows).step_by(CHUNK), |lo| {
            let mirrored = |i: usize, j: usize, v: T| {
                let row = self.start[j]..self.start[j + 1];
                self.col[row.clone()].binary_search(&(i as u32)).is_ok_and(|at| same(v, self.val[row.start + at]))
            };
            let ok = all.load(Relaxed) && (lo..(lo + CHUNK).min(self.rows)).all(|i| self.row(i).all(|(j, v)| mirrored(i, j, v)));
            if !ok { all.store(false, Relaxed) }
        });
        all.into_inner()
    }
}

impl Csr<f64> {
    /// Whether the matrix equals its transpose exactly.
    pub fn is_symmetric(&self) -> bool { self.mirrored(|a, b| a == b) }

    fn diagonal(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.rows];
        each(d.chunks_mut(CHUNK).enumerate(), |(c, d)| for (i, d) in d.iter_mut().enumerate() {
            let i = c * CHUNK + i;
            *d = self.row(i).find(|e| e.0 == i).map_or(0.0, |e| e.1);
        });
        d
    }

    /// Solves `A X = B` for `nrhs` columns stored one after the other, without tuning. Symmetric matrices with a positive
    /// diagonal start with conjugate gradients, all others with BiCGStab. Both begin with cheap steps; if those turn out
    /// to be too slow, a multigrid preconditioner is built. Small systems that resist go to the verified dense solver.
    /// Always look at `converged`: a failure is reported, not hidden.
    pub fn solve(&self, nrhs: usize, b: &[f64], set: &Settings) -> (Vec<f64>, Report, Method) {
        let _timer = crate::monitor::enter("sparse.solve");
        let n = self.rows;
        assert_eq!(n, self.cols, "bismuth::sparse: solve needs a square matrix");
        let set = Settings { whole: false, ..*set };
        let diagonal = self.diagonal();
        if n > 0 && diagonal.iter().all(|&d| d < 0.0) {
            // A common sign convention for diffusion. Turning the signs of both sides changes nothing else.
            let turned = Csr { val: self.val.iter().map(|v| -v).collect(), start: self.start.clone(), col: self.col.clone(), ..*self };
            return turned.solve(nrhs, &b.iter().map(|b| -b).collect::<Vec<_>>(), &set)
        }
        let inverse: Vec<f64> = diagonal.iter().map(|&d| if d.is_normal() { 1.0 / d } else { 1.0 }).collect();
        let stages = OnceCell::new();
        let mut best = (Vec::new(), Report { steps: 0, residuals: Vec::new(), converged: false }, Method::BiCgStab);
        let symmetric = self.is_symmetric();
        if diagonal.iter().all(|&d| d > 0.0) && symmetric {
            let (x, report) = self.iterate(nrhs, b, &set, &inverse, &stages, symmetric, true);
            best = (x, report, Method::ConjugateGradients);
        }
        if !best.1.converged {
            let (x, report) = self.iterate(nrhs, b, &set, &inverse, &stages, symmetric, false);
            if best.0.is_empty() || report.converged { best = (x, report, Method::BiCgStab) }
        }
        if !best.1.converged && n <= DENSE {
            let mut a = vec![0.0; n * n];
            for i in 0..n { for (j, v) in self.row(i) { a[i + j * n] = v } }
            if let Ok((x, _, _)) = crate::solve_f64_ir(n, nrhs, &a, b) {
                best = (x, best.1, Method::DenseLu);
                let full = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| self.mul_rows(rows, k, x, y);
                best.1.residuals = residuals(n, nrhs, &full, b, &best.0);
                best.1.converged = best.1.residuals.iter().all(|&r| r <= set.tol);
            }
        }
        best
    }

    /// Conjugate gradients or BiCGStab: a few steps scaled by the diagonal, then multigrid if they are too slow, then
    /// scaled steps to the end. All of it runs in f32 until rounding gets in the way, and from then on in f64. Every phase
    /// starts from what the one before has reached.
    fn iterate(&self, nrhs: usize, b: &[f64], set: &Settings, inverse: &[f64], stages: &OnceCell<Option<Stages>>, symmetric: bool, cg: bool) -> (Vec<f64>, Report) {
        // BiCGStab works on A D^-1, which needs no extra pass over the vectors.
        let mut scaled = None;
        if !cg {
            let mut a = self.clone();
            for (v, &c) in a.val.iter_mut().zip(self.col.iter()) { *v *= inverse[c as usize] }
            scaled = Some(a);
        }
        let main = scaled.as_ref().unwrap_or(self);
        let (single, double) = (|v: f64| v as f32, |v: f64| v);
        let (low, exact, plain) = (Fast::new(main, single), OnceCell::new(), OnceCell::new());
        let (grid, fine_grid) = (OnceCell::new(), OnceCell::new());
        let op = |rows: Range<usize>, k: usize, x: &[f32], y: &mut [f32]| low.mul_rows(rows, k, x, y);
        let full = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| self.mul_rows(rows, k, x, y);
        let back = |k: usize, x: &mut [f32]| if !cg { for (x, d) in x.chunks_mut(k).zip(inverse) { x.iter_mut().for_each(|x| *x = (f64::from(*x) * d) as f32) } };
        let back64 = |k: usize, x: &mut [f64]| if !cg { for (x, d) in x.chunks_mut(k).zip(inverse) { x.iter_mut().for_each(|x| *x *= d) } };
        let quick = Phase { op: &op, whole: false, cg: cg.then_some(Precond::Diagonal(inverse)), back: &back, limit: QUICK };
        // What multigrid had reached when it was undone, and its `|r|^2`.
        let (rough, reached) = (Cell::new(false), RefCell::new(None::<(Vec<f64>, Line)>));
        drive(self.rows, nrhs, 1, &full, b, set, &|sys, b, r, x, goal, budget| {
            let (mut steps, mut now) = (0, [f64::INFINITY; 8]);
            let mut before: Option<(Vec<f64>, bool)> = None; // `x` and `rough` before multigrid that rests on a guess
            if budget == set.max_steps { // other right-hand sides
                reached.replace(None);
                rough.set(false);
            }
            for next in 0..6 {
                if steps >= budget || (0..8).all(|j| now[j] <= goal[j]) { break }
                if let (4, Some((first, was)), Some(Some(stages))) = (next, &before, stages.get()) {
                    if (0..8).all(|j| now[j] <= 4.0 * goal[j]) { break } // good enough, `goal` is half of what was asked for
                    // The guess was wrong. From here on everything is as if there had been no multigrid, except for the steps.
                    stages.refused.set(true);
                    reached.replace(Some((x.to_vec(), now)));
                    x.copy_from_slice(first);
                    now = sys.residual(x, b, r, &sys.sums());
                    rough.set(*was);
                }
                // Phases 0, 2 and 4 are in f32. Slow multigrid is tried again in f64 in any case: rounding inside the cycle
                // spoils it without a trace in the residual.
                if [0, 2, 4].contains(&next) && rough.get() || next == 1 && !rough.get() { continue }
                let left = budget - steps;
                let more = match next {
                    0 => quick.run(sys, single, b, r, x, goal, left, &rough),
                    4 => Phase { limit: (400, 1000), ..quick }.run(sys, single, b, r, x, goal, left, &rough),
                    2 | 3 => {
                        let Some(stages) = stages.get_or_init(|| Stages::new(self, symmetric)) else { continue };
                        if stages.refused.get() { continue }
                        if stages.guess && before.is_none() { before = Some((x.to_vec(), rough.get())) }
                        let (fast, fine) = if stages.guess { (GUESS, GUESS) } else { (FAST_GRID, GRID) };
                        let plain = plain.get_or_init(|| self.prepare());
                        if next == 2 {
                            let m = grid.get_or_init(|| Multigrid::new(self, stages, single));
                            if cg {
                                let m = |_: Range<usize>, k: usize, r: &[f32], z: &mut [f32]| m.apply(k, r, z);
                                Phase { cg: Some(Precond::Whole(&m)), limit: fast, ..quick }.run(sys, single, b, r, x, goal, left, &rough)
                            } else { right(plain, m, single, fine, |p| p.run(sys, double, b, r, x, goal, left, &rough)) }
                        } else {
                            let m = fine_grid.get_or_init(|| Multigrid::new(self, stages, double));
                            if cg {
                                let m = |_: Range<usize>, k: usize, r: &[f64], z: &mut [f64]| m.apply(k, r, z);
                                let op = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| plain.mul_rows(rows, k, x, y);
                                Phase { op: &op, whole: false, cg: Some(Precond::Whole(&m)), back: &back64, limit: fine }.run(sys, double, b, r, x, goal, left, &rough)
                            } else { right(plain, m, double, fine, |p| p.run(sys, double, b, r, x, goal, left, &rough)) }
                        }
                    }
                    _ => {
                        let a = exact.get_or_init(|| main.prepare());
                        let op = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| a.mul_rows(rows, k, x, y);
                        let limit = if next == 1 { QUICK } else { (usize::MAX, 0) };
                        Phase { op: &op, whole: false, cg: cg.then_some(Precond::Diagonal(inverse)), back: &back64, limit }.run(sys, double, b, r, x, goal, left, &rough)
                    }
                };
                (steps, now) = (steps + more.0, more.1);
            }
            // Out of steps: what was undone is still the answer if it was better, or if there is no other.
            if let (true, Some((other, norm))) = (steps >= budget, reached.take()) {
                for (e, (x, other)) in x.iter_mut().zip(other).enumerate() { if norm[e % 8] < now[e % 8] || now[e % 8].is_nan() { *x = other } }
            }
            steps
        })
    }
}

impl Csr<[f64; 2]> {
    /// Whether the matrix equals its conjugate transpose exactly.
    pub fn is_hermitian(&self) -> bool { self.mirrored(|a, b| a == [b[0], -b[1]]) }

    /// Solves `A X = B` for complex numbers, like [`Csr::<f64>::solve`]. If `A` or a multiple of it is Hermitian, or if complex
    /// BiCGStab is too slow, the system is solved as a real one with twice as many unknowns, where multigrid is available.
    pub fn solve(&self, nrhs: usize, b: &[[f64; 2]], set: &Settings) -> (Vec<[f64; 2]>, Report, Method) {
        let n = self.rows;
        assert_eq!(n, self.cols, "bismuth::sparse: solve needs a square matrix");
        assert_eq!(Some(b.len()), n.checked_mul(nrhs), "bismuth::sparse: b must hold n * nrhs numbers");
        assert!(n <= u32::MAX as usize / 2, "bismuth::sparse: complex solve is limited to 2^31 - 1 unknowns");
        let set = Settings { whole: false, ..*set };
        let times = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        // Rows are multiplied by numbers of absolute value 1 that make the diagonal positive. All residuals stay as they are.
        let (mut turn, mut size) = (vec![[1.0, 0.0]; n], vec![1.0; n]);
        for i in 0..n {
            let d = self.row(i).find(|e| e.0 == i).map_or([1.0, 0.0], |e| e.1);
            let s = d[0].hypot(d[1]);
            if s.is_normal() { (turn[i], size[i]) = ([d[0] / s, -d[1] / s], s) }
        }
        let mut a = self.clone();
        for i in 0..n { for v in &mut a.val[self.start[i]..self.start[i + 1]] { if turn[i] != [1.0, 0.0] { *v = times(turn[i], *v) } } }
        let rhs: Vec<_> = b.chunks(n.max(1)).flat_map(|b| b.iter().zip(&turn)).map(|(b, t)| if *t == [1.0, 0.0] { *b } else { times(*t, *b) }).collect();

        let wave = |limit| {
            let mut a = a.clone(); // A |D|^-1, as for real numbers
            for (v, &c) in a.val.iter_mut().zip(self.col.iter()) { *v = v.map(|v| v / size[c as usize]) }
            let op = |rows: Range<usize>, k: usize, x: &[[f64; 2]], y: &mut [[f64; 2]]| a.mul_rows(rows, k, x, y);
            let (mut x, report) = promising(n, nrhs, &op, &rhs, &set, limit);
            for x in x.chunks_mut(n.max(1)) { for (x, s) in x.iter_mut().zip(&size) { *x = x.map(|x| x / s) } }
            (x, report, Method::BiCgStab)
        };
        let real = |set: &Settings| {
            let (mut start, mut col, mut val) = (vec![0], Vec::with_capacity(4 * a.stored()), Vec::with_capacity(4 * a.stored()));
            for i in 0..n { for part in 0..2 {
                for (j, v) in a.row(i) { for (c, v) in [[v[0], -v[1]], [v[1], v[0]]][part].iter().enumerate() {
                    if *v != 0.0 { col.push((2 * j + c) as u32); val.push(*v) }
                } }
                start.push(col.len());
            } }
            let (x, report, method) = Csr { rows: 2 * n, cols: 2 * n, start: start.into(), col: col.into(), val }.solve(nrhs, rhs.as_flattened(), set);
            (x.as_chunks().0.to_vec(), report, method)
        };
        let mut best = if a.is_hermitian() { real(&set) } else {
            let mut best = wave(QUICK);
            if !best.1.converged { best = real(&Settings { max_steps: set.max_steps.min(200), ..set }) }
            best
        };
        if !best.1.converged {
            let last = wave((usize::MAX, 0));
            if last.1.converged { best = last }
        }
        // Measured once more on the system that was given.
        let full = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| self.mul_rows(rows, k, x.as_chunks().0, y.as_chunks_mut().0);
        best.1.residuals = measure(n, nrhs, 2, &full, false, b.as_flattened(), best.0.as_flattened());
        best.1.converged = best.1.residuals.iter().all(|&r| r <= set.tol);
        best
    }
}

/// Hands `run` BiCGStab on `A M`, in f64 even if `M` works in f32: the smooth vectors it returns nearly cancel in the product.
fn right<T, F, R>(a: &Prepared, m: &Multigrid<T, F>, cast: F, limit: (usize, usize), run: impl FnOnce(Phase<f64>) -> R) -> R
where T: Copy + Default + PartialEq + Into<f64> + Send + Sync + 'static + Add<Output = T> + Sub<Output = T> + Mul<Output = T>, F: Fn(f64) -> T + Copy + Sync {
    let between = Mutex::new((Vec::new(), Vec::new(), Vec::new()));
    let through = |k: usize, x: &[f64], then: &mut dyn FnMut(&[f64])| {
        let mut guard = between.lock().unwrap();
        let (small, z, wide) = &mut *guard;
        small.resize(x.len(), T::default());
        z.resize(x.len(), T::default());
        wide.resize(x.len(), 0.0);
        each(small.chunks_mut(CHUNK).zip(x.chunks(CHUNK)), |(s, x)| for (s, x) in s.iter_mut().zip(x) { *s = cast(*x) });
        m.apply(k, small, z);
        each(wide.chunks_mut(CHUNK).zip(z.chunks(CHUNK)), |(w, z)| for (w, z) in w.iter_mut().zip(z) { *w = (*z).into() });
        then(wide);
    };
    let op = |_: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| through(k, x, &mut |z| a.mul(k, z, y));
    let back = |k: usize, x: &mut [f64]| { let given = x.to_vec(); through(k, &given, &mut |z| x.copy_from_slice(z)) };
    run(Phase { op: &op, whole: true, cg: None, back: &back, limit })
}

/// Cheap steps go on after the 30th only while they promise to be done by the 110th. Such early estimates are optimistic:
/// in practice this separates systems of about 200 steps, where building multigrid begins to pay.
const QUICK: (usize, usize) = (30, 110);
/// The same for steps with multigrid. They usually take 15 to 30, so more in f32 is a sign of rounding.
const FAST_GRID: (usize, usize) = (15, 80);
const GRID: (usize, usize) = (30, 250);
/// The same for multigrid that rests on a guess. A wrong one costs at most two such phases, one in f32 and one in f64.
const GUESS: (usize, usize) = (10, 110);

#[cfg(test)]
mod tests {
    use super::*;

    /// Free grids of 45 x 45 unknowns side by side, with something added to the diagonal of each.
    fn grids(more: &[f64]) -> Csr<f64> {
        const M: usize = 45;
        let mut e = Vec::new();
        for (p, more) in more.iter().enumerate() { for i in 0..M * M {
            let at = p * M * M + i;
            e.push((at, at, *more));
            for (inside, j) in [(i % M + 1 < M, at + 1), (i / M + 1 < M, at + M)] {
                if inside { e.extend([(at, at, 1.0), (j, j, 1.0), (at, j, -1.0), (j, at, -1.0)]) }
            }
        } }
        Csr::from_entries(more.len() * M * M, more.len() * M * M, &e).unwrap()
    }

    /// That the first eight right-hand sides need f64 says nothing about the next ones.
    #[test]
    fn every_group_is_solved_as_if_alone() {
        let n = 400;
        let wave = |k: usize| (0..n).map(move |i| (core::f64::consts::PI * (k * (i + 1)) as f64 / (n + 1) as f64).sin());
        let a = Csr::from_entries(n, n, &(0..n).flat_map(|i| [(i, i, 2.0), (i, (i + 1) % n, if i + 1 < n { -1.0 } else { 0.0 }), ((i + 1) % n, i, if i + 1 < n { -1.0 } else { 0.0 })]).collect::<Vec<_>>()).unwrap();
        let mut random = crate::dirac::gauge::Rng(5);
        let hard: Vec<f64> = (0..8 * n).map(|_| random.sym()).collect();
        let easy: Vec<f64> = (0..8).flat_map(|l| wave(n - l)).collect();
        let inverse = vec![0.5; n];
        for cg in [true, false] {
            let run = |nrhs, b: &[f64]| a.iterate(nrhs, b, &Settings { tol: 1e-13, max_steps: 5000, ..Settings::default() }, &inverse, &OnceCell::from(None), true, cg);
            let (x, report) = run(16, &[&hard[..], &easy].concat());
            let alone = run(8, &easy);
            println!("{cg}: {report:?}, {:?} alone", alone.1);
            assert!(x[8 * n..] == alone.0 && report.residuals[8..] == alone.1.residuals);
        }
    }

    /// Multigrid may take numbers for rounding that matter. Here it is built as if the small shifts of six grids were
    /// nothing, although the right-hand side needs them. The solve must undo what it did and end with the same bits as
    /// without multigrid, after no more than the two phases that it was given.
    #[test]
    fn a_wrong_guess_is_undone_and_costs_few_steps() {
        let a = grids(&[6e-6, 9e-6, 1.5e-5, 2.4e-5, 3e-5, 6e-5, 0.0]);
        let (n, mut random) = (a.rows, crate::dirac::gauge::Rng(5));
        let mut b: Vec<f64> = (0..n).map(|_| random.sym()).collect();
        let free = &mut b[n / 7 * 6..];
        let mean = free.iter().sum::<f64>() / free.len() as f64;
        free.iter_mut().for_each(|b| *b -= mean); // or the last grid has no solution
        let inverse: Vec<f64> = a.diagonal().iter().map(|d| 1.0 / d).collect();
        for cg in [true, false] {
            let run = |stages: &_, max_steps| a.iterate(1, &b, &Settings { tol: 1e-6, max_steps, ..Settings::default() }, &inverse, stages, true, cg);
            let wrong = || OnceCell::from(Stages::new(&grids(&[0.0; 7]), true));
            // Where the steps are not enough for either way, the better of the two answers counts.
            let (_, few) = run(&OnceCell::from(None), 200);
            let (_, best) = run(&wrong(), 200);
            println!("{cg}: {few:?} without, {best:?} with a wrong guess");
            assert!(best.residuals[0] < 0.5 * few.residuals[0]); // only what multigrid had reached is that good here
            let (x, plain) = run(&OnceCell::from(None), 5000);
            let wrong = wrong();
            let (tried, again) = (run(&wrong, 5000), run(&wrong, 5000));
            let refused = wrong.get().unwrap().as_ref().unwrap().refused.get();
            println!("{cg}: {plain:?} without, {:?} with a wrong guess, {} the second time, refused: {refused}", tried.1, again.1.steps);
            assert!(plain.converged && refused && tried.0 == x && again.0 == x && again.1.steps == plain.steps);
            assert!((plain.steps + GUESS.0..=plain.steps + 2 * GUESS.1).contains(&tried.1.steps));
        }
    }
}
