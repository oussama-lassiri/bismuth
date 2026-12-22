//! One call to solve a sparse system: picks the method, checks the answer, and falls back when it is not good enough.
use super::{multigrid::{Fast, Multigrid, Stages}, Csr, Prepared};
use crate::iterative::{drive, each, residuals, Phase, Precond, Report, Settings, CHUNK};
use core::{cell::{Cell, OnceCell}, ops::{Add, Mul, Range, Sub}};
use std::sync::{atomic::{AtomicBool, Ordering::Relaxed}, Mutex};

/// Method that produced the answer of [`Csr::solve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method { ConjugateGradients, BiCgStab, DenseLu }
/// Up to this order a dense factorization (at most 128 MiB) steps in when the iterations fail.
const DENSE: usize = 4096;

impl Csr<f64> {
    /// Whether the matrix equals its transpose exactly.
    pub fn is_symmetric(&self) -> bool {
        let same = AtomicBool::new(self.rows == self.cols);
        each((0..self.rows).step_by(CHUNK), |lo| {
            let mirrored = |i: usize, j: usize, v: f64| {
                let row = self.start[j]..self.start[j + 1];
                self.col[row.clone()].binary_search(&(i as u32)).is_ok_and(|at| self.val[row.start + at] == v)
            };
            let ok = same.load(Relaxed) && (lo..(lo + CHUNK).min(self.rows)).all(|i| self.row(i).all(|(j, v)| i == j || mirrored(i, j, v)));
            if !ok { same.store(false, Relaxed) }
        });
        same.into_inner()
    }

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
        if diagonal.iter().all(|&d| d > 0.0) && self.is_symmetric() {
            let (x, report) = self.iterate(nrhs, b, &set, &inverse, &stages, true);
            best = (x, report, Method::ConjugateGradients);
        }
        if !best.1.converged {
            let (x, report) = self.iterate(nrhs, b, &set, &inverse, &stages, false);
            if best.0.is_empty() || report.converged { best = (x, report, Method::BiCgStab) }
        }
        if !best.1.converged && n <= DENSE {
            let mut a = vec![0.0; n * n];
            for i in 0..n { for (j, v) in self.row(i) { a[i + j * n] = v } }
            if let Ok((x, _, _)) = crate::solve_f64_ir(n, nrhs, &a, b) { best = (x, best.1, Method::DenseLu) }
        }
        let full = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| self.mul_rows(rows, k, x, y);
        best.1.residuals = residuals(n, nrhs, &full, b, &best.0);
        best.1.converged = best.1.residuals.iter().all(|&r| r <= set.tol);
        best
    }

    /// Conjugate gradients or BiCGStab: a few steps scaled by the diagonal, then multigrid if they are too slow, then
    /// scaled steps to the end. All of it runs in f32 until rounding gets in the way, and from then on in f64. Every phase
    /// starts from what the one before has reached.
    fn iterate(&self, nrhs: usize, b: &[f64], set: &Settings, inverse: &[f64], stages: &OnceCell<Option<Stages>>, cg: bool) -> (Vec<f64>, Report) {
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
        let rough = Cell::new(false);
        drive(self.rows, nrhs, 1, &full, b, set, &|sys, b, r, x, goal, budget| {
            let (mut steps, mut now) = (0, [f64::INFINITY; 8]);
            for next in 0..6 {
                if steps >= budget || (0..8).all(|j| now[j] <= goal[j]) { break }
                // Phases 0, 2 and 4 are in f32. Slow multigrid is tried again in f64 in any case: rounding inside the cycle
                // spoils it without a trace in the residual.
                if [0, 2, 4].contains(&next) && rough.get() || next == 1 && !rough.get() { continue }
                let left = budget - steps;
                let more = match next {
                    0 => quick.run(sys, single, b, r, x, goal, left, &rough),
                    4 => Phase { limit: (400, 1000), ..quick }.run(sys, single, b, r, x, goal, left, &rough),
                    2 | 3 => {
                        let Some(stages) = stages.get_or_init(|| Stages::new(self)) else { continue };
                        let plain = plain.get_or_init(|| self.prepare());
                        if next == 2 {
                            let m = grid.get_or_init(|| Multigrid::new(self, stages, single));
                            if cg {
                                let m = |_: Range<usize>, k: usize, r: &[f32], z: &mut [f32]| m.apply(k, r, z);
                                Phase { cg: Some(Precond::Whole(&m)), limit: FAST_GRID, ..quick }.run(sys, single, b, r, x, goal, left, &rough)
                            } else { right(plain, m, single, |p| p.run(sys, double, b, r, x, goal, left, &rough)) }
                        } else {
                            let m = fine_grid.get_or_init(|| Multigrid::new(self, stages, double));
                            if cg {
                                let m = |_: Range<usize>, k: usize, r: &[f64], z: &mut [f64]| m.apply(k, r, z);
                                let op = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| plain.mul_rows(rows, k, x, y);
                                Phase { op: &op, whole: false, cg: Some(Precond::Whole(&m)), back: &back64, limit: GRID }.run(sys, double, b, r, x, goal, left, &rough)
                            } else { right(plain, m, double, |p| p.run(sys, double, b, r, x, goal, left, &rough)) }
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
            steps
        })
    }
}

/// Hands `run` BiCGStab on `A M`, in f64 even if `M` works in f32: the smooth vectors it returns nearly cancel in the product.
fn right<T, F, R>(a: &Prepared, m: &Multigrid<T, F>, cast: F, run: impl FnOnce(Phase<f64>) -> R) -> R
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
    run(Phase { op: &op, whole: true, cg: None, back: &back, limit: GRID })
}

/// Cheap steps go on after the 30th only while they promise to be done by the 110th. Such early estimates are optimistic:
/// in practice this separates systems of about 200 steps, where building multigrid begins to pay.
const QUICK: (usize, usize) = (30, 110);
/// The same for steps with multigrid. They usually take 15 to 30, so more in f32 is a sign of rounding.
const FAST_GRID: (usize, usize) = (15, 80);
const GRID: (usize, usize) = (30, 150);
