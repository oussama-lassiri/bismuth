//! One call to solve a sparse system: picks the method, checks the answer, and falls back when it is not good enough.
use super::Csr;
use crate::iterative::{bicgstab, cg, mixed_bicgstab, mixed_cg, residuals, Precond, Report, Settings};
use core::ops::Range;

/// Method that produced the answer of [`Csr::solve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method { ConjugateGradients, BiCgStab, DenseLu }
/// Up to this order a dense factorization (at most 128 MiB) steps in when the iterations fail.
const DENSE: usize = 4096;

impl Csr<f64> {
    /// Whether the matrix equals its transpose exactly.
    pub fn is_symmetric(&self) -> bool {
        // Visiting the rows in order meets the entries of every column in ascending order as well.
        let mut next = self.start[..self.rows].to_vec();
        self.rows == self.cols && (0..self.rows).all(|i| self.row(i).all(|(j, v)| {
            let e = next[j];
            next[j] += 1;
            e < self.start[j + 1] && self.col[e] as usize == i && self.val[e] == v
        }))
    }

    /// Solves `A X = B` for `nrhs` columns stored one after the other, without tuning. Symmetric matrices with a positive
    /// diagonal start with conjugate gradients, all others with BiCGStab, both scaled by the diagonal. Small systems
    /// that resist go to the verified dense solver. Always look at `converged`: a failure is reported, not hidden.
    pub fn solve(&self, nrhs: usize, b: &[f64], set: &Settings) -> (Vec<f64>, Report, Method) {
        let _timer = crate::monitor::enter("sparse.solve");
        let n = self.rows;
        assert_eq!(n, self.cols, "bismuth::sparse: solve needs a square matrix");
        let set = Settings { whole: false, ..*set };
        let diagonal: Vec<f64> = (0..n).map(|i| self.row(i).find(|e| e.0 == i).map_or(0.0, |e| e.1)).collect();
        let inverse: Vec<f64> = diagonal.iter().map(|&d| if d.is_normal() { 1.0 / d } else { 1.0 }).collect();
        let full = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| self.mul_rows(rows, k, x, y);
        // The same product with rounded values `v`. Values out of range for f32 end the f32 steps at once.
        let low = |v: &[f32], rows: Range<usize>, k: usize, x: &[f32], y: &mut [f32]| {
            self.product::<f32, _, 1>(v, |v| v as f32, rows, k, x, y)
        };
        let mut best = (Vec::new(), Report { steps: 0, residuals: Vec::new(), converged: false }, Method::BiCgStab);
        if diagonal.iter().all(|&d| d > 0.0) && self.is_symmetric() {
            let rounded: Vec<f32> = self.val.iter().map(|&v| v as f32).collect();
            let (mut x, mut report) = mixed_cg(n, nrhs, &full, &|rows, k, x, y| low(&rounded, rows, k, x, y), &inverse, b, &set);
            if !report.converged { (x, report) = cg(n, nrhs, &full, Precond::Diagonal(&inverse), b, &set) }
            best = (x, report, Method::ConjugateGradients);
        }
        if !best.1.converged {
            // Solve A D^-1 y = b and return x = D^-1 y; the residual keeps its meaning.
            let mut scaled = self.clone();
            for (v, &c) in scaled.val.iter_mut().zip(&self.col) { *v *= inverse[c as usize] }
            let rounded: Vec<f32> = scaled.val.iter().map(|&v| v as f32).collect();
            let full = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| scaled.mul_rows(rows, k, x, y);
            let (mut x, mut report) = mixed_bicgstab(n, nrhs, &full, &|rows, k, x, y| low(&rounded, rows, k, x, y), b, &set);
            if !report.converged { (x, report) = bicgstab(n, nrhs, &full, b, &set) }
            for x in x.chunks_mut(n.max(1)) { for (x, d) in x.iter_mut().zip(&inverse) { *x *= d } }
            if best.0.is_empty() || report.converged { best = (x, report, Method::BiCgStab) }
        }
        if !best.1.converged && n <= DENSE {
            let mut a = vec![0.0; n * n];
            for i in 0..n { for (j, v) in self.row(i) { a[i + j * n] = v } }
            if let Ok((x, _, _)) = crate::solve_f64_ir(n, nrhs, &a, b) { best = (x, best.1, Method::DenseLu) }
        }
        best.1.residuals = residuals(n, nrhs, &full, b, &best.0);
        best.1.converged = best.1.residuals.iter().all(|&r| r <= set.tol);
        best
    }
}
