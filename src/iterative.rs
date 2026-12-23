//! Iterative solvers for any linear operator, several right-hand sides at a time.
//!
//! The operator is a function, so the matrix can be sparse, a stencil or never stored at all. It computes only the
//! rows it is asked for; the solver spreads them over the threads. Vectors handed to it lie side by side: entry `i`
//! of vector `l` out of `k` is `x[i * k + l]`. Every answer is checked against a freshly computed `b - A x`. Results
//! are bit-identical for every thread count, with and without AVX2, if the operator's are.
use core::ops::Range;

/// Defines a function that is compiled twice: for AVX2, used where the CPU has it, and for any CPU. No fused operations
/// are used, so both give the same bits. Generic parameters are written twice: with their bounds and by name.
macro_rules! wide {
    ($(#[$doc:meta])* $see:vis fn $name:ident [$($bound:tt)*] [$($by:ident),*] ($($a:ident: $t:ty),* $(,)?) $(-> $out:ty)? $body:block) => {
        $(#[$doc])* #[allow(clippy::too_many_arguments)]
        $see fn $name<$($bound)*>($($a: $t),*) $(-> $out)? {
            #[allow(clippy::too_many_arguments)] #[inline(always)]
            fn plain<$($bound)*>($($a: $t),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")] #[allow(clippy::too_many_arguments)] #[target_feature(enable = "avx2")]
            unsafe fn avx2<$($bound)*>($($a: $t),*) $(-> $out)? { plain::<$($by),*>($($a),*) }
            #[cfg(target_arch = "x86_64")]
            // SAFETY: called only after AVX2 was detected on this CPU.
            if crate::avx2_fma() { return unsafe { avx2::<$($by),*>($($a),*) } }
            plain::<$($by),*>($($a),*)
        }
    };
}
mod bicgstab;
mod cg;
mod factor;
mod loops;
mod mixed;
mod system;
pub(crate) use self::mixed::Phase;
pub(crate) use self::system::{each, Line, System, CHUNK};
pub(crate) use self::bicgstab::promising;
pub use self::bicgstab::{bicgstab, zbicgstab};
pub use self::cg::{cg, zcg, Precond};

/// `f(rows, k, x, y)` writes the given rows of `A X` to `y` (`rows.len() * k` numbers) for `k` = 1, 2, 4 or 8 vectors.
pub type Rows<'a, T> = dyn Fn(Range<usize>, usize, &[T], &mut [T]) + Sync + 'a;

/// When to stop, and how to call the operator.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Largest accepted `|b - A x| / |b|` (2-norm) for every right-hand side.
    pub tol: f64,
    /// Most steps for each group of up to eight real or four complex right-hand sides.
    pub max_steps: usize,
    /// Ask for all rows in one call on the calling thread, for operators that bring their own threads.
    pub whole: bool,
}
impl Default for Settings { fn default() -> Self { Settings { tol: 1e-10, max_steps: 10_000, whole: false } } }

/// What was achieved. `residuals` are measured on the returned vectors; `converged` means all are within `tol`.
#[derive(Clone, Debug)]
pub struct Report { pub steps: usize, pub residuals: Vec<f64>, pub converged: bool }

/// Power of two next to the largest entry, 0 for a zero vector and NaN if any entry is not finite.
fn scale_of(b: &[f64]) -> f64 {
    if b.iter().any(|v| !v.is_finite()) { return f64::NAN }
    let max = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    if max > 0.0 { 2f64.powi((max.log2().floor() as i32).clamp(-1022, 1022)) } else { 0.0 }
}

/// Measures `|b - A x| / |b|` for each of `nrhs` columns stored one after the other. Not finite if `x` or `b` is not.
/// For `b = 0` it is 0 if `A x` is 0 too, and infinite otherwise.
pub fn residuals(n: usize, nrhs: usize, a: &Rows<f64>, b: &[f64], x: &[f64]) -> Vec<f64> {
    assert!(Some(b.len()) == n.checked_mul(nrhs) && x.len() == b.len(), "bismuth::iterative: b and x must hold n * nrhs numbers");
    measure(n, nrhs, 1, a, false, b, x)
}

pub(crate) fn measure(n: usize, nrhs: usize, parts: usize, a: &Rows<f64>, whole: bool, b: &[f64], x: &[f64]) -> Vec<f64> {
    if n == 0 { return vec![0.0; nrhs] }
    b.chunks(n * 8).zip(x.chunks(n * 8)).flat_map(|(b, x)| {
        let sys = System { n, k: (b.len() / (n * parts)).next_power_of_two(), parts, a, whole };
        let scale: Vec<f64> = b.chunks(n * parts).map(scale_of).collect();
        let (mut rhs, mut inner, mut r, sums) = (sys.zeros(), sys.zeros(), sys.zeros(), sys.sums());
        sys.interleave(b, &scale, &mut rhs);
        let norm = sys.residual(&inner, &rhs, &mut r, &sums);
        let own = x.chunks(n * parts).map(scale_of);
        let scale: Vec<f64> = scale.iter().zip(own).map(|(&s, own)| if s == 0.0 || own.is_nan() { own } else { s }).collect();
        sys.interleave(x, &scale, &mut inner);
        let now = sys.residual(&inner, &rhs, &mut r, &sums);
        // Squares can be 0 where the numbers are not.
        let size = |r: &[f64], l: usize| r.chunks_exact(sys.width()).flat_map(|r| &r[l * parts..][..parts]).fold(0.0f64, |s, &v| s.hypot(v));
        let now: Vec<f64> = (0..scale.len()).map(|l| if now[l * parts] < 1e-280 { size(&r, l) } else { now[l * parts].sqrt() }).collect();
        // Where b = 0 there is nothing to compare A x with, so not one entry may differ from 0, neither for the scaled x
        // nor for x itself. If the scaling loses small entries, only x itself counts.
        let lossy = |l: usize| x[l * n * parts..][..n * parts].iter().any(|&v| v / scale[l] * scale[l] != v);
        let mut same: Vec<bool> = (0..scale.len()).map(|l| norm[l * parts] > 0.0 || now[l] == 0.0 || lossy(l)).collect();
        if (0..scale.len()).any(|l| norm[l * parts] == 0.0 && same[l]) {
            sys.interleave(x, &vec![1.0; scale.len()], &mut inner);
            sys.residual(&inner, &rhs, &mut r, &sums);
            for (l, same) in same.iter_mut().enumerate() { *same = *same && (norm[l * parts] > 0.0 || size(&r, l) == 0.0) }
        }
        (0..scale.len()).map(move |l| {
            let norm = norm[l * parts];
            if scale[l].is_nan() { f64::NAN } else if norm > 0.0 { now[l] / norm.sqrt() } else if same[l] { 0.0 } else { f64::INFINITY }
        })
    }).collect()
}

/// `inner(system, b, r, x, goal, steps)` improves `x` until `|r|^2 <= goal`, updating `r` by recurrence.
pub(crate) type Inner<'a> = dyn Fn(&System<f64>, &[f64], &mut [f64], &mut [f64], Line, usize) -> usize + 'a;
/// Whether to take another step after so many steps, given the current `|r|^2`.
type More<'a> = dyn Fn(usize, &Line) -> bool + 'a;
/// Whether every `|r|^2` that began at `start` would reach `goal` within `most` steps at the rate of the first `steps`.
fn on_course(most: usize, steps: usize, start: &Line, now: &Line, goal: &Line) -> bool {
    (0..8).all(|j| now[j] <= goal[j] || (start[j] / now[j]).ln() * most as f64 >= (start[j] / goal[j]).ln() * steps as f64)
}
/// Folds the correction in the first vector into the solution and replaces the second, whose `|r|^2` is said to be the
/// given one, by the true residual.
type Refresh<'a, T> = Option<&'a dyn Fn(&mut [T], &mut [T], &Line)>;

/// Outer loop shared by all methods. The residual is then recomputed; if rounding made the two disagree, the method starts again.
pub(crate) fn drive(n: usize, nrhs: usize, parts: usize, a: &Rows<f64>, b: &[f64], set: &Settings,
         inner: &Inner) -> (Vec<f64>, Report) {
    assert_eq!(Some(b.len()), (n * parts).checked_mul(nrhs), "bismuth::iterative: b must hold n * nrhs numbers");
    let (mut out, mut most) = (vec![0.0; b.len()], 0);
    for (b, out) in b.chunks(n.max(1) * 8).zip(out.chunks_mut(n.max(1) * 8)) {
        let sys = System { n, k: (b.len() / (n * parts)).next_power_of_two(), parts, a, whole: set.whole };
        let scale: Vec<f64> = b.chunks(n * parts).map(scale_of).collect();
        let (mut rhs, mut x, mut r, sums) = (sys.zeros(), sys.zeros(), sys.zeros(), sys.sums());
        sys.interleave(b, &scale, &mut rhs);
        let norm = sys.residual(&x, &rhs, &mut r, &sums);
        let (goal, mut now, mut steps) = (norm.map(|v| v * set.tol * set.tol), norm, 0);
        while steps < set.max_steps && (0..8).any(|j| now[j] > goal[j]) {
            steps += inner(&sys, &rhs, &mut r, &mut x, goal.map(|g| 0.25 * g), set.max_steps - steps);
            let before = core::mem::replace(&mut now, sys.residual(&x, &rhs, &mut r, &sums));
            if !(0..8).any(|j| now[j] > goal[j] && now[j] < 0.25 * before[j]) { break } // no more progress
        }
        each(out.chunks_mut(n * parts).enumerate(), |(l, out)| for (i, out) in out.chunks_exact_mut(parts).enumerate() {
            for p in 0..parts { out[p] = x[i * sys.width() + l * parts + p] * scale[l] }
        });
        most = most.max(steps);
    }
    // Measured on the numbers handed back, because undoing the scaling may have rounded them.
    let residuals = measure(n, nrhs, parts, a, set.whole, b, &out);
    let converged = residuals.iter().all(|&r| r <= set.tol);
    (out, Report { steps: most, residuals, converged })
}
