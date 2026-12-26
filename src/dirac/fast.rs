//! The faster way to solve for many right-hand sides, with every answer checked and BiCGStab behind it.
use super::op::{DiracOp, Spinor};
use super::solver::{fmax_nan, solve_mrhs_bicgstab, true_rel_residual, SolveStats};

/// An answer of the fast solver that misses the tolerance, but has a smaller error than this, is worth correcting.
const KEEP: f64 = 1e-2;

#[derive(Clone, Debug)]
pub struct FastStats {
    /// As for [`solve_mrhs_bicgstab`], but see [`solve_mrhs_fast`] for what `outer_restarts` and `inner_matvecs` count.
    pub stats: SolveStats,
    /// Right-hand sides that the fast solver did not answer by itself, so that `solve_mrhs_bicgstab` had to.
    pub fallback: usize,
}

/// [`solve_mrhs_bicgstab`], usually faster: same arguments, same meaning of the answers and of `converged`.
///
/// On x86-64 Linux with AVX2 and FMA, lattices with at least 8 time slices go to the Duet solver, eight right-hand
/// sides at a time. It starts one thread per core, at most as many as the library may use (`BISMUTH_NUM_THREADS`),
/// all gone when this returns. They wait for each other, so other programs on their cores can make this slower than
/// `solve_mrhs_bicgstab`, most of all without hyperthreading. Every answer is checked with [`true_rel_residual`]. What
/// misses `tol` goes to `solve_mrhs_bicgstab`, from Duet's answer if that came close; so do all other lattices,
/// processors and systems, and right-hand sides with NaN or Inf. The fallback count says how often that happened. A
/// column that nothing brings to `tol` gets the best of the answers that these solvers ended with.
///
/// `max_iters` bounds Duet to `2 * max_iters` operator applications per group of eight, and to a limit of its own, and
/// then applies to each call of `solve_mrhs_bicgstab` in full (two calls at most per right-hand side).
/// `inner_matvecs` adds up the applications of all groups and calls, `outer_restarts` the corrections and restarts.
///
/// Duet needs about 5 KB of memory per site besides `op`, the right-hand sides and the answers, for any number of
/// them. Without it, the fallback answers.
pub fn solve_mrhs_fast(op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize) -> (Vec<Vec<Spinor>>, FastStats) {
    let _timer = crate::monitor::enter("solver.solve_mrhs_fast");
    let (x, info, _) = solve_within(op, bs, tol, max_iters, crate::pool::threads());
    (x, info)
}

/// [`solve_mrhs_fast`] with a limit on its workers. Also returns how many Duet used.
fn solve_within(
    op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize, threads: usize,
) -> (Vec<Vec<Spinor>>, FastStats, usize) {
    let n = bs.len();
    for (r, b) in bs.iter().enumerate() {
        assert_eq!(b.len(), op.lat.vol, "solve_mrhs_fast: bs[{}].len() != vol", r);
    }
    // Nothing to do, or a tolerance that only the present solver gives a meaning.
    if n == 0 || !(tol > 0.0 && tol.is_finite()) {
        let (x, stats) = solve_mrhs_bicgstab(op, bs, tol, max_iters);
        return (x, FastStats { stats, fallback: n }, 0);
    }
    let mut xs = vec![Vec::new(); n];
    // Columns for Duet, and columns for BiCGStab from the start.
    let (mut tried, mut cold) = (Vec::new(), Vec::new());
    for (r, b) in bs.iter().enumerate() {
        let mut numbers = b.iter().flatten().flatten().flatten();
        if numbers.clone().all(|&z| z == 0.0) {
            xs[r] = vec![Spinor::default(); op.lat.vol];
        } else if numbers.all(|z| z.is_finite()) {
            tried.push(r);
        } else {
            cold.push(r);
        }
    }
    let mut stats = SolveStats { outer_restarts: 0, inner_matvecs: 0, max_true_rel_res: 0.0, converged: true };
    let columns: Vec<&[Spinor]> = tried.iter().map(|&r| &bs[r][..]).collect();
    let (answers, workers) = duet(op, &columns, tol, max_iters, threads, &mut stats);
    // Only the library's own operator, on the answer as returned, can accept a column.
    let mut found: Vec<(usize, f64, Vec<Spinor>)> = Vec::new();
    for (&r, x) in tried.iter().zip(answers) {
        match x {
            Some(x) => found.push((r, 0.0, x)),
            None => cold.push(r),
        }
    }
    measure(op, bs, &mut found);
    let mut warm = Vec::new();
    // The best answer so far of the columns in `cold`, if there is any better than zero.
    let mut kept: Vec<Option<(f64, Vec<Spinor>)>> = vec![None; n];
    for (r, res, x) in found {
        if res <= tol {
            stats.max_true_rel_res = stats.max_true_rel_res.max(res);
            xs[r] = x;
        } else if res < KEEP {
            warm.push((r, res, x));
        } else {
            cold.push(r);
            kept[r] = Some((res, x)).filter(|_| res < 1.0);
        }
    }
    let fallback = warm.len() + cold.len();
    if !warm.is_empty() {
        for (r, res, x) in correct(op, bs, tol, max_iters, warm, &mut stats) {
            if res <= tol {
                stats.max_true_rel_res = stats.max_true_rel_res.max(res);
                xs[r] = x;
            } else {
                cold.push(r);
                kept[r] = Some((res, x));
            }
        }
    }
    if !cold.is_empty() {
        cold.sort();
        let chosen: Vec<Vec<Spinor>>;
        let rest = if cold.len() == n {
            bs
        } else {
            chosen = cold.iter().map(|&r| bs[r].clone()).collect();
            &chosen[..]
        };
        let (x, last) = solve_mrhs_bicgstab(op, rest, tol, max_iters);
        let mut worst = last.max_true_rel_res;
        let mut found: Vec<_> = cold.into_iter().zip(x).map(|(r, x)| (r, 0.0, x)).collect();
        if !last.converged && found.iter().any(|f| kept[f.0].is_some()) {
            measure(op, bs, &mut found);
            for (r, res, x) in &mut found {
                if let Some(better) = kept[*r].take().filter(|k| !(*res <= k.0)) {
                    *res = better.0;
                    *x = better.1;
                }
            }
            worst = found.iter().fold(0.0, |m, f| fmax_nan(m, f.1));
        }
        for (r, _, x) in found {
            xs[r] = x;
        }
        stats.outer_restarts += last.outer_restarts;
        stats.inner_matvecs += last.inner_matvecs;
        stats.max_true_rel_res = fmax_nan(stats.max_true_rel_res, worst);
    }
    stats.converged = stats.max_true_rel_res.is_finite() && stats.max_true_rel_res <= tol;
    (xs, FastStats { stats, fallback }, workers)
}

/// Set the residual of each `(column, residual, answer)`.
fn measure(op: &DiracOp, bs: &[Vec<Spinor>], found: &mut [(usize, f64, Vec<Spinor>)]) {
    super::solver::par_rhs(found.len(), found.iter_mut(), |(r, res, x)| *res = true_rel_residual(op, x, &bs[*r]));
}

/// The tolerance for the correction of an answer with the residual `worst`, so that the corrected one meets `tol`.
fn correction_tol(tol: f64, worst: f64) -> f64 {
    0.9 * tol / worst
}

/// Solve `D e = b - D x` for the columns `(column, residual, x)` that came close. Returns `x + e` where it is better.
fn correct(
    op: &DiracOp, bs: &[Vec<Spinor>], tol: f64, max_iters: usize, warm: Vec<(usize, f64, Vec<Spinor>)>, stats: &mut SolveStats,
) -> Vec<(usize, f64, Vec<Spinor>)> {
    let errors: Vec<Vec<Spinor>> = warm.iter().map(|&(r, _, ref x)| {
        let mut e = vec![Spinor::default(); op.lat.vol];
        op.apply_full(x, &mut e);
        for (e, b) in e.iter_mut().flatten().flatten().flatten().zip(bs[r].iter().flatten().flatten().flatten()) {
            *e = b - *e;
        }
        e
    }).collect();
    // One tolerance serves all: relative to `b`, the column furthest off needs the most.
    let worst = warm.iter().fold(0.0, |m: f64, w| m.max(w.1));
    let (es, more) = solve_mrhs_bicgstab(op, &errors, correction_tol(tol, worst), max_iters);
    stats.outer_restarts += more.outer_restarts;
    stats.inner_matvecs += more.inner_matvecs;
    let mut better: Vec<_> = warm.iter().zip(es).map(|(w, mut e)| {
        for (e, x) in e.iter_mut().flatten().flatten().flatten().zip(w.2.iter().flatten().flatten().flatten()) {
            *e += x;
        }
        (w.0, 0.0, e)
    }).collect();
    measure(op, bs, &mut better);
    better.into_iter().zip(warm).map(|(new, old)| if new.1 <= old.1 { new } else { old }).collect()
}

/// Duet's answers for finite, nonzero columns, and how many workers it used.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn duet(
    op: &DiracOp, columns: &[&[Spinor]], tol: f64, max_iters: usize, threads: usize, stats: &mut SolveStats,
) -> (Vec<Option<Vec<Spinor>>>, usize) {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let steps = max_iters.saturating_mul(2);
    // A failure inside leaves nothing behind but the panic message: its threads have ended, its memory is freed.
    let run = || super::duet::solve(op, columns, tol, steps, threads);
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(out) => {
            stats.outer_restarts += out.corrections;
            stats.inner_matvecs += out.steps;
            (out.x, out.workers)
        }
        Err(_) => (columns.iter().map(|_| None).collect(), 0),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn duet(
    _: &DiracOp, columns: &[&[Spinor]], _: f64, _: usize, _: usize, _: &mut SolveStats,
) -> (Vec<Option<Vec<Spinor>>>, usize) {
    (columns.iter().map(|_| None).collect(), 0)
}

#[cfg(test)]
pub(super) mod tests;
