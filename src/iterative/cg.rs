//! Conjugate gradients for symmetric or Hermitian positive definite operators, with an optional preconditioner.
use super::loops::{advance, descend, dot, shift};
use super::{drive, each, Line, More, Refresh, Report, Rows, Settings, System, CHUNK};
use core::array::from_fn;
type Z = [f64; 2];
/// Calls the loop compiled for vectors `$w` numbers wide, or for no diagonal if `$w` is 0.
macro_rules! by_width {
    ($w:expr, $f:ident $args:tt) => { by_width!(@ $w, $f, $args, 0 1 2 4) };
    (@ $w:expr, $f:ident, $args:tt, $($n:literal)*) => { match $w { $($n => $f::<T, _, $n> $args,)* _ => $f::<T, _, 8> $args } };
}

/// Approximate inverse of the operator, itself symmetric or Hermitian positive definite.
#[derive(Clone, Copy)]
pub enum Precond<'a, T> {
    None,
    /// One positive factor per row, usually the inverse diagonal (Jacobi).
    Diagonal(&'a [f64]),
    /// Any other, called like the operator: an incomplete factorization, a multigrid cycle and so on.
    Rows(&'a Rows<'a, T>),
    /// The same, but called once per step for all rows, on the calling thread. It may use all threads itself.
    Whole(&'a Rows<'a, T>),
}

/// Solves `A X = B` for `nrhs` columns of length `n`, stored one after the other in `b`.
/// On an operator that is not positive definite it stops early and reports the residuals it reached.
pub fn cg(n: usize, nrhs: usize, a: &Rows<f64>, m: Precond<f64>, b: &[f64], set: &Settings) -> (Vec<f64>, Report) {
    let _timer = crate::monitor::enter("iterative.cg");
    drive(n, nrhs, 1, a, b, set, &|sys, _, r, x, goal, steps| run(sys, |v| v, m, None, r, x, goal, &|s, _| s < steps))
}

/// [`cg`] for complex Hermitian operators; numbers are `[re, im]`.
pub fn zcg(n: usize, nrhs: usize, a: &Rows<Z>, m: Precond<Z>, b: &[Z], set: &Settings) -> (Vec<Z>, Report) {
    let _timer = crate::monitor::enter("iterative.zcg");
    let real = |f| move |rows, k, x: &[f64], y: &mut [f64]| {
        let f: &Rows<Z> = f;
        f(rows, k, x.as_chunks().0, y.as_chunks_mut().0)
    };
    let inverse; // lives as long as `m`
    let m = match m {
        Precond::None => Precond::None,
        Precond::Diagonal(d) => Precond::Diagonal(d),
        Precond::Rows(f) => { inverse = real(f); Precond::Rows(&inverse) }
        Precond::Whole(f) => { inverse = real(f); Precond::Whole(&inverse) }
    };
    let (x, report) = drive(n, nrhs, 2, &real(a), b.as_flattened(), set, &|sys, _, r, x, goal, steps| run(sys, |v| v, m, None, r, x, goal, &|s, _| s < steps));
    (x.as_chunks().0.to_vec(), report)
}

/// The method itself, on `T` = f64 or f32. With `refresh`, the residual is replaced by the true one whenever it has
/// dropped a thousandfold (tenfold with [`Precond::Whole`]); keeping the search direction across that preserves the speed of convergence.
#[allow(clippy::too_many_arguments)]
pub(super) fn run<T: Copy + Default + Into<f64> + Send + Sync>(
    sys: &System<T>, cast: impl Fn(f64) -> T + Copy + Sync, m: Precond<T>, refresh: Refresh<T>,
    r: &mut [T], x: &mut [T], goal: Line, more: &More,
) -> usize {
    let w = sys.width();
    let mut d = Vec::new();
    if let Precond::Diagonal(given) = m {
        assert_eq!(given.len(), sys.n, "bismuth::cg: one factor per row");
        d.extend_from_slice(given);
        d.resize(sys.n.next_multiple_of(8), 1.0); // for the padding
    }
    let width = if d.is_empty() { 0 } else { w };
    let from = |c: usize| d.get(c * CHUNK / w..).unwrap_or(&[]);
    let (mut p, mut q, mut z) = (sys.zeros(), sys.zeros(), Vec::new());
    if let Precond::Rows(_) | Precond::Whole(_) = m { z = sys.zeros() }
    let (norms, products) = (sys.sums(), sys.sums());
    let (mut alpha, mut old, mut top, mut dead, mut was) = ([0.0; 8], [0.0; 8], [0.0; 8], [false; 8], [false; 8]);
    let (mut steps, mut fresh) = (0, true);
    // Strong preconditioners take large steps, whose rounding errors show up sooner.
    let drop = if let Precond::Whole(_) = m { 1e-2 } else { 1e-6 };
    loop {
        // r -= alpha q, then |r|^2 and <r, M r>
        each(r.chunks_mut(CHUNK).zip(q.chunks(CHUNK)).enumerate(), |(c, (r, q))| {
            let (rr, rz) = by_width!(width, descend(cast, from(c), &alpha, q, r));
            *norms[c].lock().unwrap() = rr;
            *products[c].lock().unwrap() = rz;
        });
        let rr = sys.total(&norms);
        // Without another step there is no new direction, so nothing reads M r.
        let need = (0..8).any(|j| rr[j] > goal[j] && !dead[j]) && more(steps, &rr);
        if let (true, Precond::Rows(f) | Precond::Whole(f)) = (need, m) {
            let whole = sys.whole || matches!(m, Precond::Whole(_));
            sys.apply(f, whole, r, &mut z, |c, z| *products[c].lock().unwrap() = dot(z, &r[c * CHUNK..]))
        }
        let rz = sys.total(&products);
        let live: [bool; 8] = from_fn(|j| rr[j] > goal[j] && rz[j] > 0.0 && !dead[j]);
        let go = need && live.contains(&true); // after a skip, `rz` is not <r, M r>
        if fresh { top = rr }
        let due = !fresh && refresh.is_some() && (!go || (0..8).any(|j| live[j] && rr[j] < drop * top[j]));
        let beta: Line = from_fn(|j| if live[j] && was[j] { rz[j] / old[j] } else { 0.0 });
        // x += alpha p, then p = M r + beta p. A refresh changes r first, so p waits.
        let source: &[T] = if z.is_empty() { r } else { &z };
        each(x.chunks_mut(CHUNK).zip(p.chunks_mut(CHUNK)).zip(source.chunks(CHUNK)).enumerate(), |(c, ((x, p), r))| {
            if due { shift(cast, &alpha, p, x) } else { by_width!(width, advance(cast, from(c), &alpha, &beta, r, x, p)) }
        });
        alpha = [0.0; 8];
        fresh = due;
        if let (true, Some(refresh)) = (due, refresh) { refresh(x, r, &rr); continue }
        if !go { return steps }
        sys.apply(sys.a, sys.whole, &p, &mut q, |c, q| *products[c].lock().unwrap() = dot(q, &p[c * CHUNK..]));
        let pq = sys.total(&products);
        for j in 0..8 { dead[j] |= live[j] && !(pq[j] > 0.0 && pq[j].is_finite()) }
        alpha = from_fn(|j| if live[j] && !dead[j] { rz[j] / pq[j] } else { 0.0 });
        (old, was, steps) = (rz, live, steps + 1);
    }
}
