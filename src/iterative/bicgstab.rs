//! Stabilized biconjugate gradients (BiCGStab) for general square operators, real or complex.
//! For a right preconditioner `M`, pass the operator `A M` and multiply the returned vectors by `M`.
use super::factor::{only, over, ready, times, Factor};
use super::loops::{finish, half, measure, turn};
use super::{drive, each, on_course, scale_of, Inner, Line, More, Refresh, Report, Rows, Settings, System, CHUNK};
use core::{array::from_fn, cell::Cell, ops::Range};
type Z = [f64; 2];

/// Solves `A X = B` for `nrhs` columns of length `n`, stored one after the other in `b`.
/// The method can break down on difficult operators; the report then says that it did not converge.
pub fn bicgstab(n: usize, nrhs: usize, a: &Rows<f64>, b: &[f64], set: &Settings) -> (Vec<f64>, Report) {
    let _timer = crate::monitor::enter("iterative.bicgstab");
    solve(n, nrhs, 1, a, b, set, &|sys, _, r, x, goal, steps| run::<f64, false>(sys, |v| v, None, r, x, goal, &|s, _| s < steps))
}

/// [`bicgstab`] for complex operators; numbers are `[re, im]`.
pub fn zbicgstab(n: usize, nrhs: usize, a: &Rows<Z>, b: &[Z], set: &Settings) -> (Vec<Z>, Report) {
    promising(n, nrhs, a, b, set, (usize::MAX, 0))
}

/// [`drive`], and once more on `A / s` if that failed and the numbers in `A b / |b|` are far from 1, about `s`: the method
/// needs `|A r|^2`, which leaves the range of f64 long before `A r` does.
fn solve(n: usize, nrhs: usize, parts: usize, a: &Rows<f64>, b: &[f64], set: &Settings, inner: &Inner) -> (Vec<f64>, Report) {
    let first = drive(n, nrhs, parts, a, b, set, inner);
    if first.1.converged || n == 0 { return first }
    let sys = System { n, k: 1, parts, a, whole: set.whole };
    let (mut x, mut y, zero) = (sys.zeros(), sys.zeros(), sys.zeros());
    let worst = (0..nrhs).max_by(|&l, &m| first.1.residuals[l].total_cmp(&first.1.residuals[m])).unwrap_or(0);
    let column = &b[worst * n * parts..][..n * parts];
    sys.interleave(column, &[scale_of(column)], &mut x);
    sys.residual(&x, &zero, &mut y, &sys.sums());
    let s = scale_of(&y);
    if !(s > 0.0) || (1e-120..=1e120).contains(&s) { return first }
    let scaled = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| { a(rows, k, x, y); y.iter_mut().for_each(|y| *y /= s) };
    let (mut x, mut report) = drive(n, nrhs, parts, &scaled, b, set, inner);
    x.iter_mut().for_each(|x| *x /= s);
    report.residuals = super::measure(n, nrhs, parts, a, set.whole, b, &x);
    report.converged = report.residuals.iter().all(|&r| r <= set.tol);
    (x, report)
}

/// The same, but from step `limit.0` on every vector must be on course to finish within `limit.1` steps, or it gives up.
pub(crate) fn promising(n: usize, nrhs: usize, a: &Rows<Z>, b: &[Z], set: &Settings, limit: (usize, usize)) -> (Vec<Z>, Report) {
    let _timer = crate::monitor::enter("iterative.zbicgstab");
    let real = |rows, k, x: &[f64], y: &mut [f64]| a(rows, k, x.as_chunks().0, y.as_chunks_mut().0);
    let (start, slow) = (Cell::new([0.0; 8]), Cell::new(false));
    let (x, report) = solve(n, nrhs, 2, &real, b.as_flattened(), set, &|sys, _, r, x, goal, budget| {
        let more = |steps: usize, now: &Line| {
            if steps == 0 { start.set(*now) }
            if steps >= limit.0 && !on_course(limit.1, steps, &start.get(), now, &goal) { slow.set(true) }
            steps < budget && !slow.get()
        };
        run::<f64, true>(sys, |v| v, None, r, x, goal, &more)
    });
    (x.as_chunks().0.to_vec(), report)
}

/// The method itself, on `T` = f64 or f32. For `refresh` see [`super::cg::run`]; here it is due after every tenfold
/// drop of the residual, because this method is more sensitive to rounding.
#[allow(clippy::too_many_arguments)]
pub(super) fn run<T: Copy + Default + Into<f64> + Send + Sync, const C: bool>(
    sys: &System<T>, cast: impl Fn(f64) -> T + Copy + Sync, refresh: Refresh<T>,
    r: &mut [T], x: &mut [T], goal: Line, more: &More,
) -> usize {
    let (shadow, mut p, mut v, mut t) = (r.to_vec(), r.to_vec(), sys.zeros(), sys.zeros());
    let sums: [_; 3] = from_fn(|_| sys.sums());
    let put = |c: usize, (s, square): (Factor, Line)| for (sums, s) in sums.iter().zip([s.0, s.1, square]) { *sums[c].lock().unwrap() = s };
    let get = || ((sys.total(&sums[0]), sys.total(&sums[1])), sys.total(&sums[2]));
    // <shadow, r> and |r|^2
    let start = |r: &[T]| {
        each(r.chunks(CHUNK).enumerate(), |(c, r)| put(c, measure::<T, C>(&shadow[c * CHUNK..], r, r)));
        get()
    };
    let (mut rho, mut rr) = start(r);
    let mut top = rr;
    let (mut on, mut steps): ([bool; 8], usize) = (from_fn(|j| rr[j] > goal[j]), 0);
    while on.contains(&true) && more(steps, &rr) {
        sys.apply(sys.a, sys.whole, &p, &mut v, |c, v| put(c, measure::<T, C>(&shadow[c * CHUNK..], v, v)));
        let alpha = only(over(rho, get().0), &mut on);
        let al = ready(alpha);
        each(r.chunks_mut(CHUNK).zip(v.chunks(CHUNK)), |(r, v)| half::<T, _, C>(cast, &al, v, r));
        sys.apply(sys.a, sys.whole, r, &mut t, |c, t| put(c, measure::<T, C>(t, &r[c * CHUNK..], t)));
        let (ts, tt) = get();
        // t = 0 means r = 0: the first half step already solved the system.
        let omega: Factor = (from_fn(|j| if on[j] && tt[j] > 0.0 { ts.0[j] / tt[j] } else { 0.0 }),
                             from_fn(|j| if on[j] && tt[j] > 0.0 { ts.1[j] / tt[j] } else { 0.0 }));
        let om = ready(omega);
        each(x.chunks_mut(CHUNK).zip(r.chunks_mut(CHUNK)).enumerate(), |(c, (x, r))| {
            let at = c * CHUNK;
            put(c, finish::<T, _, C>(cast, &al, &om, [&p[at..], &t[at..], &shadow[at..]], x, r));
        });
        let mut next;
        (next, rr) = get();
        if let Some(refresh) = refresh.filter(|_| (0..8).any(|j| on[j] && rr[j] < goal[j].max(1e-2 * top[j]))) {
            refresh(x, r, &rr);
            (next, rr) = start(r);
            top = rr;
        }
        for j in 0..8 { on[j] &= rr[j] > goal[j] }
        let be = ready(only(times(over(next, rho), over(alpha, omega)), &mut on));
        each(p.chunks_mut(CHUNK).enumerate(), |(c, p)| turn::<T, _, C>(cast, &be, &om, &r[c * CHUNK..], &v[c * CHUNK..], p));
        (rho, steps) = (next, steps + 1);
    }
    steps
}
