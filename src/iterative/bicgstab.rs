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

/// Solves the groups of [`drive`] one after the other, each with its own limit of steps.
fn solve(n: usize, nrhs: usize, parts: usize, a: &Rows<f64>, b: &[f64], set: &Settings, inner: &Inner) -> (Vec<f64>, Report) {
    if n == 0 || nrhs * parts <= 8 { return group(n, nrhs, parts, a, b, set, inner) }
    assert_eq!(Some(b.len()), (n * parts).checked_mul(nrhs), "bismuth::iterative: b must hold n * nrhs numbers");
    let mut all = (Vec::new(), Report { steps: 0, residuals: Vec::new(), converged: true });
    for b in b.chunks(n * 8) {
        let (x, report) = group(n, b.len() / (n * parts), parts, a, b, set, inner);
        all.0.extend(x);
        all.1.residuals.extend(report.residuals);
        (all.1.steps, all.1.converged) = (all.1.steps.max(report.steps), all.1.converged && report.converged);
    }
    all
}

/// [`drive`], and with the steps that are left once more on `A / s` for every column where that failed and the numbers in
/// `A b / |b|` are far from 1, about `s`: the method needs `|A r|^2`, which leaves the range of f64 long before `A r` does.
fn group(n: usize, nrhs: usize, parts: usize, a: &Rows<f64>, b: &[f64], set: &Settings, inner: &Inner) -> (Vec<f64>, Report) {
    let (mut x, mut report) = drive(n, nrhs, parts, a, b, set, inner);
    let (len, first) = (n * parts, report.steps);
    let failed: Vec<usize> = (0..nrhs).filter(|&l| n > 0 && first < set.max_steps && !(report.residuals[l] <= set.tol)).collect();
    if !failed.is_empty() {
        let sys = System { n, k: failed.len().next_power_of_two(), parts, a, whole: set.whole };
        let b: Vec<f64> = failed.iter().flat_map(|&l| &b[l * len..][..len]).copied().collect();
        let (mut unit, mut y, zero, w) = (sys.zeros(), sys.zeros(), sys.zeros(), sys.width());
        sys.interleave(&b, &b.chunks(len).map(scale_of).collect::<Vec<_>>(), &mut unit);
        sys.residual(&unit, &zero, &mut y, &sys.sums());
        let size: Line = from_fn(|j| scale_of(&y.chunks_exact(w).flat_map(|y| &y[j % w / parts * parts..][..parts]).copied().collect::<Vec<_>>()));
        let s = size.map(|s| if s > 0.0 { s } else { 1.0 });
        if s.iter().all(|s| (1e-120..=1e120).contains(s)) { return (x, report) }
        let scaled = |rows: Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
            a(rows, k, x, y);
            for y in y.chunks_exact_mut(w) { for (y, s) in y.iter_mut().zip(&s) { *y /= s } }
        };
        let (mut again, second) = drive(n, failed.len(), parts, &scaled, &b, &Settings { max_steps: set.max_steps - first, ..*set }, inner);
        for (l, x) in again.chunks_mut(len).enumerate() { x.iter_mut().for_each(|x| *x /= s[l * parts]) }
        let residuals = super::measure(n, failed.len(), parts, a, set.whole, &b, &again);
        for ((&l, again), now) in failed.iter().zip(again.chunks(len)).zip(residuals) {
            if now < report.residuals[l] || report.residuals[l].is_nan() { (report.residuals[l], _) = (now, x[l * len..][..len].copy_from_slice(again)) }
        }
        report.steps = first + second.steps;
    }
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
