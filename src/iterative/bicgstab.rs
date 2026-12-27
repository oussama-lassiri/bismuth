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
    solve(n, nrhs, 1, a, b, set, &|sys, _, r, x, goal, steps| run::<f64, false>(sys, |v| v, None, r, x, goal, &|s, _| s < steps), &|| ())
}

/// [`bicgstab`] for complex operators; numbers are `[re, im]`.
pub fn zbicgstab(n: usize, nrhs: usize, a: &Rows<Z>, b: &[Z], set: &Settings) -> (Vec<Z>, Report) {
    promising(n, nrhs, a, b, set, (usize::MAX, 0))
}

/// Solves the groups of [`drive`] one after the other, each with its own limit of steps. `fresh` is called whenever `inner`
/// is about to begin with other right-hand sides or on another scale.
#[allow(clippy::too_many_arguments)]
fn solve(n: usize, nrhs: usize, parts: usize, a: &Rows<f64>, b: &[f64], set: &Settings, inner: &Inner, fresh: &dyn Fn()) -> (Vec<f64>, Report) {
    if n == 0 || nrhs * parts <= 8 { return group(n, nrhs, parts, a, b, set, inner, fresh) }
    assert_eq!(Some(b.len()), (n * parts).checked_mul(nrhs), "bismuth::iterative: b must hold n * nrhs numbers");
    let mut all = (Vec::new(), Report { steps: 0, residuals: Vec::new(), converged: true });
    for b in b.chunks(n * 8) {
        let (x, report) = group(n, b.len() / (n * parts), parts, a, b, set, inner, fresh);
        all.0.extend(x);
        all.1.residuals.extend(report.residuals);
        (all.1.steps, all.1.converged) = (all.1.steps.max(report.steps), all.1.converged && report.converged);
    }
    all
}

/// [`drive`], and with the steps that are left once more on `A / s` for every column where that failed and the numbers in
/// `A b / |b|` are far from 1, about `s`: the method needs `|A r|^2`, which leaves the range of f64 long before `A r` does.
#[allow(clippy::too_many_arguments)]
fn group(n: usize, nrhs: usize, parts: usize, a: &Rows<f64>, b: &[f64], set: &Settings, inner: &Inner, fresh: &dyn Fn()) -> (Vec<f64>, Report) {
    fresh();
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
        fresh();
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
    }, &|| slow.set(false)); // not at every start: `drive` starts again after a stop, which then has to stand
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
        let solved: [bool; 8] = from_fn(|j| tt[j] == 0.0 && ts.0[j] == 0.0 && ts.1[j] == 0.0);
        let part = |ts: Line| from_fn(|j| if solved[j] { 0.0 } else { ts[j] / tt[j] });
        let omega = only((part(ts.0), part(ts.1)), &mut on);
        for j in 0..8 { on[j] &= tt[j] < f64::INFINITY }
        let (mut whole, omega) = (only(alpha, &mut on), only(omega, &mut on));
        // Where |t|^2 has left the range, the vector stops and gives its first half step back: on another scale the method is
        // much faster than half steps alone. Without any steps left for that, half a step is better than none.
        if whole != alpha && !more(steps + 1, &[0.0; 8]) { whole = alpha }
        if whole != alpha {
            let undo = ready((from_fn(|j| whole.0[j] - alpha.0[j]), from_fn(|j| whole.1[j] - alpha.1[j])));
            each(r.chunks_mut(CHUNK).zip(v.chunks(CHUNK)), |(r, v)| half::<T, _, C>(cast, &undo, v, r));
        }
        let (alpha, al, om) = (whole, ready(whole), ready(omega));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// `<b, A b>` is so small that the first half step reaches 1e155, where neither `|t|^2` nor `<t, r>` can be computed. The
    /// entries of the matrix are near 1, so nothing calls for a second attempt that would hide it.
    #[test]
    fn a_step_that_cannot_be_measured_leaves_numbers() {
        let a = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| for (y, i) in y.chunks_exact_mut(k).zip(rows) {
            for (l, y) in y.iter_mut().enumerate() { *y = [1e-155, -1.0][i] * x[l] + x[k + l] }
        };
        let (x, report) = bicgstab(2, 1, &a, &[1.0, 0.0], &Settings::default());
        assert!(x.iter().all(|x| x.is_finite()) && report.residuals[0] <= 1.0 && !report.converged, "{x:?} {report:?}");
    }

    #[test]
    fn half_of_the_last_step_is_kept() {
        let a = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| for (y, i) in y.chunks_exact_mut(k).zip(rows) {
            for (y, x) in y.iter_mut().zip(&x[i * k..]) { *y = 1e160 * (1.0 + i as f64) * x }
        };
        let (x, report) = bicgstab(9, 1, &a, &[1.0; 9], &Settings { max_steps: 1, ..Settings::default() });
        assert!(x.iter().all(|x| x.is_finite()) && report.residuals[0] < 1.0 && !report.converged, "{x:?} {report:?}");
    }

    /// Where `|A r|^2` leaves the range, the first attempt has to end at once instead of using up the steps of the second.
    #[test]
    fn systems_out_of_range_need_no_more_steps() {
        let steps = |unit: f64| {
            let a = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| for (y, i) in y.chunks_exact_mut(k).zip(rows) {
                for (y, x) in y.iter_mut().zip(&x[i * k..]) { *y = unit * (1.0 + i as f64 / 100.0) * x }
            };
            let b: Vec<f64> = (0..100).map(|i| (i * 37 % 101) as f64 / 50.0 - 1.0).collect();
            let report = bicgstab(100, 1, &a, &b, &Settings::default()).1;
            assert!(report.converged, "{unit:e}: {report:?}");
            report.steps
        };
        for unit in [1e-250, 1e-170, 1e170, 1e250] { assert!(steps(unit) <= steps(1.0) + 2, "{unit:e}: {} instead of {}", steps(unit), steps(1.0)) }
    }

    /// The first four vectors are not on course and give up. That is no reason not to begin with the others.
    #[test]
    fn a_group_that_gives_up_does_not_stop_the_next() {
        let n = 900;
        let wave = |k: usize| (0..n).map(move |i| [(core::f64::consts::PI * (k * (i + 1)) as f64 / (n + 1) as f64).sin(), 0.0]);
        let a = |rows: core::ops::Range<usize>, k: usize, x: &[Z], y: &mut [Z]| for (y, i) in y.chunks_exact_mut(k).zip(rows) {
            for (l, y) in y.iter_mut().enumerate() {
                let at = |i: usize, c: usize| x.get(i * k + l).map_or(0.0, |x| x[c]);
                *y = [0, 1].map(|c| 2.0 * at(i, c) - at(i + 1, c) - if i > 0 { at(i - 1, c) } else { 0.0 });
            }
        };
        let mut random = crate::dirac::gauge::Rng(3);
        let mut b: Vec<Z> = (0..4 * n).map(|_| [random.sym(), random.sym()]).collect();
        for l in 0..4 { b.extend(wave(3 + l)) }
        let (_, report) = promising(n, 8, &a, &b, &Settings { max_steps: 5000, ..Settings::default() }, (20, 60));
        assert!(report.residuals[..4].iter().all(|&r| r > 1e-10) && report.residuals[4..].iter().all(|&r| r <= 1e-10), "{report:?}");
        assert!(report.steps < 100, "{report:?}");
    }
}
