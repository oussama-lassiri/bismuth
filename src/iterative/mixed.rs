//! Steps in f32 or f64 on a system whose solution and residual are kept in f64. In f32 they move half the data for the
//! same checked accuracy, and a phase that makes too little progress can hand over to another method.
use super::{bicgstab, cg, each, loops::dot, on_course, Line, More, Precond, Refresh, Rows, System, CHUNK};
use core::array::from_fn;
use std::cell::{Cell, RefCell};

/// One way to take steps, on the operator `op` in the precision `T`.
#[derive(Clone, Copy)]
pub(crate) struct Phase<'a, T> {
    pub op: &'a Rows<'a, T>,
    /// See [`super::Settings::whole`].
    pub whole: bool,
    /// Conjugate gradients with this preconditioner, or BiCGStab for None.
    pub cg: Option<Precond<'a, T>>,
    /// If `op` is `A M`, multiplies `k` vectors by `M` in place.
    pub back: &'a (dyn Fn(usize, &mut [T]) + 'a),
    /// From step `.0` on, every vector must be on course to finish within `.1` steps, or the phase ends.
    pub limit: (usize, usize),
}

impl<T: Copy + Default + Into<f64> + Send + Sync> Phase<'_, T> {
    /// Improves `x` until `|r|^2 <= goal`, for at most `budget` steps. `r` must hold `b - A x` on entry. Leaves the true
    /// residual in `r` and returns the steps taken and `|r|^2`. Sets `rough` and ends when rounding undoes more than half
    /// of the progress. Vectors whose residual has become ten times larger go back to where they started.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, sys: &System<f64>, cast: impl Fn(f64) -> T + Copy + Sync, b: &[f64], r: &mut [f64], x: &mut [f64],
               goal: Line, budget: usize, rough: &Cell<bool>) -> (usize, Line) {
        let own = System { n: sys.n, k: sys.k, parts: sys.parts, a: self.op, whole: self.whole };
        let (mut small, mut dx, sums) = (own.zeros(), own.zeros(), sys.sums());
        each(r.chunks(CHUNK).zip(&sums), |(r, sum)| *sum.lock().unwrap() = dot(r, r));
        let (first, start) = (x.to_vec(), sys.total(&sums));
        convert(r, &mut small, |v, _| cast(*v));
        let lost = Cell::new(false);
        let more = |steps: usize, now: &Line| steps < budget && !lost.get() && (steps < self.limit.0 || on_course(self.limit.1, steps, &start, now, &goal));
        let state = RefCell::new((x, r, start));
        let refresh = |dx: &mut [T], small: &mut [T], claim: &Line| {
            let (x, r, now) = &mut *state.borrow_mut();
            (self.back)(sys.k, &mut dx[..sys.n * sys.width()]);
            convert(dx, x, |d, x| x + (*d).into());
            dx.fill(T::default());
            let before = core::mem::replace(now, sys.residual(x, b, r, &sums));
            if (0..8).any(|j| now[j] > goal[j] && claim[j] < 0.1 * before[j] && now[j] * now[j] > before[j] * claim[j]) {
                lost.set(true);
                rough.set(true);
            }
            convert(r, small, |v, _| cast(*v));
        };
        // Recurrences entirely in f64 stay accurate without refreshing; `whole` operators contain an f32 part.
        let often: Refresh<T> = if size_of::<T>() < 8 || self.whole { Some(&refresh) } else { None };
        let more: &More = &more;
        let steps = match self.cg {
            Some(m) => cg::run(&own, cast, m, often, &mut small, &mut dx, goal, more),
            None => bicgstab::run::<T, false>(&own, cast, often, &mut small, &mut dx, goal, more),
        };
        // Without a correction, `x`, `r` and `|r|^2` are already what a refresh would give.
        if dx.iter().any(|&d| d.into() != 0.0) { refresh(&mut dx, &mut small, &[f64::INFINITY; 8]) }
        let (x, r, mut now) = state.into_inner();
        let worse: [bool; 8] = from_fn(|j| start[j].is_finite() && !(now[j] <= goal[j].max(100.0 * start[j])));
        if worse.contains(&true) {
            rough.set(true);
            each(x.chunks_mut(CHUNK).zip(first.chunks(CHUNK)), |(x, first)| for (e, x) in x.iter_mut().enumerate() { if worse[e % 8] { *x = first[e] } });
            now = sys.residual(x, b, r, &sums);
        }
        (steps, now)
    }
}

fn convert<S: Sync, T: Copy + Send>(from: &[S], to: &mut [T], f: impl Fn(&S, T) -> T + Sync) {
    each(to.chunks_mut(CHUNK).zip(from.chunks(CHUNK)), |(to, from)| for (t, s) in to.iter_mut().zip(from) { *t = f(s, *t) });
}
