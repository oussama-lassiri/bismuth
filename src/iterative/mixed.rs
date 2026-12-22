//! First steps in f32, solution and residual in f64: about half the memory traffic for the same checked accuracy.
use super::{bicgstab, cg, drive, each, Line, More, Precond, Report, Rows, Settings, System, CHUNK};
use std::cell::RefCell;

/// [`super::cg`] with `low`, the operator in f32, for the first steps. `d` is the inverse diagonal.
pub(crate) fn mixed_cg(n: usize, nrhs: usize, a: &Rows<f64>, low: &Rows<f32>, d: &[f64], b: &[f64], set: &Settings) -> (Vec<f64>, Report) {
    drive(n, nrhs, 1, a, b, set, &|sys, b, r, x, goal, budget| {
        let steps = first(sys, low, b, r, x, goal, budget, &|small, refresh, r, x, more| {
            cg::run(small, |v| v as f32, Precond::Diagonal(d), Some(refresh), r, x, goal, more)
        });
        steps + cg::run(sys, |v| v, Precond::Diagonal(d), None, r, x, goal, &|s, _| s < budget - steps)
    })
}

/// [`super::bicgstab`] with `low`, the operator in f32, for the first steps.
pub(crate) fn mixed_bicgstab(n: usize, nrhs: usize, a: &Rows<f64>, low: &Rows<f32>, b: &[f64], set: &Settings) -> (Vec<f64>, Report) {
    drive(n, nrhs, 1, a, b, set, &|sys, b, r, x, goal, budget| {
        let steps = first(sys, low, b, r, x, goal, budget, &|small, refresh, r, x, more| {
            bicgstab::run::<f32, false>(small, |v| v as f32, Some(refresh), r, x, goal, more)
        });
        steps + bicgstab::run::<f64, false>(sys, |v| v, None, r, x, goal, &|s, _| s < budget - steps)
    })
}

type Steps<'a> = dyn Fn(&System<f32>, &dyn Fn(&mut [f32], &mut [f32]), &mut [f32], &mut [f32], &More) -> usize + 'a;
/// Takes f32 steps for as long as they pay and leaves the solution and its true residual in `x` and `r`.
#[allow(clippy::too_many_arguments)]
fn first(sys: &System<f64>, low: &Rows<f32>, b: &[f64], r: &mut [f64], x: &mut [f64], goal: Line, budget: usize, run: &Steps) -> usize {
    let small = System { n: sys.n, k: sys.k, parts: 1, a: low, whole: false };
    let (mut r32, mut dx, sums) = (small.zeros(), small.zeros(), sys.sums());
    convert(r, &mut r32, |v, _| *v as f32);
    let start = sys.residual(x, b, r, &sums);
    // Systems that need over about 1000 steps are so ill-conditioned that f32 directions slow the convergence down.
    // From step 400 on, every vector must be on course to finish within 1000, or f64 takes over.
    let more = |steps: usize, now: &Line| steps < budget && (steps < 400 || (0..8).all(|j| {
        now[j] <= goal[j] || (start[j] / now[j]).ln() * 1000.0 >= (start[j] / goal[j]).ln() * steps as f64
    }));
    let state = RefCell::new((x, r));
    let refresh = |dx: &mut [f32], r32: &mut [f32]| {
        let (x, r) = &mut *state.borrow_mut();
        convert(dx, x, |d, x| x + f64::from(*d));
        dx.fill(0.0);
        sys.residual(x, b, r, &sums);
        convert(r, r32, |v, _| *v as f32);
    };
    let steps = run(&small, &refresh, &mut r32, &mut dx, &more);
    refresh(&mut dx, &mut r32);
    steps
}

fn convert<S: Sync, T: Copy + Send>(from: &[S], to: &mut [T], f: impl Fn(&S, T) -> T + Sync) {
    each(to.chunks_mut(CHUNK).zip(from.chunks(CHUNK)), |(to, from)| for (t, s) in to.iter_mut().zip(from) { *t = f(s, *t) });
}
