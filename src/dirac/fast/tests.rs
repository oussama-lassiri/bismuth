use super::*;
use crate::dirac::gauge::Rng;
use crate::dirac::{BoundaryCond, GaugeField, Lattice};
use std::sync::{Mutex, MutexGuard};

const TOL: f64 = 1e-10;
use BoundaryCond::{AntiPeriodic, Open};

/// One solve at a time: a second one would be given a single worker.
pub(in crate::dirac) fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|broken| broken.into_inner())
}

/// Whether Duet runs here. Without it, every column takes the fallback.
fn duet_runs() -> bool {
    cfg!(all(target_arch = "x86_64", target_os = "linux")) && crate::avx2_fma()
}

/// The cores that the workers can fill.
fn cores() -> usize {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    return super::super::duet::cores();
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    1
}

/// The columns that are expected to fall back where Duet runs, all `n` elsewhere.
fn expect(fallback: usize, n: usize) -> usize {
    if duet_runs() { fallback } else { n }
}

fn operator(dims: [usize; 4], m0: f64, bc: BoundaryCond) -> DiracOp {
    DiracOp::new_with_bc(&GaugeField::thermalized(Lattice::new(dims), 5.8, 4, 11), m0, 1.769, bc)
}

/// Point sources and fields over the whole volume in turn.
fn inputs(op: &DiracOp, count: usize) -> Vec<Vec<Spinor>> {
    let mut rng = Rng(5);
    (0..count).map(|j| {
        let mut b = vec![Spinor::default(); op.lat.vol];
        if j % 2 == 0 {
            b[(7 * j + 3) % op.lat.vol][j % 4][j % 3] = [1.0, -0.5];
        } else {
            b.iter_mut().flatten().flatten().for_each(|c| *c = [rng.sym(), rng.sym()]);
        }
        b
    }).collect()
}

fn scaled(b: &[Spinor], factor: f64) -> Vec<Spinor> {
    let mut b = b.to_vec();
    b.iter_mut().flatten().flatten().flatten().for_each(|v| *v *= factor);
    b
}

/// Largest difference of any component, relative to the largest component of `want`.
fn apart(x: &[Spinor], want: &[Spinor]) -> f64 {
    let pairs = x.iter().flatten().flatten().flatten().zip(want.iter().flatten().flatten().flatten());
    let (diff, size) = pairs.fold((0.0f64, 0.0f64), |(d, s), (x, w)| (d.max((x - w).abs()), s.max(w.abs())));
    if size == 0.0 { diff } else { diff / size }
}

fn check(op: &DiracOp, x: &[Vec<Spinor>], b: &[Vec<Spinor>], info: &FastStats, tol: f64) {
    let worst = x.iter().zip(b).fold(0.0, |m, (x, b)| fmax_nan(m, true_rel_residual(op, x, b)));
    assert!(info.stats.converged && info.stats.max_true_rel_res <= tol, "{:?}", info);
    assert_eq!(worst, info.stats.max_true_rel_res);
}

#[test]
fn agrees_with_the_present_solver() {
    let _serial = serial();
    for &(dims, m0, bc, count) in &[
        ([8, 4, 4, 4], 0.15, AntiPeriodic, 1),
        ([8, 8, 4, 8], -0.232, AntiPeriodic, 3),
        ([8, 4, 6, 4], -0.33, Open, 8),
        ([16, 4, 4, 4], -0.232, Open, 9),
        ([10, 4, 4, 6], -0.33, AntiPeriodic, 17),
    ] {
        let op = operator(dims, m0, bc);
        let b = inputs(&op, count);
        let (x, info) = solve_mrhs_fast(&op, &b, TOL, 2000);
        check(&op, &x, &b, &info, TOL);
        assert_eq!(info.fallback, expect(0, count), "{:?} {}: {:?}", dims, m0, info);
        let (want, reference) = solve_mrhs_bicgstab(&op, &b, TOL, 2000);
        assert!(reference.converged);
        for (x, want) in x.iter().zip(&want) {
            assert!(apart(x, want) < 1e-7, "{:?} {}: {}", dims, m0, apart(x, want));
        }
    }
}

#[test]
fn zero_huge_tiny_and_broken_columns_do_not_spoil_the_others() {
    let _serial = serial();
    let op = operator([8, 4, 4, 4], -0.232, AntiPeriodic);
    let plain = inputs(&op, 9);
    let (want, _) = solve_mrhs_fast(&op, &plain, TOL, 2000);
    let factors = [1.0, 0.0, 2f64.powi(1000), 2f64.powi(-1000), 2f64.powi(-40), 2f64.powi(600), 1.0, 1.0, 0.0];
    let b: Vec<_> = plain.iter().zip(&factors).map(|(b, &f)| scaled(b, f)).collect();
    let (x, info) = solve_mrhs_fast(&op, &b, TOL, 2000);
    check(&op, &x, &b, &info, TOL);
    // The two zero columns are answered without a solver.
    assert_eq!(info.fallback, expect(0, 7), "{:?}", info);
    for ((x, want), &f) in x.iter().zip(&want).zip(&factors) {
        if f == 0.0 {
            assert!(x.iter().flatten().flatten().flatten().all(|&v| v == 0.0));
        } else {
            assert!(apart(&scaled(x, 1.0 / f), want) < 1e-7, "factor {:e}", f);
        }
    }
    // NaN and Inf go to the present solver, which returns zero for them and solves the rest.
    for &bad in &[f64::NAN, f64::INFINITY] {
        let mut b = inputs(&op, 3);
        b[1][7][1][2][0] = bad;
        let (x, info) = solve_mrhs_fast(&op, &b, TOL, 2000);
        assert!(!info.stats.converged && info.stats.max_true_rel_res.is_nan());
        assert_eq!(info.fallback, expect(1, 3));
        assert!(x[1].iter().flatten().flatten().flatten().all(|&v| v == 0.0));
        for r in [0, 2].iter().cloned() {
            assert!(true_rel_residual(&op, &x[r], &b[r]) <= TOL);
        }
    }
}

/// Duet's answer divided back to subnormal numbers has lost digits. It must be measured as returned.
#[test]
fn subnormal_columns_are_not_reported_better_than_they_are() {
    let _serial = serial();
    let op = operator([8, 4, 4, 4], -0.232, AntiPeriodic);
    for &k in &[-1060, -1070] {
        let tiny = 2f64.powi(k / 2) * 2f64.powi(k - k / 2);
        let b = vec![scaled(&inputs(&op, 2)[1], tiny)];
        let (x, info) = solve_mrhs_fast(&op, &b, TOL, 2000);
        let (_, reference) = solve_mrhs_bicgstab(&op, &b, TOL, 2000);
        assert_eq!(info.stats.converged, reference.converged);
        assert!(!info.stats.converged && true_rel_residual(&op, &x[0], &b[0]) <= info.stats.max_true_rel_res);
        assert_eq!(info.fallback, 1);
    }
}

/// Masses where Duet alone fails: what the present solver solves stays solved, what it cannot is not claimed.
#[test]
fn light_quarks_fall_back() {
    let _serial = serial();
    for &(dims, beta, c_sw, m0, solvable) in &[
        ([8, 4, 4, 4], 5.5, 1.769, -0.45, true),
        ([8, 8, 8, 8], 5.5, 1.769, -0.6, true),
        ([8, 4, 4, 4], 5.8, 1.0, -0.75, true),
        ([8, 4, 4, 4], 5.5, 1.769, -0.6, false),
    ] {
        let op = DiracOp::new(&GaugeField::thermalized(Lattice::new(dims), beta, 4, 11), m0, c_sw);
        let b = inputs(&op, 3);
        let (_, reference) = solve_mrhs_bicgstab(&op, &b, TOL, 20_000);
        assert_eq!(reference.converged, solvable, "{}: {:?}", m0, reference);
        let (x, info) = solve_mrhs_fast(&op, &b, TOL, 20_000);
        assert_eq!(info.fallback, 3, "{}: {:?}", m0, info);
        assert_eq!(info.stats.converged, solvable, "{}: {:?}", m0, info);
        if solvable {
            check(&op, &x, &b, &info, TOL);
        }
    }
}

/// The usual step size would need thousands of steps here, a smaller one does not.
#[test]
fn a_smaller_step_size_is_tried_before_the_fallback() {
    let _serial = serial();
    let gauge = GaugeField::thermalized(Lattice::new([8; 4]), 6.0, 10, 11);
    let op = DiracOp::new(&gauge, -0.36, 1.769);
    let b = inputs(&op, 2);
    let (x, info) = solve_mrhs_fast(&op, &b, TOL, 4000);
    check(&op, &x, &b, &info, TOL);
    assert_eq!(info.fallback, expect(0, 2), "{:?}", info);
}

/// Too few steps for Duet to finish, and too few for BiCGStab from zero: only the two together make it.
#[test]
fn a_close_answer_is_corrected_instead_of_thrown_away() {
    let _serial = serial();
    let op = operator([8, 8, 4, 8], -0.232, AntiPeriodic);
    let b = inputs(&op, 2);
    let (_, reference) = solve_mrhs_bicgstab(&op, &b, TOL, 40);
    assert!(!reference.converged);
    let (x, info) = solve_mrhs_fast(&op, &b, TOL, 40);
    assert_eq!(info.fallback, 2, "{:?}", info);
    if duet_runs() {
        check(&op, &x, &b, &info, TOL);
        assert!(info.stats.max_true_rel_res > 1e-3 * TOL, "the correction went further than needed: {:?}", info);
    }
}

/// The free field with a source at the origin.
fn free(m0: f64) -> (DiracOp, Vec<Spinor>) {
    let op = DiracOp::new(&GaugeField::unit(Lattice::new([8, 2, 2, 2])), m0, 0.0);
    let mut b = vec![Spinor::default(); op.lat.vol];
    b[0][0][0][0] = 1.0;
    (op, b)
}

/// Eighteen applications are too few for Duet, and nine for its correction and for BiCGStab. Duet and its correction come closest.
#[test]
fn a_failed_solve_returns_the_best_answer_of_all() {
    let _serial = serial();
    let (op, b) = free(1.0);
    let (x, info) = solve_mrhs_fast(&op, &[b.clone()], 1e-12, 9);
    assert!(!info.stats.converged && info.stats.max_true_rel_res == true_rel_residual(&op, &x[0], &b));
    let (_, reference) = solve_mrhs_bicgstab(&op, &[b], 1e-12, 9);
    assert!(info.stats.max_true_rel_res <= if duet_runs() { 1e-10 } else { reference.max_true_rel_res }, "{:?}", info);
}

/// A tolerance out of reach must not make Duet stop early: the logarithm of what is left is finite.
#[test]
fn a_tiny_tolerance_does_not_shorten_the_corrections() {
    let _serial = serial();
    let (op, b) = free(1.0);
    let (_, info) = solve_mrhs_fast(&op, &[b.clone()], 1e-320, 20);
    let (_, reference) = solve_mrhs_bicgstab(&op, &[b], 1e-320, 20);
    let bound = if duet_runs() { 1e-15 } else { reference.max_true_rel_res };
    assert!(!info.stats.converged && info.stats.max_true_rel_res <= bound, "{:?}", info);
    // Nor may it try once more when no pace would be enough.
    assert!(!duet_runs() || info.stats.inner_matvecs <= 90, "{:?}", info);
}

/// What the correction leaves of the residual is just below the tolerance, however far off the answer was.
#[test]
fn a_correction_asks_for_no_more_than_it_needs() {
    for &worst in &[1e-3, 3e-9] {
        assert!((0.5 * TOL..=TOL).contains(&(worst * correction_tol(TOL, worst))));
    }
}

/// One column that converges slowly, on which the group as a whole fails, must not cost the other its answer.
#[test]
fn a_hard_column_does_not_spoil_an_easy_one() {
    let _serial = serial();
    let lat = Lattice::new([8, 2, 2, 2]);
    let mut gauge = GaugeField::unit(lat.clone());
    for site in (0..lat.vol).filter(|&i| lat.t_of(i) == 7) {
        (0..2).for_each(|c| gauge.links[4 * site][c][c][0] = -1.0);
    }
    let mut b = vec![vec![Spinor::default(); lat.vol]; 2];
    for (i, &lex) in lat.lex_of_eo[..lat.half].iter().enumerate() {
        b[0][i][0][0][0] = if lex >= 8 { 0.0 } else if lex % 2 == 0 { 1.0 } else { -1.0 };
        b[1][i][0][0][0] = 1.0;
    }
    // With the second mass and a limit of 4 the group diverges and has one application left for a second attempt.
    for &m0 in &[0.15, -0.01] {
        let op = DiracOp::new(&gauge, m0, 0.0);
        let (_, short) = solve_mrhs_fast(&op, &b, TOL, 4);
        let (x, info) = solve_mrhs_fast(&op, &b, TOL, 6); // what is left for the correction
        if duet_runs() {
            assert!(short.stats.max_true_rel_res < 1e-6, "{:?}", short);
            check(&op, &x, &b, &info, TOL);
        }
    }
}

/// Rounding this close to zero makes the correction of Duet's answer worse than the answer itself.
#[test]
fn a_correction_that_makes_an_answer_worse_is_dropped() {
    let _serial = serial();
    let (op, mut b) = free(-0.01);
    b[0][0][0][0] = f64::from_bits(4000);
    let (x, info) = solve_mrhs_fast(&op, &[b.clone()], 1e-14, 128);
    assert_eq!(info.stats.max_true_rel_res, true_rel_residual(&op, &x[0], &b));
    if duet_runs() {
        assert!(info.stats.max_true_rel_res < 0.0036, "{:?}", info);
    }
}

#[test]
fn what_duet_does_not_take_goes_to_the_present_solver_unchanged() {
    let _serial = serial();
    // Fewer than 8 time slices, a tolerance of zero and no steps at all.
    for &(dims, tol, max_iters) in &[([4, 4, 4, 4], TOL, 2000), ([8, 4, 4, 4], 0.0, 100), ([8, 4, 4, 4], TOL, 0)] {
        let op = operator(dims, -0.232, AntiPeriodic);
        for &count in &[1, 9] {
            let b = inputs(&op, count);
            let (x, info) = solve_mrhs_fast(&op, &b, tol, max_iters);
            let (want, reference) = solve_mrhs_bicgstab(&op, &b, tol, max_iters);
            assert!(x == want && info.fallback == count, "{:?}", info);
            assert_eq!(info.stats.converged, reference.converged);
            assert_eq!(info.stats.max_true_rel_res, reference.max_true_rel_res);
        }
    }
    let op = operator([8, 4, 4, 4], -0.232, AntiPeriodic);
    let (x, info) = solve_mrhs_fast(&op, &[], TOL, 100);
    assert!(x.is_empty() && info.stats.converged && info.fallback == 0);
    // Sites numbered twice: Duet's threads would write the same places.
    let mut twice = operator([8, 4, 4, 4], -0.232, AntiPeriodic);
    twice.lat.eo_of_lex[1] = twice.lat.eo_of_lex[0];
    let b = inputs(&twice, 2);
    let (x, info) = solve_mrhs_fast(&twice, &b, TOL, 2000);
    check(&twice, &x, &b, &info, TOL);
    assert_eq!(info.fallback, 2);
}

/// Duet reconstructs the odd half with its copy of the inverse clover term, so a wrong inverse does not show in its
/// own residual. The operator, which uses the clover term itself, does show it.
#[test]
fn an_answer_that_only_duet_believes_is_refused() {
    let _serial = serial();
    let mut op = operator([8, 4, 4, 4], -0.232, AntiPeriodic);
    op.clover_inv_f64[op.lat.half + 5].d[0][0] *= 1.001;
    let b = inputs(&op, 2);
    let (x, info) = solve_mrhs_fast(&op, &b, TOL, 200);
    assert!(!info.stats.converged && info.fallback == 2, "{:?}", info);
    let worst = x.iter().zip(&b).fold(0.0, |m, (x, b)| fmax_nan(m, true_rel_residual(&op, x, b)));
    assert!(worst > TOL && worst == info.stats.max_true_rel_res);
}

#[test]
fn any_number_of_workers_gives_the_same_bits() {
    let _serial = serial();
    let op = operator([8, 8, 4, 8], -0.232, AntiPeriodic);
    let b = inputs(&op, 9);
    let (one, info, workers) = solve_within(&op, &b, TOL, 2000, 1);
    assert_eq!(workers, if duet_runs() { 1 } else { 0 });
    check(&op, &one, &b, &info, TOL);
    let limit = crate::pool::threads().min(4);
    let (four, info, workers) = solve_within(&op, &b, TOL, 2000, limit);
    // The lattice splits over 1, 2 and 4 workers, but not over 3.
    let usable = limit.min(cores());
    assert_eq!(workers, if !duet_runs() { 0 } else if usable == 3 { 2 } else { usable });
    check(&op, &four, &b, &info, TOL);
    assert!(one == four);
}

#[test]
fn callers_at_the_same_time_are_all_answered() {
    let _serial = serial();
    let op = operator([8, 4, 4, 4], -0.232, AntiPeriodic);
    let b = inputs(&op, 3);
    let (want, _) = solve_mrhs_fast(&op, &b, TOL, 2000);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                let (x, info) = solve_mrhs_fast(&op, &b, TOL, 2000);
                assert!(x == want && info.fallback == expect(0, 3), "{:?}", info);
            });
        }
    });
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn a_panic_in_a_worker_ends_in_the_fallback() {
    let _serial = serial();
    let op = operator([8, 4, 4, 4], -0.232, AntiPeriodic);
    let b = inputs(&op, 3);
    super::super::duet::FAIL_NEXT.with(|fail| fail.set(true));
    let (x, info) = solve_mrhs_fast(&op, &b, TOL, 2000);
    super::super::duet::FAIL_NEXT.with(|fail| fail.set(false));
    check(&op, &x, &b, &info, TOL);
    assert_eq!(info.fallback, 3);
    // Nothing of the failed solve is left behind.
    let (x, info) = solve_mrhs_fast(&op, &b, TOL, 2000);
    check(&op, &x, &b, &info, TOL);
    assert_eq!(info.fallback, expect(0, 3));
}
