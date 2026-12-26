use super::*;
use crate::dirac::gauge::Rng;
use crate::dirac::{GaugeField, Lattice};

fn operator(dims: [usize; 4]) -> DiracOp {
    DiracOp::new(&GaugeField::thermalized(Lattice::new(dims), 5.8, 4, 11), -0.232, 1.769)
}

/// A program beside a solve needs a hardware thread to move to, or it stops one worker and with it all others.
#[test]
fn no_core_gets_two_workers() {
    let cores = team::process_cores();
    let mut cpus: Vec<usize> = cores.iter().flatten().copied().collect();
    cpus.sort_unstable();
    cpus.dedup();
    assert_eq!(cpus.len(), cores.iter().map(Vec::len).sum::<usize>());
    // A container may allow less time than these CPUs have.
    assert!(cpus.len() >= std::thread::available_parallelism().map_or(1, |n| n.get()));
    let _serial = crate::dirac::fast::tests::serial();
    let op = operator([16, 8, 8, 8]);
    let b = vec![[[[1.0, 0.0]; 3]; 4]; op.lat.vol];
    let workers = solve(&op, &[&b], 1e-10, 9, cpus.len()).workers;
    assert!(workers <= cores.len(), "{} workers on {} cores", workers, cores.len());
}

/// No step adds up numbers over the lattice, so the split may not change a single bit. Uses more workers than some
/// machines have CPUs on purpose: they must wait for one another, not only spin.
#[test]
fn the_split_over_workers_does_not_change_the_answer() {
    if !crate::avx2_fma() {
        return;
    }
    let op = operator([8, 4, 6, 8]);
    let mut rng = Rng(5);
    let b: Vec<Vec<Spinor>> = (0..WIDTH).map(|_| {
        let mut b = vec![Spinor::default(); op.lat.vol];
        b.iter_mut().flatten().flatten().for_each(|c| *c = [rng.sym(), rng.sym()]);
        b
    }).collect();
    let b: Vec<&[Spinor]> = b.iter().map(|b| &b[..]).collect();
    let cores = team::process_cores();
    let run = |workers| Solver::new(&op, &cores, workers).unwrap().solve(&b, 1e-10, 2000).x;
    let want = run(1);
    for &workers in &[2, 3, 4, 6] {
        assert!(run(workers) == want, "{} workers", workers);
    }
}

/// The first step size overflows single precision here. The second one must start from zero and take its full length,
/// not one pair from NaN.
#[test]
fn the_second_attempt_starts_over_after_nan() {
    if !crate::avx2_fma() {
        return;
    }
    let op = DiracOp::new(&GaugeField::unit(Lattice::new([8, 2, 2, 2])), -3.99999, 0.0);
    let mut b = vec![Spinor::default(); op.lat.vol];
    b[0][0][0][0] = 1.0;
    let group = Solver::new(&op, &team::process_cores(), 1).unwrap().solve(&[&b], 1e-10, 1000);
    assert!(group.corrections == 2 && group.steps > 300, "{} {}", group.corrections, group.steps);
}

#[test]
fn a_panic_in_one_worker_stops_the_others() {
    if !crate::avx2_fma() {
        return;
    }
    let op = operator([8, 4, 4, 4]);
    let cores = team::process_cores();
    for bad in 0..2 {
        let solver = Solver::new(&op, &cores, 2).unwrap();
        let run = || solver.team.run(|me| {
            solver.wave(me, 0, 2, |_, u| assert!(me != bad || u != 3));
        });
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err());
        assert!(solver.team.failed());
    }
}

#[test]
fn shapes_that_cannot_be_split_are_refused() {
    assert!(grid::split([8, 4, 4, 4], 7).is_none() && grid::split([8, 4, 4, 2], 2).is_some());
    assert!(grid::split([8, 2, 2, 2], 4).is_some() && grid::split([8, 2, 2, 2], 8).is_none());
    if !crate::avx2_fma() {
        return;
    }
    let op = operator([6, 4, 4, 4]);
    assert!(Solver::new(&op, &team::process_cores(), 1).is_none());
}

/// Two sites with one address would let two threads write the same number. The extent needs more than 16 bits.
#[test]
fn every_site_has_one_owner_on_a_long_lattice() {
    let dims = [8, 65538, 2, 2];
    let g = grid::Grid::new(dims, 2).unwrap();
    let mut seen = vec![false; 4 * dims[1]];
    for i in 0..4 {
        g.sites(dims, i / 2, i % 2, 0).for_each(|lex| assert!(!std::mem::replace(&mut seen[lex], true), "{}", lex));
    }
    assert!(seen.iter().all(|&s| s));
}

/// The reason for the second attempt: here the step size for this mass makes next to no progress.
#[test]
fn the_usual_step_size_is_too_large_for_some_operators() {
    if !crate::avx2_fma() {
        return;
    }
    let op = DiracOp::new(&GaugeField::thermalized(Lattice::new([8; 4]), 6.0, 10, 11), -0.36, 1.769);
    let mut b = vec![Spinor::default(); op.lat.vol];
    b[3][0][0] = [1.0, -0.5];
    let mut solver = Solver::new(&op, &team::process_cores(), 2).unwrap();
    let a = Policy::for_mass(op.m0).a;
    let [_, size, _] = solver.begin(&[&b], &[1.0; WIDTH]);
    let mut error = [1.0; WIDTH];
    for correction in 0..STEPS / 201 {
        solver.advance(a, 100);
        error = solver.correct(a, correction == 0);
    }
    assert!((error[0] / size[0]).sqrt() > 1e-10);
}
