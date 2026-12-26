//! Iterative solvers on operators given as functions: a stencil, the lattice operator, and any number of threads.
use bismuth::dirac::{gauge::Rng, op::DiracOp, solver::solve_single_bicgstab, GaugeField, Lattice};
use bismuth::iterative::{bicgstab, cg, residuals, zbicgstab, zcg, Precond, Settings};
use bismuth::sparse::Csr;
type Z = [f64; 2];
const SET: Settings = Settings { tol: 1e-10, max_steps: 4000, whole: false };

fn numbers(n: usize, seed: u64) -> Vec<f64> { let mut r = Rng(seed + 1); (0..n).map(|_| r.sym()).collect() }
/// `-u'' - v'' + wind u'` on an m x m grid; symmetric without wind.
fn grid(m: usize, wind: f64) -> Csr<f64> {
    let mut e = Vec::new();
    for i in 0..m * m {
        e.push((i, i, 4.0));
        if i % m > 0 { e.push((i, i - 1, -1.0 - wind)) }
        if i % m + 1 < m { e.push((i, i + 1, -1.0 + wind)) }
        if i >= m { e.push((i, i - m, -1.0)) }
        if i + m < m * m { e.push((i, i + m, -1.0)) }
    }
    e.reverse();
    Csr::from_entries(m * m, m * m, &e).unwrap()
}

#[test]
fn operators_need_no_matrix_and_no_threads_of_their_own() {
    let (m, n, nrhs) = (24, 576, 5);
    let (a, b) = (grid(m, 0.0), numbers(576 * 5, 9));
    let stencil = |rows: std::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
        for (i, y) in rows.zip(y.chunks_exact_mut(k)) { for (l, y) in y.iter_mut().enumerate() {
            let at = |inside: bool, j: usize| if inside { x[j * k + l] } else { 0.0 };
            *y = 4.0 * x[i * k + l] - at(i % m > 0, i.wrapping_sub(1)) - at(i % m + 1 < m, i + 1) - at(i >= m, i.wrapping_sub(m)) - at(i + m < n, i + m);
        } }
    };
    // Two symmetric Jacobi sweeps, given as a function: x = (2 D^-1 - D^-1 A D^-1) r
    let sweeps = |rows: std::ops::Range<usize>, k: usize, r: &[f64], z: &mut [f64]| {
        stencil(rows.clone(), k, r, z);
        for (z, r) in z.iter_mut().zip(&r[rows.start * k..]) { *z = 0.5 * r - *z / 16.0 }
    };
    let by_matrix = |rows: std::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| a.mul_rows(rows, k, x, y);
    let (plain, first) = cg(n, nrhs, &stencil, Precond::None, &b, &SET);
    let (same, _) = cg(n, nrhs, &by_matrix, Precond::Diagonal(&vec![1.0; n]), &b, &Settings { whole: true, ..SET });
    let (_, helped) = cg(n, nrhs, &stencil, Precond::Rows(&sweeps), &b, &SET);
    let (_, general) = bicgstab(n, nrhs, &stencil, &b, &SET);
    assert!(first.converged && helped.converged && general.converged && helped.steps * 10 < first.steps * 8, "{first:?} {helped:?}");
    assert!(plain.iter().zip(&same).all(|(x, y)| (x - y).abs() < 1e-9));
    let (_, short) = cg(n, nrhs, &stencil, Precond::None, &b, &Settings { max_steps: 3, ..SET });
    assert!(!short.converged && short.steps == 3 && short.residuals.iter().all(|&r| r > 1e-10 && r < 1.0), "{short:?}");
}

/// With its exact inverse as preconditioner, a diagonal system takes one step for any number of vectors.
#[test]
fn diagonal_factors_reach_their_own_rows() {
    let n = 1000;
    let d: Vec<f64> = (0..n).map(|i| 1.0 + (i * 7 % 13) as f64).collect();
    let inverse: Vec<f64> = d.iter().map(|d| 1.0 / d).collect();
    let b = numbers(n * 14, 5);
    let real = |rows: std::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| for (y, i) in y.chunks_mut(k).zip(rows) {
        for l in 0..k { y[l] = d[i] * x[i * k + l] }
    };
    let complex = |rows: std::ops::Range<usize>, k: usize, x: &[Z], y: &mut [Z]| real(rows, 2 * k, x.as_flattened(), y.as_flattened_mut());
    for nrhs in 1..8 {
        let one = cg(n, nrhs, &real, Precond::Diagonal(&inverse), &b[..n * nrhs], &SET).1;
        let two = zcg(n, nrhs, &complex, Precond::Diagonal(&inverse), b[..2 * n * nrhs].as_chunks().0, &SET).1;
        assert!(one.converged && one.steps == 1 && two.converged && two.steps == 1, "{one:?} {two:?}");
    }
}

/// The lattice operator is one more operator: the general solver must agree with the dedicated one.
#[test]
fn lattice_operator_through_the_general_solver() {
    let op = DiracOp::new(&GaugeField::thermalized(Lattice::new([4; 4]), 5.8, 3, 0x68a1), 0.15, 1.769);
    let n = op.lat.vol * 12;
    let pack = |v: &[Z]| -> Vec<_> { v.as_chunks::<3>().0.as_chunks::<4>().0.to_vec() };
    let gamma5 = |v: &mut [Z]| for (i, v) in v.iter_mut().enumerate() { if i % 12 >= 6 { *v = v.map(|v| -v) } };
    let whole = |twice: bool| { let op = &op; move |_: std::ops::Range<usize>, k: usize, x: &[Z], y: &mut [Z]| for l in 0..k {
        let mut v: Vec<Z> = x[l..].iter().step_by(k).copied().collect();
        for _ in 0..1 + twice as usize { // g5 D g5 D is Hermitian positive definite
            let mut out = pack(&v);
            op.apply_full(&pack(&v), &mut out);
            v = out.as_flattened().as_flattened().to_vec();
            if twice { gamma5(&mut v) } else { v.iter_mut().for_each(|v| *v = [-v[1], v[0]]) }
        }
        for (y, v) in y[l..].iter_mut().step_by(k).zip(v) { *y = v }
    } };
    let b: Vec<Z> = numbers(n * 6, 11).chunks(2).map(|v| [v[0], v[1]]).collect();
    let turned: Vec<Z> = b.iter().map(|v| [-v[1], v[0]]).collect(); // i D x = i b: only correct complex products converge
    let set = Settings { whole: true, ..SET };
    let (x, report) = zbicgstab(n, 3, &whole(false), &turned, &set);
    assert!(report.converged && report.steps < 100, "{report:?}");
    let (want, stats) = solve_single_bicgstab(&op, &pack(&b[n..2 * n]), 1e-10, 2000);
    assert!(stats.converged && x[n..2 * n].iter().zip(want.as_flattened().as_flattened()).all(|(x, y)| (x[0] - y[0]).abs() + (x[1] - y[1]).abs() < 1e-8));
    let (_, report) = zcg(n, 3, &whole(true), Precond::None, &b, &set);
    assert!(report.converged, "{report:?}");
}

#[test]
fn bits_do_not_depend_on_the_thread_count() {
    let Ok(_) = std::env::var("BISMUTH_SPARSE_CHILD") else {
        let run = |threads: &str| {
            let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["bits_do_not_depend", "--nocapture"])
                .env("BISMUTH_SPARSE_CHILD", "1").env("BISMUTH_NUM_THREADS", threads).output().unwrap();
            assert!(out.status.success());
            String::from_utf8(out.stdout).unwrap().lines().find(|l| l.contains("HASH")).unwrap().split("HASH").nth(1).unwrap().to_string()
        };
        let one = run("1");
        for threads in ["2", "5", "8"] { assert_eq!(run(threads), one, "{threads} threads") }
        return;
    };
    let mut hash = 0u64;
    // The larger ones go through multigrid, for symmetric and other matrices.
    for (m, wind, k) in [(90, 0.0, 6), (90, 0.3, 6), (260, 0.0, 1), (260, 0.0, 3), (260, 0.01, 1)] {
        let (x, report, _) = grid(m, wind).solve(k, &numbers(m * m * k, 2), &SET);
        assert!(report.converged);
        for v in x { hash = (hash ^ v.to_bits()).wrapping_mul(0x100_0000_01B3).rotate_left(17) }
    }
    println!("HASH {hash:x}");
}

#[test]
fn a_zero_right_hand_side_has_a_residual() {
    let twice = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| for (y, x) in y.iter_mut().zip(&x[rows.start * k..]) { *y = 2.0 * x };
    let x = [0.0, 0.0, 5.0, 0.0, f64::NAN, 0.0, 1e-300, 1e300, 1.0, 1.0];
    let b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0];
    let got = residuals(2, 5, &twice, &b, &x);
    assert!(got[0] == 0.0 && got[1] == f64::INFINITY && got[2].is_nan() && got[3] == f64::INFINITY && got[4] == 0.0, "{got:?}");
    let tiny = |_: core::ops::Range<usize>, _: usize, x: &[f64], y: &mut [f64]| y.iter_mut().zip(x).for_each(|(y, x)| *y = 1e-200 * x);
    assert_eq!(residuals(1, 2, &tiny, &[0.0; 2], &[1.0, 0.0]), [f64::INFINITY, 0.0]);
    let second = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
        for (i, y) in rows.clone().zip(y.chunks_mut(k)) { for (y, x) in y.iter_mut().zip(&x[i * k..]) { *y = if i == 0 { 0.0 } else { 1e200 * x } } }
    };
    assert_eq!(residuals(2, 3, &second, &[0.0; 6], &[1e200, 1e-200, 1e200, 0.0, 1e-300, 1e-300]), [f64::INFINITY, 0.0, f64::INFINITY]);
    // Without the first unknown: that does not excuse a NaN there, nor does its size decide whether the others cancel.
    let last = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
        for (i, y) in rows.clone().zip(y.chunks_mut(k)) { for (j, y) in y.iter_mut().enumerate() { *y = if i == 0 { 2.0 * x[k + j] - x[2 * k + j] } else { 0.0 } } }
    };
    let (large, tiny) = (2f64.powi(1000), 2f64.powi(-75));
    let x = [f64::NAN, 0.0, 0.0, large, tiny, 2.0 * tiny, large, tiny, tiny, f64::NAN, 1.0, 1.0];
    let got = residuals(3, 4, &last, &[[0.0; 9].as_slice(), &[1.0, 0.0, 0.0]].concat(), &x);
    assert!(got[0].is_nan() && got[1..3] == [0.0, f64::INFINITY] && got[3].is_nan(), "{got:?}");
}

/// Neither infinity - infinity nor an error whose square is 0 may pass for a solution.
#[test]
fn a_residual_that_cannot_be_squared_is_not_zero() {
    let a = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
        for (i, y) in rows.clone().zip(y.chunks_mut(k)) { for (j, y) in y.iter_mut().enumerate() { *y = if i == 0 { 6e307 * x[j] - 6e307 * x[k + j] } else { 0.5 * x[k + j] } } }
    };
    let (_, report) = bicgstab(2, 1, &a, &[1.0; 2], &Settings { max_steps: 1, ..Settings::default() });
    assert!(!report.converged && !(report.residuals[0] <= 1.0), "{report:?}");
    let same = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| y.copy_from_slice(&x[rows.start * k..rows.end * k]);
    let got = residuals(2, 2, &same, &[1.5, 1e-200, 1.0, 1e-200], &[1.5, 0.0, 1.0, 1e-200]);
    assert!((got[0] / (1e-200 / 1.5) - 1.0).abs() < 1e-14 && got[1] == 0.0, "{got:?}");
}

#[test]
fn the_scale_of_the_operator_does_not_matter() {
    for s in [1.0, 1e-150, 1e150, 1e-160, 1e160, 1e-170, 1e-290, 1e290] {
        let a = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
            for (i, y) in rows.clone().zip(y.chunks_mut(k)) { for (y, x) in y.iter_mut().zip(&x[i * k..]) { *y = s * (1.0 + i as f64 / 100.0) * x } }
        };
        let b: Vec<f64> = (0..300).map(|i| if i < 200 { 1.0 } else { 1e-9 }).collect();
        let report = bicgstab(100, 3, &a, &b, &SET).1;
        assert!(report.converged && report.steps < 30, "{s:e}: {report:?}");
        let z = |rows: core::ops::Range<usize>, k: usize, x: &[Z], y: &mut [Z]| {
            for (i, y) in rows.clone().zip(y.chunks_mut(k)) { for (y, x) in y.iter_mut().zip(&x[i * k..]) { *y = x.map(|x| s * (1.0 + i as f64 / 100.0) * x) } }
        };
        assert!(zbicgstab(100, 1, &z, &vec![[1.0, 0.5]; 100], &SET).1.converged, "{s:e}");
    }
}

#[test]
fn a_second_attempt_counts_its_steps_and_keeps_what_was_solved() {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    // Three blocks of 60 unknowns whose sizes no single factor can bring into range together, one right-hand side in each.
    let (n, size, calls) = (180, [1e-200, 1.0, 1e200], AtomicUsize::new(0));
    let a = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
        calls.fetch_add(1, Relaxed);
        for (i, y) in rows.clone().zip(y.chunks_mut(k)) { for (y, x) in y.iter_mut().zip(&x[i * k..]) { *y = size[i / 60] * (1.0 + (i % 60) as f64 / 30.0) * x } }
    };
    let b: Vec<f64> = (0..3 * n).map(|i| f64::from(u8::from(i % n / 60 == i / n))).collect();
    let set = Settings { whole: true, ..SET };
    let (x, all) = bicgstab(n, 3, &a, &b, &set);
    assert!(all.converged && all.residuals == residuals(n, 3, &a, &b, &x), "{all:?}");
    // Each group of eight has its own limit: what one of them needs does not count for the next.
    let three = |rows: core::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| {
        for (i, y) in rows.clone().zip(y.chunks_mut(k)) { for (y, x) in y.iter_mut().zip(&x[i * k..]) { *y = [1e-200, 1.0, 2.0][i] * x } }
    };
    let (many, nine) = ([[0.0, 1.0, 1.0].repeat(8), vec![1.0, 0.0, 0.0]].concat(), Settings { max_steps: 2, ..SET });
    let (x, report) = bicgstab(3, 9, &three, &many, &nine);
    assert!(report.converged && report.steps == 2 && report.residuals.len() == 9 && x[24..] == [1e200, 0.0, 0.0], "{report:?}");
    for max_steps in [1, 5, 12] {
        for column in b.chunks(n) {
            calls.store(0, Relaxed);
            let (_, report) = bicgstab(n, 1, &a, column, &Settings { max_steps, ..set });
            // Two products a step, and a few to measure residuals.
            assert!(report.steps <= max_steps && calls.load(Relaxed) <= 2 * report.steps + 12, "{report:?}: {calls:?} products");
        }
    }
}

/// More than eight columns are solved in groups, and a group does not know how many columns were asked for.
#[test]
fn right_hand_sides_of_the_wrong_length_are_rejected() {
    let real = |rows: std::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| y.copy_from_slice(&x[rows.start * k..rows.end * k]);
    let complex = |rows: std::ops::Range<usize>, k: usize, x: &[Z], y: &mut [Z]| y.copy_from_slice(&x[rows.start * k..rows.end * k]);
    for (nrhs, len) in [(20, 0), (20, 100), (20, 210), (5, 30)] {
        assert!(std::panic::catch_unwind(|| bicgstab(10, nrhs, &real, &vec![1.0; len], &SET)).is_err(), "{len} numbers for {nrhs} columns");
        assert!(std::panic::catch_unwind(|| zbicgstab(10, nrhs, &complex, &vec![[1.0; 2]; len], &SET)).is_err(), "{len} complex numbers for {nrhs} columns");
    }
}

#[test]
fn the_preconditioner_runs_once_per_step() {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let (a, b, products, cycles) = (grid(12, 0.0), numbers(144, 3), AtomicUsize::new(0), AtomicUsize::new(0));
    let op = |rows: std::ops::Range<usize>, k: usize, x: &[f64], y: &mut [f64]| { products.fetch_add(1, Relaxed); a.mul_rows(rows, k, x, y) };
    let m = |rows: std::ops::Range<usize>, k: usize, r: &[f64], z: &mut [f64]| {
        cycles.fetch_add(1, Relaxed);
        for (z, r) in z.iter_mut().zip(&r[rows.start * k..]) { *z = 0.25 * r }
    };
    let (_, report) = cg(144, 1, &op, Precond::Rows(&m), &b, &SET);
    assert!(report.converged && report.steps > 1, "{report:?}");
    // Not once more after the last step. The operator also measures four residuals.
    assert_eq!((cycles.into_inner(), products.into_inner()), (report.steps, report.steps + 4));
}
