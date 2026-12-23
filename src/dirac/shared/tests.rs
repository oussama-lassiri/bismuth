use super::*;
use crate::dirac::{solver::true_rel_residual, BoundaryCond, GaugeField};

#[test]
fn patch_image_matches_direct() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([12, 8, 4, 4]), 5.8, 2, 123);
    for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
        let op = DiracOp::new_with_bc(&gf, 0.15, 1.769, bc);
        for shape in [[4; 4], [6, 4, 4, 4]] {
            let mut p = Patches::new(&op, shape);
            let mut r = vec![ZERO; gf.lat.vol];
            for (i, u) in r.iter_mut().flatten().flatten().enumerate() {
                *u = ((i * 1037 + 7) % 131) as f32 / 64. - 1.;
            }
            let mut z = vec![ZERO; r.len()];
            let mut image = z.clone();
            for cycles in [1, 3] {
                p.apply(&r, &mut z, &mut image, cycles, 4, None, true);
                for l in [0, 3, 7] {
                    let mut x = vec![[[[0.; 2]; 3]; 4]; gf.lat.vol];
                    let mut y = x.clone();
                    for (i, &id) in p.ids.iter().enumerate() {
                        for (v, row) in x[id].iter_mut().flatten().flatten().zip(&z[i]) {
                            *v = row[l] as f64;
                        }
                    }
                    op.apply_full(&x, &mut y);
                    let mut err = 0.;
                    let mut den = 0.;
                    for (i, &id) in p.ids.iter().enumerate() {
                        for (v, row) in y[id].iter().flatten().flatten().zip(&image[i]) {
                            err += (v - row[l] as f64).powi(2);
                            den += v * v;
                        }
                    }
                    assert!((err / den).sqrt() < 2e-6, "{}", (err / den).sqrt());
                }
            }
        }
    }
}

fn check(op: &DiracOp, b: &[Vec<crate::dirac::op::Spinor>], solver: &mut Solver<'_>) -> Report {
    let (x, info) = solver.solve(b, 1e-10);
    assert!(info.converged, "{info:?}");
    assert_eq!(x.len(), b.len());
    for (answer, input) in x.iter().zip(b) {
        assert!(true_rel_residual(op, answer, input) <= 1e-10);
    }
    info
}

#[test]
fn response_projection_combines_distinct_spins() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([8, 4, 4, 4]), 5.8, 3, 121);
    for mass in [0.15, -0.33] {
        let op = DiracOp::new(&gf, mass, 1.769);
        let mut engine = Solver::new(&op, Config::default());
        let mut b = vec![vec![[[[0.; 2]; 3]; 4]; gf.lat.vol]; 8];
        for (i, u) in b.iter_mut().enumerate() {
            u[20 + i / 4][i % 4][1][0] = 1.;
        }
        let cold = check(&op, &b, &mut engine);
        assert_eq!(cold.history_checked, 0);
        assert!(!cold.fallback);
        // No incoming column equals a retained one: a real contribution
        // from one lane plus an imaginary contribution from a different one.
        for (i, u) in b.iter_mut().enumerate() {
            u[20 + i / 4][(i + 1) % 4][1][1] = 0.5;
        }
        let warm = check(&op, &b[..7], &mut engine);
        assert!(warm.history_used > 0 && !warm.fallback, "{warm:?}");
        engine.reset();
        let cleared = check(&op, &b[..7], &mut engine);
        assert_eq!(cleared.history_checked, 0);
        assert!(warm.steps < cleared.steps, "{warm:?} vs {cleared:?}");
    }
}

#[test]
fn dependent_partial_and_invalid() {
    let gf = GaugeField::thermalized(Lattice::new([8, 4, 4, 4]), 5.8, 2, 123);
    for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
        let op = DiracOp::new_with_bc(&gf, 0.15, 1.769, bc);
        let mut engine = Solver::new(&op, Config::default());
        let mut b = vec![vec![[[[0.; 2]; 3]; 4]; gf.lat.vol]; 8];
        for (j, a) in [0., 1., 1., 1., 1e150, 1e-180, 0., 1.]
            .into_iter()
            .enumerate()
        {
            b[j][40][1][2][0] = a;
        }
        b[3][44][1][0][1] = 1e-8;
        b[7][33][2][0][1] = 1.;
        for n in [0, 1, 3, 5, 8, 2] {
            check(&op, &b[..n], &mut engine);
        }
        for tol in [-1., 0., f64::NAN, f64::INFINITY] {
            assert!(!engine.solve(&b, tol).1.converged);
        }
        b[1][10][0][0][0] = f64::NAN;
        assert!(!engine.solve(&b, 1e-10).1.converged);
        b[1][10][0][0][0] = 0.;
        let cleared = check(&op, &b, &mut engine);
        assert_eq!(cleared.history_checked, 0);
    }
}

#[test]
fn unsupported_shape_and_exhausted_trial_use_checked_fallback() {
    let gf = GaugeField::thermalized(Lattice::new([8, 4, 4, 4]), 5.8, 2, 148);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let mut b = vec![vec![[[[0.; 2]; 3]; 4]; gf.lat.vol]; 2];
    b[0][13][3][0][1] = 1.;
    for shape in [[6; 4], [0; 4], [4; 4]] {
        let cfg = Config {
            shape,
            max_steps: 1,
            cycles: 1,
            local_iters: 1,
            ..Config::default()
        };
        let mut engine = Solver::new(&op, cfg);
        let report = check(&op, &b, &mut engine);
        assert!(report.fallback && report.fallback_matvecs > 0);
        assert_eq!(check(&op, &b, &mut engine).history_checked, 0);
    }
}

#[test]
fn streamed_answers_keep_spin_major_columns_and_abort_on_failure() {
    use crate::dirac::distill::{build_perambulator_slice, DistillationBasis};
    use crate::dirac::solver::solve_mrhs_bicgstab;
    let gf = GaugeField::thermalized(Lattice::new([8, 4, 4, 4]), 5.8, 3, 736);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let mut engine = Solver::new(&op, Config::default());
    // An odd number of spatial vectors leaves one group in the last tile.
    let mut basis = DistillationBasis::random_orthonormal(&gf.lat, 3, 110);
    for t in [2, 5] {
        let expected = build_perambulator_slice(&op, &basis, t, 8, |b| {
            let (x, info) = solve_mrhs_bicgstab(&op, b, 1e-11, 1500);
            assert!(info.converged);
            x
        });
        let result = engine.perambulator_slice(&basis, t, 1e-10).unwrap();
        assert_eq!(result.len(), expected.len());
        for (u, v) in result.iter().zip(&expected) {
            assert_eq!(u.len(), v.len());
            for (&a, &b) in u.iter().flatten().zip(v.iter().flatten()) {
                assert!((a - b).abs() < 1e-9, "{a} vs {b}");
            }
        }
    }
    basis.vecs[5].last_mut().unwrap()[0] = f64::NAN;
    assert!(engine.perambulator_slice(&basis, 5, 1e-10).is_err());
}

#[test]
fn multiple_tiles_commit_only_verified_outputs() {
    let gf = GaugeField::thermalized(Lattice::new([8, 4, 4, 4]), 5.8, 2, 1024);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let mut engine = Solver::new(&op, Config::default());
    let mut b = vec![vec![[[[0.; 2]; 3]; 4]; gf.lat.vol]; 17];
    for (j, src) in b.iter_mut().enumerate() {
        src[50 + j % 8][j % 4][0][0] = 1.;
    }
    let report = check(&op, &b, &mut engine);
    if has_avx2_fma() {
        assert!(report.history_used > 0);
    }
    b[16][50][0][0][0] = f64::INFINITY;
    let (x, failed) = engine.solve(&b, 1e-10);
    assert!(!failed.converged && x.is_empty());
    assert_eq!(check(&op, &b[..1], &mut engine).history_checked, 0);
    b[16].clear();
    assert!(!engine.solve(&b, 1e-10).1.converged);
    b[0][50][0][0][0] = f64::from_bits(1);
    let (x, tiny) = engine.solve(&b[..1], 1e-10);
    assert!(!tiny.converged && x.is_empty() && tiny.worst > 1e-10);
}

#[test]
fn two_grid_checks_cold_seeded_partial_and_retried_answers() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([8, 4, 4, 4]), 5.8, 2, 36);
    let mut b = vec![vec![[[[0.; 2]; 3]; 4]; gf.lat.vol]; 11];
    for (i, u) in b.iter_mut().enumerate() {
        u[66 + i][i % 4][1][0] = match i {
            0 => 0.,
            2 => 1e-200,
            4 => 1e180,
            _ => 1.,
        };
    }
    b[9] = b[8].clone();
    for bc in [BoundaryCond::Open, BoundaryCond::AntiPeriodic] {
        let op = DiracOp::new_with_bc(&gf, 0.5 / 0.13270 - 4., 1.769, bc);
        let mut solver = Solver::new(
            &op,
            Config {
                cycles: 2,
                ..Config::default()
            },
        );
        assert!(!solver.enable_two_grid(8, true));
        assert!(!solver.enable_two_grid(9, false));
        assert!(!solver.set_window(0));
        assert!(solver.set_window(4));
        assert!(solver.enable_two_grid(8, false));
        let report = check(&op, &b, &mut solver);
        assert!(
            report.profile.coarse_steps > 0 && !report.fallback,
            "{report:?}"
        );
        assert!(solver.enable_two_grid(12, true));
        let report = check(&op, &b[..8], &mut solver);
        assert!(!report.fallback && report.history_used == 0);
        solver.reset();
        assert!(!solver.enable_two_grid(8, true));
        let mut retry = Solver::new(
            &op,
            Config {
                cycles: 1,
                max_steps: 1,
                ..Config::default()
            },
        );
        assert!(retry.enable_two_grid(8, false));
        let report = check(&op, &b[..4], &mut retry);
        assert!(report.fallback && report.fallback_matvecs > 0);
    }
}

#[test]
fn deferred_faces_match_explicit_exchange_even_on_early_exit() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([8, 8, 4, 4]), 5.8, 2, 666);
    for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
        let op = DiracOp::new_with_bc(&gf, -0.33, 1.769, bc);
        let mut fused = Patches::new(&op, [4; 4]);
        fused.inbox = Some(fused.face.clone());
        let mut plain = Patches::new(&op, [4; 4]);
        let mut rhs = vec![ZERO; gf.lat.vol];
        rhs[47][1][5] = 1.;
        rhs[901][6][1] = -0.5;
        let mut z = rhs.clone();
        let mut image = rhs.clone();
        let mut other = rhs.clone();
        let mut other_image = rhs.clone();
        for (limit, goal) in [
            (1, None),
            (3, None),
            (4, None),
            (5, Some([1e10; 8])),
            (2, None),
        ] {
            if limit == 2 {
                rhs.fill(ZERO);
            }
            let count = plain.apply(&rhs, &mut z, &mut image, limit, 3, goal, true);
            assert_eq!(count, if goal.is_some() { 2 } else { limit });
            assert_eq!(
                count,
                fused.apply(&rhs, &mut other, &mut other_image, limit, 3, goal, true)
            );
            assert_eq!(fused.profile.face_bytes, plain.profile.face_bytes);
            assert!(fused.profile.exchange_passes < plain.profile.exchange_passes);
            for (a, b) in z.iter().chain(&image).zip(other.iter().chain(&other_image)) {
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn reduced_grid_is_opt_in_and_checked_on_the_full_equation() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([12, 8, 4, 4]), 5.8, 2, 181);
    for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
        let op = DiracOp::new_with_bc(&gf, -0.33, 1.769, bc);
        let mut solver = Solver::new(
            &op,
            Config {
                cycles: 4,
                recycle: false,
                ..Config::default()
            },
        );
        assert!(solver.enable_grid_schur().is_err());
        assert!(!solver.set_grid_diagnostics(true));
        assert!(solver.enable_two_grid(12, false));
        let open = matches!(bc, BoundaryCond::Open);
        assert_eq!(solver.enable_grid_schur().is_ok(), open);
        assert_eq!(solver.enable_fused_exchange(), open);
        assert!(solver.set_grid_diagnostics(true));
        let mut b = vec![vec![[[[0.; 2]; 3]; 4]; gf.lat.vol]; 5];
        for i in [0, 2, 4] {
            b[i][510 + i][i % 4][0][1] = 1.;
        }
        for once in [false, true] {
            assert!(solver.set_grid_restart_only(once));
            let info = check(&op, &b, &mut solver);
            assert!(!info.fallback);
            assert!(info.profile.coarse_checks > 0 && info.profile.coarse_worst.is_finite());
            assert!(info.steps > info.restarts);
            assert_eq!(
                info.profile.coarse_calls,
                if once { info.restarts } else { info.steps }
            );
        }
        assert!(solver.enable_two_grid(8, false));
        let info = check(&op, &b, &mut solver);
        assert!(!info.fallback);
        assert_eq!(info.profile.coarse_calls, info.steps);
        assert_eq!(info.profile.coarse_checks, 0);
    }
}

#[test]
fn adaptive_build_is_transactional_and_setup_counts_stay_separate() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([12, 8, 4, 4]), 5.8, 3, 184);
    for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
        let op = DiracOp::new_with_bc(&gf, -0.33, 1.769, bc);
        let mut solver = Solver::new(
            &op,
            Config {
                cycles: 4,
                recycle: false,
                ..Config::default()
            },
        );
        assert!(solver.enable_two_grid(8, false));
        assert!(solver.set_grid_diagnostics(true));
        assert!(solver.enable_adaptive_grid(10).is_err());
        let open = matches!(bc, BoundaryCond::Open);
        assert_eq!(solver.enable_adaptive_grid(12).is_ok(), open);
        let mut b = vec![vec![[[[0.; 2]; 3]; 4]; gf.lat.vol]; 9];
        for i in [0, 1, 6, 8] {
            b[i][560 + i][i % 4][0][1] = 1.;
        }
        let info = check(&op, &b, &mut solver);
        assert!(!info.fallback);
        let t = info.profile;
        assert_eq!(t.coarse_calls, info.steps);
        assert_eq!(t.coarse_checks == 0, open);
        assert_eq!(t.exchange_passes, 2 * info.sweeps);
        assert!(t.old_directions < 2 * info.steps);
        let local = t.direction_s
            + t.copy_s
            + t.clear_s
            + t.image_s
            + t.interior_s
            + t.exchange_s
            + t.norm_s
            + t.transfer_s
            + t.coarse_s;
        assert!(local <= info.local_s + 1e-6);
        assert!(t.orthogonalize_s <= info.projection_s + 1e-6);
    }
}

#[test]
fn a_grid_seeded_from_one_source_keeps_all_its_probes() {
    if !has_avx2_fma() {
        return;
    }
    let gf = GaugeField::thermalized(Lattice::new([8, 4, 4, 4]), 5.8, 2, 123);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let mut b = vec![vec![[[[0.; 2]; 3]; 4]; op.lat.vol]];
    b[0][20][0][1][0] = 1.;
    let mut solver = Solver::new(&op, Config::default());
    check(&op, &b, &mut solver);
    assert!(solver.enable_two_grid(8, true));
    // A dropped probe leaves a zero column, which the reduced grid cannot factor.
    assert_eq!(solver.enable_grid_schur(), Ok(()));
}
