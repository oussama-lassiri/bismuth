use super::*;
use crate::dirac::{distill::DistillationBasis, GaugeField, Lattice};
use crate::supervisor::Supervisor;
use std::sync::atomic::{AtomicUsize, Ordering};

fn job() -> Job {
    Job {
        id: [0; 32],
        rows: 0,
        cols: 0,
        tolerance: 1e-10,
        class: 8,
        preferred: Route::Cpu,
        flexible: false,
    }
}

fn fixture() -> (DiracOp, Vec<[f64; 2]>) {
    let gf = GaugeField::thermalized(Lattice::new([4, 2, 2, 2]), 5.8, 2, 77);
    let b = DistillationBasis::random_orthonormal(&gf.lat, 2, 111);
    (DiracOp::new(&gf, 0.15, 1.769), b.vecs.concat())
}

fn series<'a>(op: &'a DiracOp, basis: &'a [[f64; 2]]) -> Series<'a> {
    Series {
        op,
        starts: &[0, 2],
        basis,
        vectors: 2,
        batch: 3,
        iterations: 600,
    }
}

#[test]
fn different_final_physics_requests_share_only_matching_inputs() {
    let (op, basis) = fixture();
    let s = series(&op, &basis);
    let baseline = s
        .submit(
            &Supervisor::new(0, None),
            Mode::Observe,
            job(),
            None,
            |_| true,
        )
        .unwrap();
    let flat = baseline.view().2;
    let forward = &flat[128..192];
    let reverse = &flat[256..320];
    let a = [
        MesonOp::Diagonal(&[1.; 8]),
        MesonOp::Paired(&[[1., 0.]; 16]),
    ];
    let b = [MesonOp::Cross(&[[0., 1.]; 16])];
    let mut expect = [[0.; 2]; 2];
    meson_correlators(8, &a, &b, forward, reverse, &mut vec![], &mut expect);
    let asks = [
        Request::Slice { team: 1, start: 0 },
        Request::Sink {
            team: 2,
            start: 0,
            end: 2,
        },
        Request::Connected {
            team: 3,
            start: 0,
            end: 2,
            sink: &a,
            source: &b,
        },
        Request::Sink {
            team: 4,
            start: 2,
            end: 0,
        },
    ];
    let c = Campaign::new(&s).unwrap();
    let mut m = Manager::new(0, 1 << 20, None);
    m.capture_demand = true;
    for mode in [Mode::Observe, Mode::Auto, Mode::Auto] {
        let checks = AtomicUsize::new(0);
        let d = c
            .run::<()>(
                &mut m,
                mode,
                &asks,
                job(),
                &[Device::cpu(0)],
                |_| unreachable!(),
                |i, t| {
                    checks.fetch_add(1, Ordering::Relaxed);
                    let want = [&flat[..256], forward, &expect[..], reverse][i];
                    let got = t.view().2;
                    got.len() == want.len()
                        && got
                            .iter()
                            .flatten()
                            .zip(want.iter().flatten())
                            .all(|(x, y)| (x - y).abs() < 1e-9)
                },
            )
            .unwrap();
        assert_eq!(checks.load(Ordering::Relaxed), 4);
        let mut csv = Vec::new();
        d.stats.write_demand(&mut csv, |d| d.leaf).unwrap();
        let trace = String::from_utf8(csv).unwrap();
        assert_eq!(trace.lines().count(), 2 + 15);
        assert_eq!(
            d.stats
                .demand
                .iter()
                .filter(|d| d.leaf)
                .map(|d| d.id)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            6
        );
        assert_eq!(d.reports.len(), 4);
        if mode == Mode::Observe {
            assert_eq!(d.stats.cpu, 21);
        } else {
            assert_eq!(d.stats.avoided, 11);
            assert_eq!(d.stats.cpu + d.stats.memory_hits, 10);
            assert_eq!(d.stats.shared_between_teams, 8);
        }
    }
    let reject = c.run::<()>(
        &mut m,
        Mode::Auto,
        &asks,
        job(),
        &[Device::cpu(0)],
        |_| unreachable!(),
        |i, _| i != 1,
    );
    assert_eq!(reject.err(), Some("answer rejected"));
}

#[test]
fn changed_basis_operator_or_bank_cannot_hit_old_answers() {
    let (mut op, mut b) = fixture();
    let first = Campaign::new(&series(&op, &b)).unwrap().id;
    b[0][0] += 1e-6;
    let second = Campaign::new(&series(&op, &b)).unwrap().id;
    assert_ne!(first, second);
    op.clover_inv_f32[0].d[0][1] += 0.01;
    assert_ne!(second, Campaign::new(&series(&op, &b)).unwrap().id);
    b[1][1] = f64::NAN;
    assert!(Campaign::new(&series(&op, &b)).is_err());
    let h = [[1., 0.]; 16];
    let a = [MesonOp::Cross(&h)];
    let b = [MesonOp::Paired(&h)];
    assert_ne!(
        identity::operators(8, [&a, &b]),
        identity::operators(8, [&b, &a])
    );
    assert!(identity::operators(8, [&a, &[]]).is_err());
}

#[test]
fn invalid_inputs_or_failed_solve_do_not_unlock_projection_reports() {
    let (op, b) = fixture();
    let s = Series {
        iterations: 0,
        ..series(&op, &b)
    };
    let c = Campaign::new(&s).unwrap();
    for start in [0, 4] {
        let r = [Request::Slice { team: 0, start }];
        let mut m = Manager::new(0, 1 << 20, None);
        let d = c.run::<()>(
            &mut m,
            Mode::Auto,
            &r,
            job(),
            &[Device::cpu(0)],
            |_| unreachable!(),
            |_, _| panic!("premature output"),
        );
        assert_eq!(
            d.err(),
            Some(if start == 0 {
                "CPU solve failed"
            } else {
                "invalid time slice"
            })
        );
    }
}

#[test]
fn streamed_reports_have_request_indices_and_propagate_destination_errors() {
    let (op, b) = fixture();
    let s = series(&op, &b);
    let c = Campaign::new(&s).unwrap();
    let mut m = Manager::new(0, 0, None);
    let asks = [
        Request::Slice { team: 1, start: 0 },
        Request::Slice { team: 2, start: 0 },
    ];
    let mut seen = vec![];
    let result = c.stream::<()>(
        &mut m,
        Mode::Auto,
        &asks,
        job(),
        &[Device::cpu(0)],
        |_| unreachable!(),
        |_, _| true,
        |i, t| {
            assert_eq!(t.view().2.len(), 256);
            seen.push(i);
            if i == 1 {
                Err("closed")
            } else {
                Ok(())
            }
        },
    );
    assert_eq!(result.err(), Some("closed"));
    assert_eq!(seen, [0, 1]);
}

#[test]
fn parallel_import_is_order_stable_and_includes_the_last_scalar() {
    let gf = GaugeField::thermalized(Lattice::new([16, 4, 4, 4]), 5.8, 1, 77);
    let op = DiracOp::new(&gf, 0.15, 1.769);
    let mut basis = vec![[1., 0.]; op.lat.vol * 6];
    let expected = Campaign::new(&series(&op, &basis)).unwrap().id;
    crate::parallel_team(1, &|| {
        assert_eq!(expected, Campaign::new(&series(&op, &basis)).unwrap().id);
    });
    basis.last_mut().unwrap()[1] = f64::from_bits(1);
    assert_ne!(expected, Campaign::new(&series(&op, &basis)).unwrap().id);
}

#[test]
#[cfg(target_os = "linux")]
fn abandoned_strip_resumes_without_manual_cleanup() {
    let (op, b) = fixture();
    let s = series(&op, &b);
    let c = Campaign::new(&s).unwrap();
    let rank = Assignment {
        rank: 0,
        workers: 1,
        deadline: None,
    };
    if let Some(dir) = std::env::var_os("BI_TEST_ABANDON") {
        let q = c.checkpoints(dir.into(), &[0, 2], job()).unwrap();
        q.produce::<()>(
            rank,
            || unreachable!(),
            |p, _| {
                if p.first == 3 {
                    std::process::exit(42);
                }
                true
            },
        )
        .unwrap();
        panic!("child was expected to exit with a live lease");
    }
    let dir = std::env::temp_dir().join(format!("abandon-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", std::thread::current().name().unwrap()])
        .env("BI_TEST_ABANDON", &dir)
        .status()
        .unwrap();
    assert_eq!(child.code(), Some(42));
    let q = c.checkpoints(dir.clone(), &[0, 2, 0], job()).unwrap();
    let error = q.verify(|_, _| Ok(())).unwrap_err();
    assert!(error.contains(".lease was claimed by process"), "{error}");
    let run = |a| q.produce::<()>(a, || unreachable!(), |_, _| true).unwrap();
    assert!(
        run(Assignment {
            deadline: Some(std::time::Instant::now()),
            ..rank
        })
        .stopped
    );
    let r = run(Assignment { workers: 2, ..rank });
    assert_eq!((r.restored, r.completed, r.stolen), (1, 5, 3));
    let warm = run(rank);
    assert_eq!((warm.restored, warm.completed), (6, 0));
    let reference = s
        .submit(
            &Supervisor::new(0, None),
            Mode::Observe,
            job(),
            None,
            |_| true,
        )
        .unwrap();
    let cols = q
        .verify(|p, t| {
            for (k, v) in t.view().2.chunks_exact(8 * p.count).enumerate() {
                let i = (p.start / 2 * 4 + k) * 64 + 8 * p.first;
                assert_eq!(v, &reference.view().2[i..i + v.len()]);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(cols, 6);
    let path = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|f| f.extension().is_some_and(|x| x == "bismes"))
        .unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[83] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(q.verify(|_, _| Ok(())).is_err());
    let repaired = run(rank);
    assert_eq!((repaired.completed, repaired.restored), (1, 5));
    assert_eq!(q.verify(|_, _| Ok(())).unwrap(), 6);
    let mut manager = Manager::new(1, 0, Some(dir.clone()));
    let result = c
        .run::<()>(
            &mut manager,
            Mode::Auto,
            &[Request::Slice { team: 1, start: 0 }],
            job(),
            &[Device::cpu(0)],
            |_| unreachable!(),
            |_, _| true,
        )
        .unwrap();
    assert_eq!(result.stats.disk_hits, 3);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rejected_strip_never_publishes() {
    let (op, b) = fixture();
    let s = series(&op, &b);
    let c = Campaign::new(&s).unwrap();
    let dir = std::env::temp_dir().join(format!("reject-strip-{}", std::process::id()));
    let q = c.checkpoints(dir.clone(), &[0], job()).unwrap();
    for workers in [0, 1] {
        let result = q.produce::<()>(
            Assignment {
                rank: 0,
                workers,
                deadline: None,
            },
            || unreachable!(),
            |_, _| false,
        );
        assert!(result.is_err());
    }
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}
