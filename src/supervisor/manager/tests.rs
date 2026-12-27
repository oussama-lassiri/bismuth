use super::runtime::State;
use super::*;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

fn leaf(i: u64, team: u64) -> Task {
    Task::new(
        Job {
            id: digest(&i.to_le_bytes()),
            rows: 1,
            cols: 1,
            tolerance: 1e-10,
            class: 1,
            preferred: Route::Cpu,
            flexible: true,
        },
        team,
    )
}
fn calculate(batch: &[Work]) -> Batch {
    Ok(batch
        .iter()
        .map(|w| Output {
            values: vec![[w.index as f64, 0.]],
            transferred: 1,
        })
        .collect())
}
fn fresh() -> Manager {
    Manager::new(1, 1024, None)
}
fn dir() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "bi-manager-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&p).unwrap();
    p
}

#[test]
fn stable_ids_cross_block_boundaries() {
    let hex = |a: [u8; 32]| a.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(
        hex(digest(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let mut m = Manifest::default();
    for _ in 0..1000 {
        m.update(&[b'a'; 1000]);
    }
    assert_eq!(
        hex(m.finish()),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn different_requests_share_only_the_ordered_common_expression() {
    let mut m = fresh();
    let mut x = matrix::Matrices::default();
    for (team, tail) in [(1, &[[5., 0.]]), (2, &[[7., 0.]])] {
        let a = x.input(team, 1, 1, &[[1., 0.]]).unwrap();
        let b = x.input(team, 1, 1, &[[2., 0.]]).unwrap();
        let c = x.input(team, 1, 1, tail).unwrap();
        let s = x.sum(team, &[a, b, c]).unwrap();
        x.product(team, s, b).unwrap();
    }
    let raw = x.run(&mut m, Mode::Observe, |_, _| true).unwrap();
    assert_eq!(raw.stats.cpu, 12);
    let managed = x.run(&mut m, Mode::Active, |_, _| true).unwrap();
    assert_eq!(
        (managed.stats.cpu, managed.stats.shared_between_teams),
        (9, 3)
    );
    assert_eq!(managed.reports.len(), 2);
    assert_eq!(managed.reports[0].view().2, [[16., 0.]]);
    assert_eq!(managed.reports[1].view().2, [[20., 0.]]);
    assert_eq!(
        x.run(&mut m, Mode::Active, |_, _| true)
            .unwrap()
            .stats
            .memory_hits,
        9
    );
    let mut a = leaf(8, 1);
    a.needs = vec![0, 1];
    let mut b = a.clone();
    b.needs.reverse();
    let plan = Plan::new(&[leaf(1, 1), leaf(2, 1), a, b], Mode::Active).unwrap();
    assert_eq!(plan.nodes.len(), 4);
}

#[test]
fn merge_equivalent_teams_help_overloaded_inspection_then_release() {
    let mut m = fresh();
    m.max_supervisors = 3;
    let tasks: Vec<_> = (0..48)
        .chain(0..48)
        .enumerate()
        .map(|(i, k)| leaf(k, i as u64 / 48))
        .collect();
    let devices = [Device::gpu(0), Device::cpu(0), Device::gpu(1)];
    let calls = AtomicUsize::new(0);
    let result = m
        .run(
            Mode::Active,
            &tasks,
            &devices,
            |_| Ok(calculate),
            |i, t| {
                calls.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(1));
                t.view().2[0][0] == (i % 48) as f64
            },
        )
        .unwrap();
    let s = result.stats;
    assert_eq!((s.teams, s.merged_teams, s.avoided), (2, 1, 48));
    assert_eq!(calls.load(Ordering::Relaxed), 96);
    assert!(s.peak_supervisors > 1 && s.peak_supervisors <= 3, "{s:?}");
    assert_eq!(s.helpers_added, s.helpers_released);
    assert_eq!(s.cpu + s.gpu, 48);
    assert!(Arc::ptr_eq(&result.reports[3], &result.reports[51]));
}

#[test]
fn idle_compute_does_not_trigger_extra_supervisors() {
    let mut m = fresh();
    m.max_supervisors = 3;
    let mut tasks: Vec<_> = (0..7).map(|k| leaf(k, 0)).collect();
    for (i, t) in tasks.iter_mut().enumerate().skip(1) {
        t.needs.push(i - 1);
    }
    let result = m
        .run(
            Mode::Auto,
            &tasks,
            &[Device::cpu(0)],
            |_| Ok(calculate),
            |_, _| true,
        )
        .unwrap();
    assert_eq!(result.stats.peak_supervisors, 1);
}

#[test]
fn work_moves_to_another_device_after_rejection_and_panics_release_claims() {
    let path = dir();
    let mut m = Manager::new(1, 0, Some(path.clone()));
    let devices = [Device::cpu(0), Device::gpu(0)];
    let result = m
        .run(
            Mode::Active,
            &[leaf(0, 0)],
            &devices,
            |device| {
                Ok(move |batch: &[Work]| {
                    let mut out = calculate(batch)?;
                    if device.route == Route::Cpu {
                        out[0].values[0][0] = f64::NAN;
                    }
                    Ok(out)
                })
            },
            |_, _| true,
        )
        .unwrap();
    assert_eq!((result.stats.gpu, result.stats.failed_attempts), (1, 1));
    let err = m.run(
        Mode::Active,
        &[leaf(1, 0)],
        &devices,
        |_| Ok(|_: &[Work]| -> Batch { panic!("test") }),
        |_, _| true,
    );
    assert_eq!(err.err(), Some("manager worker panicked"));
    let mut bad = leaf(2, 0);
    bad.needs = vec![0];
    assert!(m
        .run(
            Mode::Active,
            &[leaf(1, 0), bad],
            &devices,
            |_| Ok(calculate),
            |i, _| {
                assert_eq!(i, 0);
                false
            }
        )
        .is_err());
    assert!(!fs::read_dir(&path).unwrap().any(|e| e
        .unwrap()
        .path()
        .extension()
        .unwrap_or_default()
        == "busy"));
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn timing_is_hardware_scoped_and_damage_never_creates_a_hint() {
    let path = dir();
    let mut m = Manager::new(9, 0, Some(path.clone()));
    for _ in 0..3 {
        for (d, ms) in [(Device::cpu(0), 500), (Device::gpu(0), 1)] {
            m.model.record(leaf(1, 0).job, d, Duration::from_millis(ms));
        }
    }
    m.model.save().unwrap();
    let mut restart = Manager::new(9, 0, Some(path.clone()));
    let result = restart
        .run(
            Mode::Auto,
            &[leaf(4, 1)],
            &[Device::cpu(0), Device::gpu(0)],
            |_| Ok(calculate),
            |_, _| true,
        )
        .unwrap();
    assert_eq!((result.stats.learned_samples, result.stats.gpu), (6, 1));
    assert_eq!(Manager::new(4, 0, Some(path.clone())).model.len(), 0);
    fs::write(path.join("rates-v1-0000000000000009"), [0u8; 88]).unwrap();
    assert_eq!(Manager::new(9, 0, Some(path.clone())).model.len(), 0);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn two_independent_managers_publish_once_and_restore_after_restart() {
    let path = dir();
    let calls = AtomicUsize::new(0);
    let request = || {
        let mut m = Manager::new(1, 0, Some(path.clone()));
        m.run(
            Mode::Active,
            &[leaf(9, 0)],
            &[Device::cpu(0)],
            |_| {
                Ok(|b: &[Work]| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(40));
                    calculate(b)
                })
            },
            |_, _| true,
        )
        .unwrap()
    };
    thread::scope(|s| {
        s.spawn(request);
        s.spawn(request);
    });
    assert_eq!(request().stats.disk_hits, 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn grouped_and_split_execution_preserves_order() {
    let mut m = fresh();
    m.max_batch = 4;
    let tasks: Vec<_> = (0..32)
        .map(|i| Task {
            group: Some(1),
            ..leaf(i, 1)
        })
        .collect();
    let result = m
        .run(
            Mode::Active,
            &tasks,
            &[Device::cpu(0), Device::gpu(0)],
            |_| {
                Ok(|b: &[Work]| {
                    thread::sleep(Duration::from_millis(3));
                    assert!(b.len() <= 4);
                    calculate(b)
                })
            },
            |i, t| t.view().2[0][0] == i as f64,
        )
        .unwrap();
    let s = result.stats;
    assert!(s.cpu > 0 && s.gpu > 0 && s.batches < 32, "{s:?}");
    for (i, t) in result.reports.iter().enumerate() {
        assert_eq!(t.view().2[0][0], i as f64);
    }
}

#[test]
fn legacy_monitor_is_nested_and_does_not_change_results() {
    use crate::supervisor::monitor::watch;
    let (b, trace) = watch(|| {
        let mut a = [2., 0., 0., 4.];
        let mut b = [6., 8.];
        crate::gesv_f64(2, 1, &mut a, 2, &mut [0; 2], &mut b, 2).unwrap();
        let (_, private) = watch(|| crate::potrf_f32(crate::Uplo::Lower, 1, &mut [1.], 1).unwrap());
        assert_eq!(private["potrf_f32"].calls, 1);
        b
    });
    assert_eq!(b, [3., 2.]);
    assert_eq!(trace["gesv_f64"].calls, 1);
    assert!(!trace.contains_key("potrf_f32"));
    assert!(watch(|| ()).1.is_empty());
}

#[test]
fn automatic_mode_does_not_guess_at_an_unknown_worker() {
    let mut m = fresh();
    let tasks: Vec<_> = (0..12).map(|k| leaf(k, 0)).collect();
    let result = m
        .run(
            Mode::Auto,
            &tasks,
            &[Device::cpu(0), Device::gpu(0)],
            |d| {
                assert_eq!(d.route, Route::Cpu);
                Ok(calculate)
            },
            |_, _| true,
        )
        .unwrap();
    assert_eq!(result.stats.cpu, 12);
}

#[test]
fn initialization_failure_retries_a_flexible_task() {
    let mut m = fresh();
    let result = m
        .run(
            Mode::Auto,
            &[leaf(9, 0)],
            &[Device::cpu(0), Device::gpu(0)],
            |d| {
                if d.route == Route::Cpu {
                    return Err("not available");
                }
                Ok(calculate)
            },
            |_, _| true,
        )
        .unwrap();
    assert_eq!((result.stats.failed_attempts, result.stats.gpu), (1, 1));
}

#[test]
fn continuous_inbox_groups_requests_preserves_local_parent_indices_and_survives_failure() {
    let (office, queue) = inbox(6);
    let mut add = leaf(10, 4);
    add.needs = vec![0];
    let a = office.submit(vec![leaf(1, 4), add.clone()]).unwrap();
    add.team = 5;
    let b = office.submit(vec![leaf(1, 5), add]).unwrap();
    let bad = office.submit(vec![leaf(99, 6)]).unwrap();
    let _ = office.submit(vec![leaf(98, 6)]).unwrap();
    let last = office.submit(vec![leaf(2, 7)]).unwrap();
    drop(office);
    let mut deliveries = Vec::new();
    fresh()
        .serve(
            queue,
            Mode::Auto,
            &[Device::cpu(0)],
            2,
            Duration::ZERO,
            |_| {
                Ok(|tasks: &[Task], batch: &[Work]| {
                    for w in batch {
                        if tasks[w.index].job.id == leaf(99, 6).job.id {
                            return Err("failed");
                        }
                        if !w.parents.is_empty() {
                            assert_eq!(w.parents[0].view().2[0][0], 0.);
                        }
                    }
                    calculate(batch)
                })
            },
            |_, _| true,
            |s| deliveries.push(s.avoided),
        )
        .unwrap();
    let a = a.recv().unwrap().unwrap();
    let b = b.recv().unwrap().unwrap();
    assert!(Arc::ptr_eq(&a[0], &b[0]));
    assert!(bad.recv().unwrap().is_err());
    assert!(last.recv().unwrap().is_ok());
    assert_eq!(deliveries, [2, 0]);
}

#[test]
fn admission_bounds_lookahead_and_loading_overlaps_computation() {
    let path = dir();
    let mut m = Manager::new(1, 0, Some(path.clone()));
    m.max_supervisors = 1;
    m.max_in_flight_bytes = 48;
    let jobs: Vec<_> = (0..8).map(|i| leaf(i, 1)).collect();
    m.run(
        Mode::Active,
        &jobs[1..],
        &[Device::cpu(0)],
        |_| {
            Ok(|b: &[Work]| {
                Ok(b.iter()
                    .map(|w| Output {
                        values: vec![[(w.index + 1) as f64, 0.]],
                        transferred: 0,
                    })
                    .collect())
            })
        },
        |_, _| true,
    )
    .unwrap();
    let d = m
        .run(
            Mode::Active,
            &jobs,
            &[Device::cpu(0)],
            |_| {
                Ok(|b: &[Work]| {
                    thread::sleep(Duration::from_millis(40));
                    calculate(b)
                })
            },
            |i, t| t.view().2[0][0] == i as f64,
        )
        .unwrap();
    assert_eq!((d.stats.cpu, d.stats.disk_hits), (1, 7));
    assert!(d.stats.prefetched > 0 && d.stats.peak_in_flight_bytes <= 48);
    m.max_in_flight_bytes = 15;
    assert!(m
        .run(
            Mode::Active,
            &jobs,
            &[Device::cpu(0)],
            |_| Ok(calculate),
            |_, _| true
        )
        .is_err());
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn leads_combine_when_different_departments_finish_their_private_steps() {
    let mut tasks = vec![
        leaf(1, 1),
        leaf(2, 2),
        leaf(3, 1),
        leaf(3, 2),
        leaf(4, 1),
        leaf(4, 2),
    ];
    tasks[3].job.class = 500;
    tasks[5].job.class = 501;
    let plan = Plan::new(&tasks, Mode::Auto).unwrap();
    assert_eq!(plan.nodes.len(), 4);
    let mut stats = Stats::default();
    let mut roster = roster::Roster::new(&plan, &tasks, 3, &mut stats);
    assert_eq!(roster.active, 2);
    for id in 0..2 {
        roster.completed(id, &plan, &tasks, 3, &mut stats);
    }
    assert_eq!(
        (stats.regrouped_teams, stats.leads_released, roster.active),
        (1, 1, 1)
    );
    assert!(roster.owns(0, 2) && roster.owns(0, 3));
    tasks[3].job.tolerance = 1e-12;
    assert_eq!(Plan::new(&tasks, Mode::Auto).unwrap().nodes.len(), 5);
}

#[test]
fn cluster_prefers_own_stripe_then_steals_and_keeps_delivery_order() {
    let path = dir();
    let tasks: Vec<_> = (0..6).map(|i| leaf(i, 1)).collect();
    let mut m = Manager::cluster(1, 0, path.clone(), 1, 2).unwrap();
    m.max_supervisors = 1;
    let order = std::sync::Mutex::new(vec![]);
    let d = m
        .run(
            Mode::Auto,
            &tasks,
            &[Device::cpu(0)],
            |_| {
                Ok(|b: &[Work]| {
                    order.lock().unwrap().push(b[0].index);
                    calculate(b)
                })
            },
            |i, t| t.view().2[0][0] == i as f64,
        )
        .unwrap();
    assert_eq!(*order.lock().unwrap(), [1, 3, 5, 0, 2, 4]);
    assert_eq!(d.reports.len(), 6);
    let mut other = Manager::cluster(2, 0, path.clone(), 0, 2).unwrap();
    other.max_item_bytes = 15;
    assert!(other
        .run(
            Mode::Auto,
            &tasks,
            &[Device::cpu(0)],
            |_| Ok(calculate),
            |_, _| true
        )
        .is_err());
    other.max_item_bytes = 16;
    let second = other
        .run(
            Mode::Auto,
            &tasks,
            &[Device::cpu(0)],
            |_| Ok(calculate),
            |_, _| true,
        )
        .unwrap();
    assert_eq!(second.stats.disk_hits, 6);
    assert!(Manager::cluster(1, 0, path.clone(), 2, 2).is_err());
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn crashed_owner_is_not_displaced_or_polled_forever() {
    let path = dir();
    let task = leaf(0, 0);
    let job = Plan::new(&[task.clone()], Mode::Auto).unwrap().nodes[0].job;
    let claim = storage::path(&path, job.key()).with_extension("busy");
    fs::create_dir(&claim).unwrap();
    let mut m = Manager::new(1, 0, Some(path.clone()));
    m.peer_timeout = Duration::from_millis(5);
    let mut fails = |claim: &std::path::Path, owner: &str| {
        let tasks = std::slice::from_ref(&task);
        let d = m.run(
            Mode::Auto,
            tasks,
            &[Device::cpu(0)],
            |_| Ok(calculate),
            |_, _| true,
        );
        let error = d.err().unwrap();
        assert!(error.starts_with("peer did not publish"), "{error}");
        assert!(error.contains(claim.to_str().unwrap()), "{error}");
        assert!(error.contains(owner) && claim.is_dir(), "{error}");
    };
    fails(&claim, "older build");
    // A lease from another machine, or from before a reboot, names its owner.
    fs::remove_dir(&claim).unwrap();
    let lease = claim.with_extension("lease");
    fs::create_dir(&lease).unwrap();
    fs::write(lease.join("v1.elsewhere.4242.55.-.1.1"), "node17\n").unwrap();
    fails(&lease, "process 4242 on host node17");
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn a_timing_file_that_cannot_be_written_keeps_the_finished_run() {
    let path = dir();
    fs::create_dir(path.join("rates-v1-0000000000000001")).unwrap();
    let mut m = Manager::new(1, 0, Some(path.clone()));
    let d = m.run(
        Mode::Auto,
        &[leaf(0, 0)],
        &[Device::cpu(0)],
        |_| Ok(calculate),
        |_, _| true,
    );
    assert_eq!(d.map(|d| d.stats.cpu), Ok(1));
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn an_impossible_task_fails_its_own_request_only() {
    let (department, queue) = inbox(2);
    let mut broken = leaf(1, 2);
    broken.job.tolerance = f64::NAN;
    let good = department.submit(vec![leaf(0, 1)]).unwrap();
    let bad = department.submit(vec![broken]).unwrap();
    drop(department);
    let (mode, devices) = (Mode::Auto, [Device::cpu(0)]);
    let work = |_| Ok(|_: &[Task], batch: &[Work]| calculate(batch));
    fresh()
        .serve(
            queue,
            mode,
            &devices,
            2,
            Duration::ZERO,
            work,
            |_, _| true,
            |_| {},
        )
        .unwrap();
    assert_eq!(good.recv().unwrap().map(|r| r.len()), Ok(1));
    assert_eq!(bad.recv().unwrap().err(), Some("invalid task"));
}

#[test]
fn a_long_list_of_tasks_run_again_comes_from_memory() {
    for n in [257, 300, 5000] {
        let tasks: Vec<_> = (0..n).map(|i| leaf(i, 0)).collect();
        let mut m = Manager::new(1, 1 << 23, None);
        for round in 0..3 {
            let stats = m
                .run(
                    Mode::Active,
                    &tasks,
                    &[Device::cpu(0)],
                    |_| Ok(calculate),
                    |_, _| true,
                )
                .unwrap()
                .stats;
            let hits = if round == 0 { 0 } else { n as usize };
            assert_eq!((stats.memory_hits, stats.cpu), (hits, n as usize - hits));
        }
    }
}

/// The decision before it was made cheaper, kept as the reference.
fn old_choose(
    s: &State<'_>,
    job: Job,
    tried: &[usize],
    elapsed: impl Fn(Instant) -> Duration,
) -> Option<usize> {
    let model = s.model;
    let known = !s.auto
        || !tried.is_empty()
        || s.devices
            .iter()
            .filter(|d| d.route == job.preferred)
            .all(|d| model.cost(job, *d).is_some());
    let eligible = |i: usize| {
        !tried.contains(&i)
            && (s.devices[i].route == job.preferred
                || s.active
                    && job.flexible
                    && known
                    && (!s.auto
                        || !tried.is_empty()
                        || model.cost(job, s.devices[i]).is_some()
                        || s.devices.iter().all(|d| d.route != job.preferred)))
    };
    let idle = (0..s.devices.len()).filter(|&i| eligible(i) && s.running[i].is_none());
    let ordinary = idle
        .clone()
        .min_by_key(|&i| s.devices[i].route != job.preferred)?;
    if !s.active {
        return Some(ordinary);
    }

    let mut winner = ordinary;
    let Some(mut best) = model.cost(job, s.devices[winner]) else {
        return Some(ordinary);
    };
    for i in idle {
        if let Some(cost) = model.cost(job, s.devices[i]) {
            if cost < best.mul_f64(0.9) {
                best = cost;
                winner = i;
            }
        }
    }
    // Avoid assigning a slow worker the last chunk if a much faster
    // teammate could finish it sooner, even after its current batch.
    for (i, busy) in s.running.iter().enumerate() {
        if !eligible(i) {
            continue;
        }
        if let Some((running, count, start)) = busy {
            if let (Some(a), Some(b)) = (
                model.cost(*running, s.devices[i]),
                model.cost(job, s.devices[i]),
            ) {
                let wait = a
                    .saturating_mul(*count as u32)
                    .saturating_sub(elapsed(*start));
                let ahead = s.ahead.min(u32::MAX as usize);
                if wait.saturating_add(b.saturating_mul(ahead as u32)) < best.mul_f64(0.9) {
                    return None;
                }
            }
        }
    }
    Some(winner)
}

#[test]
fn cheaper_device_choice_decides_as_before() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut below = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let now = Instant::now();
    let times = [1, 2, 10, 11, 100].map(Duration::from_millis);
    let mut seen = [0; 8];
    for _ in 0..30_000 {
        let jobs: Vec<_> = (0..4)
            .map(|i| {
                let mut job = leaf(i, 0).job;
                job.class = below(2) as u64;
                job.rows = 1 + below(2);
                job.flexible = below(5) > 0;
                job.preferred = [Route::Cpu, Route::Gpu][usize::from(below(4) == 0)];
                job
            })
            .collect();
        let devices: Vec<_> = (0..1 + below(5))
            .map(|i| [Device::cpu(i), Device::gpu(i)][usize::from(below(3) == 0)])
            .collect();
        let mut model = Model::open(0, None);
        for &job in &jobs {
            for &d in &devices {
                if below(3) > 0 {
                    let time = times[below(5)];
                    for _ in 0..2 + below(3) {
                        model.record(job, d, time);
                    }
                }
            }
        }
        let all_busy = below(8) == 0;
        let running: Vec<_> = devices
            .iter()
            .map(|_| (all_busy || below(2) == 0).then(|| (jobs[below(4)], 1 + below(3), now)))
            .collect();
        let tried: Vec<Vec<usize>> = (0..8)
            .map(|_| (0..devices.len()).filter(|_| below(8) == 0).collect())
            .collect();
        let (active, auto) = [(false, false), (true, false), (true, true)][below(3)];
        let ahead = [0, 1, 2, 3, 1000, usize::MAX][below(6)];
        let mut state = State {
            model: &model,
            devices: &devices,
            running: &running,
            active,
            auto,
            ahead,
        };
        let waited = times[below(5)] * below(3) as u32;
        let elapsed = |_| waited;
        let queue: Vec<_> = tried.iter().map(|t| (jobs[below(4)], &t[..])).collect();
        for &(job, tried) in &queue {
            let old = old_choose(&state, job, tried, elapsed);
            assert_eq!(state.choose(job, tried, elapsed), old);
            let preferred = |d: &Device| d.route == job.preferred;
            seen[0] += usize::from(all_busy);
            seen[1] += usize::from(!tried.is_empty() && old.is_some());
            seen[2] += usize::from(!active && old.is_some());
            seen[3] += usize::from(old.is_some_and(|w| auto && !preferred(&devices[w])));
            seen[4] += usize::from(
                auto && tried.is_empty()
                    && devices
                        .iter()
                        .any(|d| preferred(d) && model.cost(job, *d).is_none()),
            );
            seen[5] += usize::from(old.is_some() && !devices.iter().any(preferred));
            let first_idle = (0..devices.len())
                .filter(|&i| running[i].is_none() && !tried.contains(&i))
                .min_by_key(|&i| !preferred(&devices[i]));
            seen[6] += usize::from(old.is_some() && old != first_idle);
            // Refused only because a busy teammate would be done sooner.
            if old.is_none() {
                state.ahead = usize::MAX;
                seen[7] += usize::from(old_choose(&state, job, tried, elapsed).is_some());
                state.ahead = ahead;
            }
        }
        let expected = queue
            .iter()
            .enumerate()
            .find_map(|(i, &(job, t))| old_choose(&state, job, t, elapsed).map(|w| (i, w)));
        assert_eq!(state.first(queue.iter().copied(), elapsed), expected);
    }
    // Every branch of the decision was reached often enough to count.
    assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
}

#[test]
fn waiting_tasks_are_judged_once_for_each_kind_and_not_while_all_devices_work() {
    let kinds: Vec<_> = (1..4)
        .map(|rows| {
            let mut job = leaf(0, 0).job;
            job.rows = rows;
            job
        })
        .collect();
    let devices = [Device::cpu(0), Device::cpu(1)];
    let mut model = Model::open(0, None);
    for &job in &kinds {
        for (d, ms) in devices.iter().zip([1, 100]) {
            for _ in 0..4 {
                model.record(job, *d, Duration::from_millis(ms));
            }
        }
    }
    let busy = Some((kinds[0], 1, Instant::now()));
    // With the fast device busy, the tasks wait for it: each judgement reads its clock.
    for (running, seen, judged) in [([busy, None], 4000, 3), ([busy, busy], 0, 0)] {
        let state = State {
            model: &model,
            devices: &devices,
            running: &running,
            active: true,
            auto: true,
            ahead: 1,
        };
        let (tasks, clocks) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        let queue = (0..4000).map(|i| (kinds[i % 3], &[][..]));
        let first = state.first(queue.inspect(|_| tasks.set(tasks.get() + 1)), |_| {
            clocks.set(clocks.get() + 1);
            Duration::ZERO
        });
        assert_eq!((first, tasks.get(), clocks.get()), (None, seen, judged));
    }
}

#[test]
fn serve_refuses_unusable_resources_before_it_receives() {
    let nothing = |_| Ok(|_: &[Task], batch: &[Work]| calculate(batch));
    let cpu = Device::cpu(0);
    for (devices, supervisors, batch) in [
        (&[] as &[Device], 1, 1),
        (&[cpu, cpu], 1, 1),
        (&[cpu], 0, 1),
        (&[cpu], 1, 0),
    ] {
        // No request ever arrives: an empty queue must not turn these into success.
        let (department, queue) = inbox(1);
        drop(department);
        let mut manager = fresh();
        (manager.max_supervisors, manager.max_batch) = (supervisors, batch);
        let served = manager.serve(
            queue,
            Mode::Auto,
            devices,
            1,
            Duration::ZERO,
            nothing,
            |_, _| true,
            |_| {},
        );
        assert_eq!(served, Err("invalid or duplicate resources"));
    }
}

#[test]
fn minus_zero_tolerance_is_the_same_task_and_cost() {
    let [mut plus, mut minus] = [leaf(0, 1), leaf(0, 2)];
    (plus.job.tolerance, minus.job.tolerance) = (0.0, -0.0);
    let plan = Plan::new(&[plus.clone(), minus.clone()], Mode::Active).unwrap();
    assert_eq!((plan.repeats, plan.nodes.len()), (1, 1));
    let mut model = Model::open(0, None);
    for _ in 0..3 {
        model.record(plus.job, Device::cpu(0), Duration::from_millis(1));
    }
    assert!(model.cost(minus.job, Device::cpu(0)).is_some());
}
