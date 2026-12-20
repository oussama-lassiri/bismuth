use super::*;
use std::fs;
use std::thread;

fn job(id: u8) -> Job {
    Job {
        id: [id; 32],
        rows: 1,
        cols: 2,
        tolerance: 1e-10,
        class: 1,
        preferred: Route::Cpu,
        flexible: false,
    }
}

fn work(_: Route) -> Result<Output, &'static str> {
    Ok(Output {
        values: vec![[1., 0.], [2., 0.]],
        transferred: 7,
    })
}
fn unexpected(_: Route) -> Result<Output, &'static str> {
    panic!("unexpected work")
}
fn valid(x: &[[f64; 2]]) -> bool {
    x == [[1., 0.], [2., 0.]]
}

#[test]
fn learns_only_from_sufficient_matching_verified_samples() {
    let m = Supervisor::new(32, None);
    for preferred in [Route::Cpu, Route::Gpu] {
        for k in 0..3 {
            let j = Job {
                preferred,
                ..job(k)
            };
            m.submit(Mode::Auto, j, work, valid).unwrap();
            let mut r = m.register.lock().unwrap();
            let e = r.events.back_mut().unwrap();
            assert_eq!(e.mode, Mode::Observe);
            // Replay deterministic cost samples; never rely on scheduler speed.
            e.elapsed = e.queued + Duration::from_secs(if preferred == Route::Gpu { 1 } else { 5 });
        }
    }
    let j = Job {
        flexible: true,
        ..job(7)
    };
    m.submit(
        Mode::Advise,
        j,
        |r| {
            assert_eq!(r, Route::Cpu);
            work(r)
        },
        valid,
    )
    .unwrap();
    assert_eq!(m.events().last().unwrap().suggested, Route::Gpu);
    m.submit(Mode::Advise, j, work, valid).unwrap();
    assert_eq!(m.events().last().unwrap().suggested, Route::Memory);
    m.submit(
        Mode::Auto,
        j,
        |r| {
            assert_eq!(r, Route::Gpu);
            work(r)
        },
        valid,
    )
    .unwrap();
    m.submit(Mode::Auto, j, unexpected, valid).unwrap();
    let other = Job { class: 2, ..job(9) };
    for _ in 0..4 {
        assert!(m.submit(Mode::Auto, other, work, |_| false).is_err());
    }
    assert_eq!(m.events().last().unwrap().mode, Mode::Observe);
    assert_eq!(m.events().last().unwrap().route, Route::Cpu);
}

#[test]
fn bounded_reuse_tolerance_views_and_eviction() {
    let m = Supervisor::new(32, None);
    let j = job(1);
    let first = m.submit(Mode::Active, j, work, valid).unwrap();
    assert!(m.submit(Mode::Active, j, unexpected, |_| false).is_err());
    let strict = Job {
        tolerance: 1e-15,
        ..j
    };
    let second = m.submit(Mode::Active, strict, work, valid).unwrap();
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(
        first.select(&[0], &[1, 0, 1]).unwrap(),
        [[2., 0.], [1., 0.], [2., 0.]]
    );
    let again = m.submit(Mode::Active, j, work, valid).unwrap();
    assert!(!Arc::ptr_eq(&first, &again));
    for _ in 0..300 {
        m.submit(Mode::Active, j, unexpected, valid).unwrap();
    }
    assert_eq!(m.events().len(), HISTORY);
    assert_eq!(m.register.lock().unwrap().bytes, 32);
    let small = Supervisor::new(31, None);
    for _ in 0..2 {
        small.submit(Mode::Active, j, work, valid).unwrap();
    }
    assert!(small.events().iter().all(|e| e.route == Route::Cpu));
}

#[test]
fn disk_restart_and_rejection_of_wrong_incomplete_or_corrupt_work() {
    let dir = std::env::temp_dir().join(format!(
        "bi-supervisor-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let new = || Supervisor::new(0, Some(dir.clone()));
    let j = job(4);
    let file = storage::path(&dir, j.key());
    new().submit(Mode::Advise, j, work, valid).unwrap();
    assert!(!file.exists());
    new().submit(Mode::Active, j, work, valid).unwrap();
    new().submit(Mode::Active, j, unexpected, valid).unwrap();
    let original = fs::read(&file).unwrap();
    let mut damaged = original.clone();
    damaged[51] ^= 1;
    let mut loose = original.clone();
    loose[..8].copy_from_slice(&0.01_f64.to_le_bytes());
    let mut wrong = original[..8].to_vec();
    wrong.extend(
        MesonTable::from_checked([7; 32], 1, 2, work(Route::Cpu).unwrap().values)
            .unwrap()
            .encode(),
    );
    for bytes in [damaged, loose, wrong, original[..31].to_vec()] {
        fs::write(&file, bytes).unwrap();
        let m = new();
        m.submit(Mode::Active, j, work, valid).unwrap();
        assert_eq!(m.events().len(), 2);
        assert!(!m.events()[0].verified);
        assert!(m.events()[1].saved);
        assert_eq!(fs::read(&file).unwrap(), original);
    }
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn concurrent_duplicate_waits_for_inspection_even_without_retention() {
    for case in 0..3 {
        let m = Supervisor::new(0, None);
        let j = job(2);
        thread::scope(|scope| {
            let (send, recv) = std::sync::mpsc::channel();
            let m = &m;
            let leader = scope.spawn(move || {
                m.submit(Mode::Active, j, work, |_| {
                    send.send(()).unwrap();
                    let start = Instant::now();
                    while Arc::strong_count(&m.register.lock().unwrap().pending[&j.key()]) < 2 {
                        assert!(start.elapsed() < Duration::from_secs(5));
                        thread::yield_now();
                    }
                    if case == 2 {
                        panic!("inspector stopped");
                    }
                    case == 0
                })
            });
            recv.recv_timeout(Duration::from_secs(5)).unwrap();
            let follower = m.submit(Mode::Active, j, unexpected, valid);
            let owner = leader.join();
            if case == 0 {
                assert!(Arc::ptr_eq(&owner.unwrap().unwrap(), &follower.unwrap()));
            } else {
                assert!(follower.is_err());
                assert!(owner.is_err() || owner.unwrap().is_err());
            }
            assert_eq!(m.events().last().unwrap().route, Route::Join);
        });
        m.submit(Mode::Active, j, work, valid).unwrap();
    }
}

#[test]
fn devices_can_overlap_and_fallback_checks_every_answer() {
    let m = Supervisor::new(32, None);
    let gpu = Job {
        preferred: Route::Gpu,
        flexible: true,
        ..job(3)
    };
    thread::scope(|scope| {
        let (send, recv) = std::sync::mpsc::channel();
        let (start, wait) = std::sync::mpsc::channel();
        let manager = &m;
        let handle = scope.spawn(move || {
            wait.recv_timeout(Duration::from_secs(5)).unwrap();
            manager.submit(Mode::Active, job(5), work, valid).unwrap();
            send.send(()).unwrap();
        });
        m.submit(
            Mode::Active,
            gpu,
            |r| {
                if r == Route::Gpu {
                    start.send(()).unwrap();
                    recv.recv_timeout(Duration::from_secs(5)).unwrap();
                    return Ok(Output {
                        values: vec![[f64::NAN; 2]; 2],
                        transferred: 0,
                    });
                }
                work(r)
            },
            valid,
        )
        .unwrap();
        handle.join().unwrap();
    });
    let events = m.events();
    assert_eq!(events[1].route, Route::Gpu);
    assert!(!events[1].verified);
    assert_eq!(events[2].route, Route::Cpu);
    let recursive = m.submit(
        Mode::Active,
        job(8),
        |r| {
            assert!(m.submit(Mode::Active, job(8), unexpected, valid).is_err());
            work(r)
        },
        valid,
    );
    assert!(recursive.is_ok());
    let bad = Job {
        rows: usize::MAX,
        ..gpu
    };
    assert!(m.submit(Mode::Active, bad, unexpected, valid).is_err());
}

#[test]
fn deadlines_pull_shared_preparation_ahead_and_failed_dependencies_stop_delivery() {
    let m = Supervisor::new(0, None);
    let stages = [
        Stage {
            needs: &[],
            deadline: None,
        },
        Stage {
            needs: &[],
            deadline: None,
        },
        Stage {
            needs: &[1],
            deadline: None,
        },
        Stage {
            needs: &[1],
            deadline: Some(Instant::now()),
        },
    ];
    let mut order = Vec::new();
    let mut shared = None;
    let reports = m
        .project(&stages, |i, inputs| {
            order.push(i);
            if i >= 2 {
                if let Some(first) = shared.as_ref() {
                    assert!(Arc::ptr_eq(first, &inputs[0]));
                } else {
                    shared = Some(inputs[0].clone());
                }
            }
            m.submit(Mode::Active, job(i as u8), work, valid)
        })
        .unwrap();
    assert_eq!(order, [1, 3, 0, 2]);
    assert_eq!(reports.len(), 3);
    assert_eq!(Arc::strong_count(&shared.unwrap()), 1);
    assert!(m
        .project(&stages, |i, _| {
            assert_eq!(i, 1);
            Err("bad input")
        })
        .is_err());
    assert!(m
        .project(&stages[2..], |_, _| panic!("invalid plan ran"))
        .is_err());
}

#[test]
fn disk_checksum_also_covers_the_requested_tolerance() {
    let mut j = job(9);
    let path = std::env::temp_dir().join(format!("bi-tolerance-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let file = storage::path(&path, j.key());
    Supervisor::new(0, Some(path.clone()))
        .submit(Mode::Active, j, work, valid)
        .unwrap();
    let mut record = fs::read(&file).unwrap();
    // Even when the caller now expects the tampered prefix, the hash must reject it.
    j.tolerance = 0.1;
    record[..8].copy_from_slice(&j.tolerance.to_le_bytes());
    fs::write(&file, record).unwrap();
    assert_eq!(storage::load(&file, j).err(), Some("wrong report digest"));
    fs::remove_dir_all(path).unwrap();
}
