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

/// The list that was searched from end to end, with its limit of entries.
#[derive(Default)]
struct List {
    ready: std::collections::VecDeque<(Key, Arc<MesonTable>)>,
    bytes: usize,
}

impl List {
    fn take(&mut self, key: Key) -> Option<Arc<MesonTable>> {
        let i = self.ready.iter().position(|(k, _)| *k == key)?;
        let (_, answer) = self.ready.remove(i).unwrap();
        self.bytes -= answer.view().2.len() * 16;
        Some(answer)
    }
    fn push(&mut self, key: Key, answer: Arc<MesonTable>) {
        self.bytes += answer.view().2.len() * 16;
        self.ready.push_back((key, answer));
    }
    fn retain(&mut self, key: Key, answer: Arc<MesonTable>, limit: usize) {
        let size = answer.view().2.len() * 16;
        if size > limit {
            return;
        }
        while self.bytes > limit - size || self.ready.len() >= 256.max(limit / 1024) {
            let (_, old) = self.ready.pop_front().unwrap();
            self.bytes -= old.view().2.len() * 16;
        }
        self.push(key, answer);
    }
}

fn sized(k: usize, cols: usize) -> Job {
    let mut id = [0; 32];
    id[..8].copy_from_slice(&(k as u64).to_le_bytes());
    Job { id, cols, ..job(0) }
}

fn table(j: Job) -> Arc<MesonTable> {
    Arc::new(MesonTable::from_checked(j.id, j.rows, j.cols, vec![[1., 0.]; j.cols]).unwrap())
}

#[test]
fn evicts_and_reuses_exactly_like_the_searched_list() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    // Byte budgets that evict early, and budgets where the 256 entries do.
    for round in 0..400 {
        let full = round % 20 == 0;
        let (limit, keys, steps) = if full {
            (1 << 18, 400, 3000)
        } else {
            (random(600), 1 + random(30), 400)
        };
        let mut new = Register::default();
        let mut old = List::default();
        for _ in 0..steps {
            let k = random(keys);
            // The size belongs to the identity, so one key has one size.
            let j = sized(k, 1 + k % if full { 3 } else { 7 });
            let key = j.key();
            match random(if full { 8 } else { 4 }) {
                // A submission that finds its answer.
                0 => match (new.reuse(key), old.take(key)) {
                    (Some(a), Some(b)) => {
                        assert!(Arc::ptr_eq(&a, &b));
                        old.push(key, b);
                    }
                    (a, b) => assert!(a.is_none() && b.is_none()),
                },
                // The manager takes an answer out and may give it back later.
                1 => match (new.take(&key), old.take(key)) {
                    (Some(a), Some(b)) => assert!(Arc::ptr_eq(&a, &b)),
                    (a, b) => assert!(a.is_none() && b.is_none()),
                },
                // Both callers retain only a key that is absent.
                _ => {
                    if !new.ready.entries.contains_key(&key) {
                        let answer = table(j);
                        new.retain(j, answer.clone(), limit);
                        old.retain(key, answer, limit);
                    }
                }
            }
            assert_eq!(new.bytes, old.bytes);
            assert_eq!(new.ready.entries.len(), old.ready.len());
            assert_eq!(new.ready.order.len(), old.ready.len());
        }
        for ((_, key), (want, answer)) in new.ready.order.iter().zip(&old.ready) {
            assert!(key == want);
            assert!(Arc::ptr_eq(&new.ready.entries[key].1, answer));
        }
    }
}

#[test]
fn the_budget_and_not_256_limits_the_retained_entries() {
    for (limit, most) in [(1 << 13, 256), (1 << 20, 1024), (8 << 20, 6000)] {
        let mut r = Register::default();
        for k in 0..6000 {
            r.retain(sized(k, 1), table(sized(k, 1)), limit);
        }
        assert_eq!(r.ready.entries.len(), most.min(limit / 16));
        assert_eq!(r.bytes, 16 * r.ready.entries.len());
        assert!(r.ready.entries.contains_key(&sized(5999, 1).key()));
    }
    for n in [257, 300, 5000] {
        let m = Supervisor::new(n * 1024, None);
        for k in 0..n {
            m.submit(Mode::Active, sized(k, 2), work, valid).unwrap();
        }
        for k in 0..n {
            m.submit(Mode::Active, sized(k, 2), unexpected, valid)
                .unwrap();
        }
    }
}

#[test]
fn minus_zero_tolerance_names_the_same_result() {
    let dir = std::env::temp_dir().join(format!("bi-zero-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for (first, second) in [(0.0, -0.0), (-0.0, 0.0)] {
        let id = 40 + u8::from(f64::is_sign_negative(first));
        let [a, b] = [first, second].map(|tolerance| Job {
            tolerance,
            ..job(id)
        });
        assert_eq!(a.key(), b.key());
        let memory = Supervisor::new(32, None);
        memory.submit(Mode::Active, a, work, valid).unwrap();
        memory.submit(Mode::Active, b, unexpected, valid).unwrap();
        let disk = || Supervisor::new(0, Some(dir.clone()));
        disk().submit(Mode::Active, a, work, valid).unwrap();
        disk().submit(Mode::Active, b, unexpected, valid).unwrap();
    }
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn atomic_write_takes_a_bare_file_name() {
    let name = format!("bi-bare-{}.tmp", std::process::id());
    let written = storage::atomic_write(std::path::Path::new(&name), &[b"ab", b"c"]);
    let read = fs::read(&name);
    let _ = fs::remove_file(&name);
    written.unwrap();
    assert_eq!(read.unwrap(), b"abc");
}

#[test]
fn another_supervisor_may_be_called_from_a_worker_but_not_the_same_one() {
    let [a, b] = [(); 2].map(|_| Supervisor::new(0, None));
    let outer = a.submit(
        Mode::Active,
        job(50),
        |route| {
            let inner = b.submit(
                Mode::Active,
                job(51),
                |route| {
                    for busy in [&a, &b] {
                        let again = busy.submit(Mode::Active, job(52), unexpected, valid);
                        assert_eq!(again.err(), Some("recursive submission"));
                    }
                    work(route)
                },
                valid,
            );
            assert!(inner.is_ok());
            assert!(b.submit(Mode::Active, job(53), work, valid).is_ok());
            work(route)
        },
        valid,
    );
    assert!(outer.is_ok());
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        a.submit(Mode::Observe, job(54), |_| panic!("worker"), valid)
    }));
    assert!(panicked.is_err());
    assert!(a.submit(Mode::Active, job(55), work, valid).is_ok());
}

struct FakeSeries {
    rows: usize,
    residual: f64,
    calls: usize,
}

/// Stands in for dirac_gpu_distill_series: ctx is a FakeSeries, every output is zero and the call succeeds.
unsafe extern "C" fn fake_series(
    ctx: *mut std::ffi::c_void,
    count: i32,
    _: *const i32,
    _: i32,
    _: i32,
    _: i32,
    _: f64,
    _: i32,
    _: *const f64,
    outputs: *const *mut f64,
    _: i32,
    _: u64,
    stats: *mut distill::Stats,
) -> i32 {
    // SAFETY: the test passes a live FakeSeries as ctx, and Series::submit passes `count` outputs of `rows`
    // complex numbers each and a live Stats.
    unsafe {
        let fake = &mut *ctx.cast::<FakeSeries>();
        fake.calls += 1;
        for i in 0..count as usize {
            std::ptr::write_bytes(*outputs.add(i), 0, 2 * fake.rows);
        }
        (*stats).worst_residual = fake.residual;
    }
    0
}

#[test]
fn gpu_series_refuses_a_null_context_a_negative_residual_and_no_starts() {
    use crate::dirac::{distill::DistillationBasis, op::DiracOp, GaugeField, Lattice};
    let field = GaugeField::thermalized(Lattice::new([4, 2, 2, 2]), 5.8, 2, 77);
    let basis = DistillationBasis::random_orthonormal(&field.lat, 1, 111)
        .vecs
        .concat();
    let op = DiracOp::new(&field, 0.15, 1.769);
    let series = distill::Series {
        op: &op,
        starts: &[0],
        basis: &basis,
        vectors: 1,
        batch: 4,
        iterations: 1,
    };
    let run = |series: &distill::Series<'_>, residual: f64, null: bool| {
        let mut fake = FakeSeries {
            rows: 4 * 4 * 4,
            residual,
            calls: 0,
        };
        let ctx = if null {
            std::ptr::null_mut()
        } else {
            std::ptr::from_mut(&mut fake).cast()
        };
        // SAFETY: fake_series matches the signature, and ctx is null or outlives the worker.
        let mut gpu = unsafe { distill::Cuda::new(&op, ctx, fake_series) };
        let job = Job {
            preferred: Route::Gpu,
            ..job(60)
        };
        let supervisor = Supervisor::new(0, None);
        let answer = series.submit(&supervisor, Mode::Observe, job, Some(&mut gpu), |_| true);
        (answer.err(), fake.calls)
    };
    assert_eq!(run(&series, 0.0, false), (None, 1));
    assert_eq!(run(&series, -1.0, false), (Some("GPU solve failed"), 1));
    assert_eq!(run(&series, 0.0, true), (Some("missing GPU context"), 0));
    let none = distill::Series {
        starts: &[],
        ..series
    };
    assert_eq!(run(&none, 0.0, false), (Some("invalid series"), 0));
}
