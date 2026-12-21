//! Persistent spin-then-park worker pool for the parallel BLIS driver: `cpus() - 1` workers, the caller is
//! participant 0. Work is pulled from the job's own atomics, so any participant count is correct.
use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};
type Job = *const (dyn Fn() + Sync);
struct Pool {
    epoch: AtomicU64, // (job counter << 16) | participants; changed only by the caller holding `busy`
    job: UnsafeCell<Option<Job>>, // written only while every worker that reads it has finished (see `run`)
    done: AtomicUsize, // workers that finished the current job
    sleepers: AtomicUsize, // workers parked (or about to park) on `cv`
    busy: Mutex<()>, park: Mutex<()>, cv: Condvar,
    panics: Mutex<Vec<Box<dyn Any + Send>>>,
}
// SAFETY: `job` is written only by the `busy` holder before its SeqCst epoch bump and read only by workers after an
// Acquire load of that epoch, never while a reader of the previous job is still running; all else is sync types.
unsafe impl Sync for Pool {}
static POOL: Pool = Pool { epoch: AtomicU64::new(0), job: UnsafeCell::new(None), done: AtomicUsize::new(0),
    sleepers: AtomicUsize::new(0), busy: Mutex::new(()), park: Mutex::new(()), cv: Condvar::new(), panics: Mutex::new(Vec::new()) };
static WORKERS: OnceLock<usize> = OnceLock::new();
const SPIN: Duration = Duration::from_micros(100);
thread_local!(static IN_JOB: Cell<bool> = const { Cell::new(false) }); // true while this thread runs a job closure
struct InJob(bool); // sets IN_JOB while alive; drop (also on unwind) restores the previous value
impl InJob { fn enter() -> Self { InJob(IN_JOB.replace(true)) } }
impl Drop for InJob { fn drop(&mut self) { IN_JOB.set(self.0) } }
/// `available_parallelism()`, lowered to the first positive integer among `BISMUTH_NUM_THREADS` and
/// `OMP_NUM_THREADS` (first entry of a list). Read once (OnceLock). It bounds both the participants of a job
/// and the workers ever spawned.
fn cpus() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| cap(["BISMUTH_NUM_THREADS", "OMP_NUM_THREADS"].map(|k| std::env::var(k).ok()), std::thread::available_parallelism().map_or(1, |t| t.get())))
}
fn cap(limits: [Option<String>; 2], all: usize) -> usize {
    limits.iter().flatten().find_map(|v| v.split(',').next()?.trim().parse::<usize>().ok().filter(|&n| n > 0)).map_or(all, |n| n.min(all))
}
/// Threads to use for parallel work: 1 inside a job (nested calls run serially on their thread), else `cpus()`.
pub(crate) fn threads() -> usize { if IN_JOB.get() { 1 } else { cpus() } }
/// Worker `i` runs every job whose participant count exceeds `i + 1`, spinning ~100 us between jobs, then parking.
fn worker(i: usize) {
    let (mut seen, mut last) = (0, Instant::now()); // 0: the epoch before the first publish (spawns precede it)
    loop {
        let e = POOL.epoch.load(Acquire);
        if e != seen {
            seen = e;
            if i + 1 < (e & 0xFFFF) as usize {
                // SAFETY: the Acquire load saw the epoch published after `job` was set; `run` keeps `f` alive (and
                // `job` unchanged) until `done` counts this worker, which happens only after its last use of `f`.
                let f = unsafe { &*(*POOL.job.get()).unwrap() };
                let _j = InJob::enter(); // until this job's bookkeeping ends
                // Never drop a panic payload before signaling completion. Its
                // destructor may itself panic, stranding the waiting caller.
                if let Err(p) = catch_unwind(AssertUnwindSafe(f)) { POOL.panics.lock().unwrap().push(p); }
                POOL.done.fetch_add(1, Release);
            }
            last = Instant::now();
        } else if last.elapsed() < SPIN {
            std::hint::spin_loop();
        } else {
            let mut g = POOL.park.lock().unwrap();
            POOL.sleepers.fetch_add(1, SeqCst); // then re-check: `run` bumps the epoch, then reads `sleepers` (SeqCst)
            while POOL.epoch.load(SeqCst) == seen { g = POOL.cv.wait(g).unwrap(); }
            POOL.sleepers.fetch_sub(1, SeqCst);
        }
    }
}
/// Runs `f` once on each of `threads` participants (the caller is one of them) and returns when all have
/// returned. `f` pulls its work from shared atomics, so correctness never depends on how many participants run.
pub(crate) fn run(threads: usize, f: &(dyn Fn() + Sync)) {
    if IN_JOB.get() { return f() }
    let spawn = || (0..(cpus()-1).min(65534)).take_while(|&i| std::thread::Builder::new().spawn(move || worker(i)).is_ok()).count();
    let p = if threads > 1 { threads.min(*WORKERS.get_or_init(spawn) + 1) } else { 1 };
    let busy = if p > 1 { POOL.busy.try_lock().ok() } else { None };
    let Some(busy) = busy else { let _j = InJob::enter(); return f() }; // one participant, or another caller owns the pool
    // SAFETY: only the `busy` holder writes `job`, and every worker of the previous job was counted in `done`
    // before that `run` returned. Erasing the lifetime is sound because this `run` neither returns nor unwinds
    // until `done` reaches p - 1, and workers skipped by the participant count never read `job`.
    unsafe { *POOL.job.get() = Some(std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(f) as Job) };
    POOL.done.store(0, Relaxed);
    POOL.epoch.store(((POOL.epoch.load(Relaxed) >> 16) + 1) << 16 | p as u64, SeqCst);
    if POOL.sleepers.load(SeqCst) > 0 { let _g = POOL.park.lock().unwrap(); POOL.cv.notify_all(); }
    let mine = { let _j = InJob::enter(); catch_unwind(AssertUnwindSafe(f)) };
    let mut spins = 0u32;
    while POOL.done.load(Acquire) < p - 1 {
        if spins < 1 << 14 { spins += 1; std::hint::spin_loop() } else { std::thread::yield_now() }
    }
    let mut errors = std::mem::take(&mut *POOL.panics.lock().unwrap());
    drop(busy);
    if let Some(first) = mine.err().or_else(|| (!errors.is_empty()).then(|| errors.swap_remove(0))) {
        // Every worker has joined. Dispose of secondary payloads outside the
        // locks and suppress a second unwind from a pathological destructor.
        for other in errors {
            if let Err(nested) = catch_unwind(AssertUnwindSafe(|| drop(other))) { std::mem::forget(nested) }
        }
        resume_unwind(first)
    }
}
/// Runs `f` on the caller and every already-spawned pool worker (blocking until active work finishes).
pub(crate) fn for_each_worker(f: &(dyn Fn() + Sync)) {
    if IN_JOB.get() { return f() }
    let busy = POOL.busy.lock().unwrap_or_else(|e| e.into_inner());
    let p = WORKERS.get().copied().unwrap_or(0) + 1;
    if p <= 1 { let _j = InJob::enter(); f(); return }
    // SAFETY: `busy` is held exclusively; `job` stays alive until `POOL.done` reaches `p - 1`.
    unsafe { *POOL.job.get() = Some(std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(f) as Job) };
    POOL.done.store(0, Relaxed);
    POOL.epoch.store(((POOL.epoch.load(Relaxed) >> 16) + 1) << 16 | p as u64, SeqCst);
    if POOL.sleepers.load(SeqCst) > 0 { let _g = POOL.park.lock().unwrap(); POOL.cv.notify_all(); }
    let mine = { let _j = InJob::enter(); catch_unwind(AssertUnwindSafe(f)) };
    while POOL.done.load(Acquire) < p - 1 { std::thread::yield_now() }
    let errors = std::mem::take(&mut *POOL.panics.lock().unwrap_or_else(|e| e.into_inner()));
    drop(busy);
    if let Err(p) = mine { if let Err(n) = catch_unwind(AssertUnwindSafe(|| drop(p))) { std::mem::forget(n) } }
    for other in errors { if let Err(n) = catch_unwind(AssertUnwindSafe(|| drop(other))) { std::mem::forget(n) } }
}

#[test]
fn thread_cap_from_environment() {
    let c = |b: Option<&str>, o: Option<&str>| cap([b, o].map(|v| v.map(String::from)), 8);
    assert_eq!([c(None, None), c(Some(" 2\n"), Some("6")), c(Some("64"), None), c(None, Some("4,2"))], [8, 2, 8, 4]);
    assert_eq!([c(Some("0"), Some("3")), c(Some("-1"), Some("all")), c(Some("all"), Some(" 5 "))], [3, 8, 5]);
    // The limit is read once per process, so check its effect in a child that starts with the variable set.
    if std::env::var_os("BISMUTH_POOL_CAP_CHILD").is_none() {
        let run = std::process::Command::new(std::env::current_exe().unwrap()).arg("thread_cap_from_environment")
            .env("BISMUTH_POOL_CAP_CHILD", "1").env("BISMUTH_NUM_THREADS", "2").env("OMP_NUM_THREADS", "5").output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stdout));
        return;
    }
    let calls = AtomicUsize::new(0);
    run(8, &|| { calls.fetch_add(1, Relaxed); });
    assert!(threads() <= 2 && calls.load(Relaxed) <= 2 && WORKERS.get().copied().unwrap_or(0) <= 1);
}

#[test]
fn nested_and_panicking_jobs() {
    // The global pool can be busy in another test. Isolate the failure
    // case so that the parallel branch cannot silently run on one caller.
    if std::env::var_os("BISMUTH_POOL_TEST_CHILD").is_none() {
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("nested_and_panicking_jobs").env("BISMUTH_POOL_TEST_CHILD", "1").output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stdout));
        return;
    }
    let calls = AtomicUsize::new(0);
    run(1, &|| run(4, &|| { calls.fetch_add(1, Relaxed); }));
    assert_eq!(calls.load(Relaxed), 1);
    calls.store(0, Relaxed);
    run(4, &|| { calls.fetch_add(1, Relaxed); });
    let count = calls.swap(0, Relaxed);
    if count == 1 { return } // Single allowed CPU or no spawned workers.
    struct Bomb;
    impl Drop for Bomb { fn drop(&mut self) { panic!("secondary payload") } }
    let me = std::thread::current().id();
    let failure = catch_unwind(|| run(4, &|| {
        calls.fetch_add(1, Relaxed);
        if std::thread::current().id() == me { panic!("primary") }
        std::panic::panic_any(Bomb);
    })).unwrap_err();
    assert_eq!(failure.downcast_ref::<&str>(), Some(&"primary"));
    assert_eq!(calls.swap(0, Relaxed), count);
    run(4, &|| { calls.fetch_add(1, Relaxed); });
    assert_eq!(calls.load(Relaxed), count);
}
