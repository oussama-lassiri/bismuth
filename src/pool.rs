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
/// `available_parallelism()` read once (OnceLock).
fn cpus() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map_or(1, |t| t.get()))
}
thread_local!(static LIMIT: Cell<usize> = const { Cell::new(usize::MAX) });

/// Bound the number of threads participating in Bismuth calls on this thread,
/// including the caller. A nested scope may only lower the bound. Newly spawned
/// application threads have their own scopes. The pool may already have idle
/// workers, and a competing call may run serially. Restored even on unwind.
///
/// # Panics
/// A zero budget is invalid.
pub fn with_max_threads<R>(max: usize, work: impl FnOnce() -> R) -> R {
    assert_ne!(max, 0, "Bismuth requires at least one thread");
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) { LIMIT.set(self.0); }
    }
    let old = LIMIT.get();
    let _reset = Restore(old);
    LIMIT.set(old.min(max));
    work()
}

pub(crate) fn threads() -> usize { if IN_JOB.get() { 1 } else { cpus().min(LIMIT.get()) } }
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
    let threads = threads.min(LIMIT.get());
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

#[test]
fn scoped_thread_limit() {
    let n = threads();
    with_max_threads(1, || {
        assert_eq!(threads(), 1);
        with_max_threads(8, || assert_eq!(threads(), 1));
        assert_eq!(std::thread::spawn(threads).join().unwrap(), n);
        let calls = AtomicUsize::new(0);
        run(8, &|| { calls.fetch_add(1, Relaxed); });
        assert_eq!(calls.load(Relaxed), 1);
    });
    assert!(catch_unwind(|| with_max_threads(1, || panic!("test unwind"))).is_err());
    assert_eq!(threads(), n);
    assert!(catch_unwind(|| with_max_threads(0, || ())).is_err());
}
