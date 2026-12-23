//! Persistent spin-then-park worker pool for the parallel BLIS driver: `cpus() - 1` workers, the caller is
//! participant 0. Work is pulled from the job's own atomics, so any participant count is correct.
use std::any::Any;
use std::cell::{Cell, RefCell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread::{JoinHandle, LocalKey};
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
static WORKERS: OnceLock<Vec<JoinHandle<()>>> = OnceLock::new();
const SPIN: Duration = Duration::from_micros(100);
thread_local!(static IN_JOB: Cell<bool> = const { Cell::new(false) }); // true while this thread runs a job closure
struct InJob(bool); // sets IN_JOB while alive; drop (also on unwind) restores the previous value
impl InJob { fn enter() -> Self { InJob(IN_JOB.replace(true)) } }
impl Drop for InJob { fn drop(&mut self) { IN_JOB.set(self.0) } }
/// Lends out this thread's scratch. A reentrant call from its scheduler gets fresh memory, and so does a call after the
/// thread gave its scratch back: `atexit` handlers and destructors of static C++ objects run that late.
pub(crate) fn with_scratch<S: Default + 'static, R>(
    key: &'static LocalKey<RefCell<S>>, use_scratch: impl FnOnce(&mut S) -> R,
) -> R {
    let mut scratch = key.try_with(RefCell::take).unwrap_or_default();
    let out = use_scratch(&mut scratch);
    let _ = key.try_with(|cell| cell.replace(scratch));
    out
}
fn first_env_limit(names: &[&str]) -> Option<usize> {
    names.iter().find_map(|name| {
        let value = std::env::var(name).ok()?;
        value.split(',').next()?.trim().parse::<usize>().ok().filter(|&n| n > 0)
    })
}

struct Limits {
    hard: usize,
    #[cfg(feature = "capi")]
    initial: usize,
}

fn limits() -> &'static Limits {
    static LIMITS: OnceLock<Limits> = OnceLock::new();
    LIMITS.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        // These settings cap both worker creation and dispatch, including custom C schedulers.
        let explicit = first_env_limit(&["BISMUTH_NUM_THREADS", "OMP_NUM_THREADS"]);
        let hard = explicit.unwrap_or(available).min(available);
        #[cfg(feature = "capi")]
        let initial = explicit.or_else(|| first_env_limit(&[
            "OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "GOTO_NUM_THREADS",
        ])).unwrap_or(hard).min(hard);
        Limits {
            hard,
            #[cfg(feature = "capi")]
            initial,
        }
    })
}

fn cpus() -> usize {
    limits().hard
}
fn workers() -> &'static [JoinHandle<()>] {
    WORKERS.get_or_init(|| {
        let mut workers = Vec::new();
        for i in 0..(cpus() - 1).min(65534) {
            let Ok(handle) = std::thread::Builder::new().spawn(move || worker(i)) else { break };
            workers.push(handle);
        }
        workers
    })
}
/// Threads to use for parallel work: 1 inside a job (nested calls run serially on their thread).
pub(crate) fn threads() -> usize {
    if IN_JOB.get() { return 1 }
    #[cfg(feature = "capi")]
    { capi::limit() }
    #[cfg(not(feature = "capi"))]
    { cpus() }
}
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
    Dispatch::current().run(threads, f);
}

/// Snapshot the backend when an algorithm must pick scratch storage before scheduling jobs.
pub(crate) struct Dispatch {
    #[cfg(feature = "capi")]
    callback: Option<callback::Callback>,
}

impl Dispatch {
    pub(crate) fn current() -> Self {
        Self {
            #[cfg(feature = "capi")]
            callback: callback::get(),
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn custom(&self) -> bool {
        #[cfg(feature = "capi")]
        { self.callback.is_some() && !IN_JOB.get() }
        #[cfg(not(feature = "capi"))]
        { false }
    }

    pub(crate) fn run(&self, threads: usize, f: &(dyn Fn() + Sync)) {
        if IN_JOB.get() { return f() }
        #[cfg(feature = "capi")]
        {
            let threads = threads.min(capi::limit());
            if let Some(callback) = self.callback.filter(|_| threads > 1) {
                return callback::run(callback, threads, f);
            }
            run_native(threads, f);
        }
        #[cfg(not(feature = "capi"))]
        run_native(threads, f);
    }
}

fn run_native(threads: usize, f: &(dyn Fn() + Sync)) {
    let p = if threads > 1 { threads.min(workers().len() + 1) } else { 1 };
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
    let errors = std::mem::take(&mut *POOL.panics.lock().unwrap());
    drop(busy);
    finish_job(mine.err(), errors);
}

fn finish_job(primary: Option<Box<dyn Any + Send>>, mut errors: Vec<Box<dyn Any + Send>>) {
    if let Some(first) = primary.or_else(|| (!errors.is_empty()).then(|| errors.swap_remove(0))) {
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
    let p = WORKERS.get().map_or(1, |workers| workers.len() + 1);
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

#[cfg(all(feature = "capi", target_os = "linux"))]
mod affinity;
#[cfg(feature = "capi")]
mod callback;
#[cfg(feature = "capi")]
pub(crate) mod cancel;

#[cfg(feature = "capi")]
#[allow(clippy::manual_c_str_literals)] // C-string literals do not parse in the bare rustc build (edition 2015).
mod capi {
    use super::{cpus, limits, AtomicUsize, OnceLock, Relaxed};
    use std::ffi::{c_char, c_int};

    fn max_threads() -> usize { cpus().min(u16::MAX as usize) }

    fn configured_limit() -> &'static AtomicUsize {
        static LIMIT: OnceLock<AtomicUsize> = OnceLock::new();
        LIMIT.get_or_init(|| AtomicUsize::new(limits().initial.min(max_threads())))
    }

    pub(super) fn limit() -> usize { configured_limit().load(Relaxed) }

    #[no_mangle]
    pub extern "C" fn openblas_set_num_threads_local(threads: c_int) -> c_int {
        if threads <= 0 { return limit() as c_int }
        let next = (threads as usize).min(max_threads());
        configured_limit().swap(next, Relaxed) as c_int
    }

    #[no_mangle]
    pub extern "C" fn openblas_set_num_threads(threads: c_int) {
        openblas_set_num_threads_local(threads);
    }

    #[no_mangle]
    pub extern "C" fn goto_set_num_threads(threads: c_int) {
        openblas_set_num_threads(threads);
    }

    #[no_mangle]
    pub unsafe extern "C" fn openblas_set_num_threads_(threads: *const c_int) {
        if !threads.is_null() {
            // SAFETY: Fortran callers pass a readable LP64 integer by reference.
            openblas_set_num_threads(unsafe { *threads });
        }
    }

    #[no_mangle]
    pub extern "C" fn openblas_get_num_threads() -> c_int { limit() as c_int }
    #[no_mangle]
    pub extern "C" fn openblas_get_num_threads_() -> c_int { openblas_get_num_threads() }
    #[no_mangle]
    pub extern "C" fn openblas_get_num_procs() -> c_int { cpus().min(c_int::MAX as usize) as c_int }
    #[no_mangle]
    pub extern "C" fn openblas_get_num_procs_() -> c_int { openblas_get_num_procs() }

    // OpenBLAS's enum value 1 denotes native threads, not OpenMP.
    #[no_mangle]
    pub extern "C" fn openblas_get_parallel() -> c_int { 1 }
    #[no_mangle]
    pub extern "C" fn openblas_get_parallel_() -> c_int { openblas_get_parallel() }

    #[no_mangle]
    pub extern "C" fn openblas_get_config() -> *const c_char {
        #[cfg(feature = "ilp64")]
        { b"Bismuth Rust native thread pool ILP64 USE64BITINT\0".as_ptr().cast() }
        #[cfg(not(feature = "ilp64"))]
        { b"Bismuth Rust native thread pool LP64\0".as_ptr().cast() }
    }

    #[no_mangle]
    pub extern "C" fn openblas_get_corename() -> *const c_char { b"Bismuth\0".as_ptr().cast() }
}

#[test]
fn thread_cap_from_environment() {
    // The limit is read once per process, so check its effect in a child that starts with the variable set.
    let Ok(case) = std::env::var("BISMUTH_POOL_CAP_CHILD") else {
        for (case, bismuth, omp) in [("bismuth", " 2 ", "1"), ("omp", "0", "2,5"), ("default", "-1", "all")] {
            let run = std::process::Command::new(std::env::current_exe().unwrap()).arg("thread_cap_from_environment")
                .env("BISMUTH_POOL_CAP_CHILD", case).env("BISMUTH_NUM_THREADS", bismuth).env("OMP_NUM_THREADS", omp)
                .env("OPENBLAS_NUM_THREADS", "1").env("OPENBLAS_DEFAULT_NUM_THREADS", "3").env("GOTO_NUM_THREADS", "4")
                .output().unwrap();
            assert!(run.status.success(), "{case}: {}", String::from_utf8_lossy(&run.stdout));
        }
        return;
    };
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    if case == "default" {
        #[cfg(not(feature = "capi"))]
        assert_eq!(threads(), available);
        #[cfg(feature = "capi")]
        {
            assert_eq!(threads(), 1);
            assert_eq!(capi::openblas_set_num_threads_local(2), 1);
            assert_eq!(threads(), available.min(2));
        }
        return;
    }
    let expected = available.min(2);
    assert_eq!(threads(), expected);
    #[cfg(feature = "capi")]
    {
        capi::openblas_set_num_threads(8);
        assert_eq!(threads(), expected);
    }
    let calls = AtomicUsize::new(0);
    run(8, &|| { calls.fetch_add(1, Relaxed); });
    assert_eq!(calls.load(Relaxed), expected);
    assert_eq!(WORKERS.get().map_or(0, Vec::len), expected - 1);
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
