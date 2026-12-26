//! Persistent spin-then-park worker pool for the parallel BLIS driver: `cpus() - 1` workers, the caller is
//! participant 0. Work is pulled from the job's own atomics, so any participant count is correct.
use std::any::Any;
use std::cell::{Cell, RefCell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{JoinHandle, LocalKey};
use std::time::{Duration, Instant};
type Job = *const (dyn Fn() + Sync);
/// State that the threads of one process share. A forked child has none of the other threads: workers are missing, and
/// a lock that one of them held stays locked. So each child starts with a new value and leaves the old one alone.
pub(crate) struct PerProcess<T>(AtomicPtr<(usize, T)>);
static FORKS: AtomicUsize = AtomicUsize::new(0);
impl<T> PerProcess<T> { pub(crate) const fn new() -> Self { Self(AtomicPtr::new(std::ptr::null_mut())) } }
impl<T: Default + Sync> std::ops::Deref for PerProcess<T> {
    type Target = T;
    fn deref(&self) -> &T {
        loop {
            let (seen, forks) = (self.0.load(Acquire), FORKS.load(Relaxed));
            // SAFETY: the pointer is null or comes from a box that was published below and is never freed.
            if let Some((_, value)) = unsafe { seen.as_ref() }.filter(|s| s.0 == forks) { return value }
            count_forks();
            let new = Box::into_raw(Box::new((forks, T::default())));
            if self.0.compare_exchange(seen, new, AcqRel, Relaxed).is_err() {
                drop(unsafe { Box::from_raw(new) }); // SAFETY: another thread was faster, so nobody else knows this box.
            }
        }
    }
}
fn count_forks() {
    #[cfg(unix)]
    {
        type Handler = Option<extern "C" fn()>;
        extern "C" { fn pthread_atfork(prepare: Handler, parent: Handler, child: Handler) -> std::ffi::c_int; }
        extern "C" fn child() { FORKS.fetch_add(1, Relaxed); }
        static KNOWN: AtomicUsize = AtomicUsize::new(0);
        // Every thread that comes before the first handler is in place adds its own, because a fork can happen while another
        // thread is still at it. Counting a fork twice does no harm, missing one does.
        // SAFETY: the handler lives as long as this library and only touches an atomic number.
        if KNOWN.load(Acquire) == 0 && unsafe { pthread_atfork(None, None, Some(child)) } == 0 { KNOWN.store(1, Release); }
    }
}
#[derive(Default)]
struct Pool {
    epoch: AtomicU64, // (job counter << 16) | participants; changed only by the caller holding `busy`
    job: UnsafeCell<Option<Job>>, // written only while every worker that reads it has finished (see `run`)
    done: AtomicUsize, // workers that finished the current job
    busy: Mutex<()>,
    panics: Mutex<Vec<Box<dyn Any + Send>>>,
    workers: OnceLock<Vec<Worker>>,
}
struct Worker { handle: JoinHandle<()>, asleep: Arc<AtomicBool> } // `asleep`: parked or about to park
// SAFETY: `job` is written only by the `busy` holder before its SeqCst epoch bump and read only by workers after an
// Acquire load of that epoch, never while a reader of the previous job is still running; all else is sync types.
unsafe impl Sync for Pool {}
static POOL: PerProcess<Pool> = PerProcess::new();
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

struct Limits { // calculated anew in a forked child, which would wait forever for a thread that had only begun
    hard: usize,
    #[cfg(feature = "capi")]
    initial: usize,
}

static LIMITS: PerProcess<Limits> = PerProcess::new();
fn limits() -> &'static Limits { &LIMITS }
impl Default for Limits {
    fn default() -> Self {
        let available = untied(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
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
    }
}

/// The CPUs of the main thread, if the current one is tied to fewer. Such a thread, for example a worker of another
/// library, does not speak for the process, but the workers it starts would inherit its CPUs.
pub(crate) fn main_cpus() -> Option<[u64; 16]> {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn getpid() -> i32;
            fn sched_getaffinity(thread: i32, size: usize, set: *mut u64) -> i32;
        }
        let mut sets = [[0u64; 16]; 2];
        // SAFETY: both calls write at most the 128 bytes given; 0 is the current thread, the process number the main one.
        let known = unsafe { sched_getaffinity(0, 128, sets[0].as_mut_ptr()) == 0 && sched_getaffinity(getpid(), 128, sets[1].as_mut_ptr()) == 0 };
        let [own, main] = sets.map(|s| s.iter().map(|w| w.count_ones()).sum::<u32>());
        if known && main > own { return Some(sets[1]) }
    }
    None
}
/// Runs `f` on a thread with those CPUs, or on this one if it is not tied. The threads that `f` starts inherit them.
fn untied<R: Send>(f: impl Fn() -> R + Sync) -> R {
    #[cfg(target_os = "linux")]
    if let Some(set) = main_cpus() {
        extern "C" { fn sched_setaffinity(thread: i32, size: usize, set: *const u64) -> i32; }
        // SAFETY: the call reads the 128 bytes of `set` and only changes the thread that makes it.
        let widened = || { unsafe { sched_setaffinity(0, 128, set.as_ptr()) }; f() };
        let out = std::thread::scope(|s| std::thread::Builder::new().spawn_scoped(s, widened).ok()?.join().ok());
        if let Some(out) = out { return out }
    }
    f()
}
fn cpus() -> usize {
    limits().hard
}
fn workers() -> &'static [Worker] {
    let pool: &'static Pool = &POOL;
    pool.workers.get_or_init(|| untied(|| {
        let mut workers = Vec::new();
        for i in 0..(cpus() - 1).min(65534) {
            let asleep = Arc::new(AtomicBool::new(false));
            let flag = asleep.clone();
            let Ok(handle) = std::thread::Builder::new().spawn(move || worker(pool, i, &flag)) else { break };
            workers.push(Worker { handle, asleep });
        }
        workers
    }))
}
/// Threads to use for parallel work: 1 inside a job (nested calls run serially on their thread).
pub(crate) fn threads() -> usize {
    if IN_JOB.get() { return 1 }
    #[cfg(feature = "capi")]
    { capi::limit() }
    #[cfg(not(feature = "capi"))]
    { cpus() }
}
/// Worker `i` runs every job whose participant count exceeds `i + 1`, spinning ~100 us after each of them, then parking.
/// Jobs for fewer participants neither wake it nor keep it spinning.
fn worker(pool: &Pool, i: usize, asleep: &AtomicBool) {
    let (mut seen, mut last) = (0, Instant::now()); // 0: the epoch before the first publish (spawns precede it)
    let mine = |e: u64, seen: u64| e != seen && i + 1 < (e & 0xFFFF) as usize;
    loop {
        let e = pool.epoch.load(Acquire);
        if mine(e, seen) {
            seen = e;
            // SAFETY: the Acquire load saw the epoch published after `job` was set; `run` keeps `f` alive (and
            // `job` unchanged) until `done` counts this worker, which happens only after its last use of `f`.
            let f = unsafe { &*(*pool.job.get()).unwrap() };
            let _j = InJob::enter(); // until this job's bookkeeping ends
            // Never drop a panic payload before signaling completion. Its
            // destructor may itself panic, stranding the waiting caller.
            if let Err(p) = catch_unwind(AssertUnwindSafe(f)) { pool.panics.lock().unwrap().push(p); }
            pool.done.fetch_add(1, Release);
            last = Instant::now();
        } else if last.elapsed() < SPIN {
            std::hint::spin_loop();
        } else {
            asleep.store(true, SeqCst); // then re-check: `publish` bumps the epoch, then reads `asleep` (SeqCst)
            while !mine(pool.epoch.load(SeqCst), seen) { std::thread::park(); }
            asleep.store(false, SeqCst);
        }
    }
}
/// Starts the job in `pool.job` on the first `p - 1` workers. Only the `busy` holder calls this.
fn publish(pool: &Pool, p: usize) {
    pool.done.store(0, Relaxed);
    pool.epoch.store(((pool.epoch.load(Relaxed) >> 16) + 1) << 16 | p as u64, SeqCst);
    for w in &pool.workers.get().expect("started by the caller")[..p - 1] { if w.asleep.load(SeqCst) { w.handle.thread().unpark() } }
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
    let pool = &*POOL;
    let p = if threads > 1 { threads.min(workers().len() + 1) } else { 1 };
    let busy = if p > 1 { pool.busy.try_lock().ok() } else { None };
    let Some(busy) = busy else { let _j = InJob::enter(); return f() }; // one participant, or another caller owns the pool
    // SAFETY: only the `busy` holder writes `job`, and every worker of the previous job was counted in `done`
    // before that `run` returned. Erasing the lifetime is sound because this `run` neither returns nor unwinds
    // until `done` reaches p - 1, and workers skipped by the participant count never read `job`.
    unsafe { *pool.job.get() = Some(std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(f) as Job) };
    publish(pool, p);
    let mine = { let _j = InJob::enter(); catch_unwind(AssertUnwindSafe(f)) };
    let mut spins = 0u32;
    while pool.done.load(Acquire) < p - 1 {
        if spins < 1 << 14 { spins += 1; std::hint::spin_loop() } else { std::thread::yield_now() }
    }
    let errors = std::mem::take(&mut *pool.panics.lock().unwrap());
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
    let pool = &*POOL;
    let busy = pool.busy.lock().unwrap_or_else(|e| e.into_inner());
    let p = pool.workers.get().map_or(1, |workers| workers.len() + 1);
    if p <= 1 { let _j = InJob::enter(); f(); return }
    // SAFETY: `busy` is held exclusively; `job` stays alive until `done` reaches `p - 1`.
    unsafe { *pool.job.get() = Some(std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(f) as Job) };
    publish(pool, p);
    let mine = { let _j = InJob::enter(); catch_unwind(AssertUnwindSafe(f)) };
    while pool.done.load(Acquire) < p - 1 { std::thread::yield_now() }
    let errors = std::mem::take(&mut *pool.panics.lock().unwrap_or_else(|e| e.into_inner()));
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
    use super::{cpus, limits, AtomicUsize, Relaxed};
    use std::ffi::{c_char, c_int};

    fn max_threads() -> usize { cpus().min(u16::MAX as usize) }

    fn configured_limit() -> &'static AtomicUsize {
        static LIMIT: AtomicUsize = AtomicUsize::new(0); // not set yet; a forked child keeps what was set
        if LIMIT.load(Relaxed) == 0 { let _ = LIMIT.compare_exchange(0, limits().initial.min(max_threads()), Relaxed, Relaxed); }
        &LIMIT
    }

    /// What was set, but no more than this process can use: a forked child may be tied to fewer CPUs than its parent.
    pub(super) fn limit() -> usize { configured_limit().load(Relaxed).min(max_threads()) }

    #[no_mangle]
    pub extern "C" fn openblas_set_num_threads_local(threads: c_int) -> c_int {
        if threads <= 0 { return limit() as c_int }
        let next = (threads as usize).min(max_threads());
        configured_limit().swap(next, Relaxed).min(max_threads()) as c_int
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
    assert_eq!(POOL.workers.get().map_or(0, Vec::len), expected - 1);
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
fn small_jobs_leave_the_other_workers_asleep() {
    // The pool belongs to the whole process, so look at it in a child that runs nothing else.
    if std::env::var_os("BISMUTH_POOL_SLEEP_CHILD").is_none() {
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("small_jobs_leave_the_other_workers_asleep").env("BISMUTH_POOL_SLEEP_CHILD", "1")
            .env("BISMUTH_NUM_THREADS", "8").output().unwrap(); // whatever limit the caller has set
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stdout));
        return;
    }
    if cpus() < 3 { return }
    let calls = AtomicUsize::new(0);
    run(cpus(), &|| { calls.fetch_add(1, Relaxed); });
    let rest = &workers()[1..];
    let start = Instant::now();
    while !rest.iter().all(|w| w.asleep.load(SeqCst)) {
        assert!(start.elapsed() < Duration::from_secs(30), "idle workers do not park");
        std::thread::sleep(Duration::from_millis(1));
    }
    calls.store(0, Relaxed);
    for _ in 0..1000 {
        run(2, &|| { calls.fetch_add(1, Relaxed); });
        assert!(rest.iter().all(|w| w.asleep.load(SeqCst)));
    }
    assert_eq!(calls.swap(0, Relaxed), 2000);
    run(cpus(), &|| { calls.fetch_add(1, Relaxed); }); // and they still come when a job needs them
    assert_eq!(calls.load(Relaxed), workers().len() + 1);
}
