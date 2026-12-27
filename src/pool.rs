//! Persistent spin-then-park worker pool for the parallel BLIS driver: `cpus() - 1` workers, the caller is
//! participant 0. Work is pulled from the job's own atomics, so any participant count is correct. The caller does not
//! wait for a worker that has not begun when nothing is left to do, for example because its core is busy.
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
    open: AtomicU64, // (job counter << 16) | workers that began the job; 0 as soon as nobody may begin it any more
    job: UnsafeCell<Option<Job>>, // written only while no worker can read it (see `begin`)
    done: AtomicUsize, // workers that finished the current job
    busy: Mutex<()>,
    panics: Mutex<Vec<Box<dyn Any + Send>>>,
    workers: OnceLock<Vec<Worker>>,
}
struct Worker { handle: JoinHandle<()>, asleep: Arc<AtomicBool> } // `asleep`: parked or about to park
// SAFETY: all fields but `job` are sync types. The `busy` holder writes `job` only while `open` is 0, before the Release
// store that opens the job, and a worker reads it only after `begin`. The caller closes the job and then waits for all
// that began it, so nobody reads `job` or uses the closure behind it once the caller has gone on.
unsafe impl Sync for Pool {}
static POOL: PerProcess<Pool> = PerProcess::new();
const SPIN: Duration = Duration::from_micros(100);
thread_local!(static IN_JOB: Cell<bool> = const { Cell::new(false) }); // true while this thread runs a job closure
struct InJob(bool); // sets IN_JOB while alive; drop (also on unwind) restores the previous value
// Exit handlers and destructors of static C++ objects can run when this thread's storage is already gone, hence `try_with`.
impl InJob { fn enter() -> Self { InJob(IN_JOB.try_with(|j| j.replace(true)).unwrap_or(false)) } }
impl Drop for InJob { fn drop(&mut self) { let _ = IN_JOB.try_with(|j| j.set(self.0)); } }
fn in_job() -> bool { IN_JOB.try_with(Cell::get).unwrap_or(false) }
/// Counts a worker as done when dropped, also on unwind, because the caller waits for every worker that began.
struct Done<'a>(&'a AtomicUsize);
impl Drop for Done<'_> { fn drop(&mut self) { self.0.fetch_add(1, Release); } }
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
    if in_job() { return 1 }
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
            seen = e; // so nobody begins a job twice
            #[cfg(test)]
            while HOLD.load(Relaxed) { std::thread::yield_now() }
            if begin(pool, e) {
                let _done = Done(&pool.done); // declared first, so it drops last
                // SAFETY: `begin` counted this worker while the job was open. The caller keeps `f` alive and `job`
                // unchanged until `done` counts it too, which happens only after its last use of `f`.
                let f = unsafe { &*(*pool.job.get()).unwrap() };
                let _j = InJob::enter(); // until this job's bookkeeping ends
                // Never drop a panic payload before signaling completion. Its
                // destructor may itself panic, stranding the waiting caller.
                if let Err(p) = catch_unwind(AssertUnwindSafe(f)) { pool.panics.lock().unwrap_or_else(|e| e.into_inner()).push(p); }
            }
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
/// Counts the calling worker into the job of epoch `e`, or returns false if its caller has already closed it. One atomic
/// word holds the job's number and the count. So either this exchange comes first, and the closing swap returns a count
/// with this worker in it, or the swap comes first, and the number no longer fits, also when the next job is open already.
fn begin(pool: &Pool, e: u64) -> bool {
    let mut open = pool.open.load(Acquire);
    while open >> 16 == e >> 16 {
        match pool.open.compare_exchange_weak(open, open + 1, AcqRel, Acquire) { Ok(_) => return true, Err(now) => open = now }
    }
    false
}
/// Opens the job in `pool.job` for the first `p - 1` workers. Only the `busy` holder calls this.
fn publish(pool: &Pool, p: usize) {
    let job = ((pool.epoch.load(Relaxed) >> 16) + 1) << 16;
    pool.done.store(0, Relaxed);
    pool.open.store(job, Release);
    pool.epoch.store(job | p as u64, SeqCst);
    for w in &pool.workers.get().expect("started by the caller")[..p - 1] { if w.asleep.load(SeqCst) { w.handle.thread().unpark() } }
}
/// Runs `f` on the caller and on those of `threads - 1` workers that begin before the caller has finished; returns when
/// all of them have. `f` pulls its work from shared atomics until none is left, so correctness never depends on how many
/// participants run. A closure that every worker must run needs `for_each_worker`.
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
        { self.callback.is_some() && !in_job() }
        #[cfg(not(feature = "capi"))]
        { false }
    }

    pub(crate) fn run(&self, threads: usize, f: &(dyn Fn() + Sync)) {
        if in_job() { return f() }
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
    // SAFETY: only the `busy` holder writes `job`, and the previous job is closed and all who began it are done.
    // Erasing the lifetime is sound because this function neither returns nor unwinds until this job is closed and
    // all who began it are done, and nobody else reads `job`.
    unsafe { *pool.job.get() = Some(std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(f) as Job) };
    publish(pool, p);
    let mine = { let _j = InJob::enter(); catch_unwind(AssertUnwindSafe(f)) };
    let begun = (pool.open.swap(0, AcqRel) & 0xFFFF) as usize; // closed: the others are too late, and nothing is left for them
    let mut spins = 0u32;
    while pool.done.load(Acquire) < begun {
        if spins < 1 << 14 { spins += 1; std::hint::spin_loop() } else { std::thread::yield_now() }
    }
    let errors = std::mem::take(&mut *pool.panics.lock().unwrap_or_else(|e| e.into_inner()));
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
    if in_job() { return f() }
    let pool = &*POOL;
    let busy = pool.busy.lock().unwrap_or_else(|e| e.into_inner());
    let p = pool.workers.get().map_or(1, |workers| workers.len() + 1);
    if p <= 1 { let _j = InJob::enter(); f(); return }
    // SAFETY: as in `run_native`. This job stays open until each of the p - 1 workers has begun it and is done.
    unsafe { *pool.job.get() = Some(std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(f) as Job) };
    publish(pool, p);
    let mine = { let _j = InJob::enter(); catch_unwind(AssertUnwindSafe(f)) };
    while pool.done.load(Acquire) < p - 1 { std::thread::yield_now() }
    pool.open.store(0, Relaxed);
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
    use super::{cpus, limits, AtomicUsize, Cell, Relaxed};
    use std::ffi::{c_char, c_int};

    fn max_threads() -> usize { cpus().min(u16::MAX as usize) }

    fn configured_limit() -> &'static AtomicUsize {
        static LIMIT: AtomicUsize = AtomicUsize::new(0); // not set yet; a forked child keeps what was set
        if LIMIT.load(Relaxed) == 0 { let _ = LIMIT.compare_exchange(0, limits().initial.min(max_threads()), Relaxed, Relaxed); }
        &LIMIT
    }

    thread_local!(static LOCAL: Cell<usize> = const { Cell::new(0) }); // this thread's own limit; 0: that of the process

    /// What was set for this thread or else for the process, but no more than this process can use: a forked child may be
    /// tied to fewer CPUs than its parent.
    pub(super) fn limit() -> usize {
        let own = LOCAL.try_with(Cell::get).unwrap_or(0);
        if own > 0 { own } else { configured_limit().load(Relaxed) }.min(max_threads())
    }

    /// Sets the limit for calls from this thread alone and returns the one that was in force. Zero or less changes nothing.
    #[no_mangle]
    pub extern "C" fn openblas_set_num_threads_local(threads: c_int) -> c_int {
        let before = limit() as c_int;
        if threads > 0 { let _ = LOCAL.try_with(|own| own.set((threads as usize).min(max_threads()))); }
        before
    }

    /// Sets the limit of the process. The calling thread gives up a limit of its own, so that this one holds for it too.
    #[no_mangle]
    pub extern "C" fn openblas_set_num_threads(threads: c_int) {
        if threads <= 0 { return }
        configured_limit().store((threads as usize).min(max_threads()), Relaxed);
        let _ = LOCAL.try_with(|own| own.set(0));
    }

    #[no_mangle]
    pub extern "C" fn goto_set_num_threads(threads: c_int) {
        openblas_set_num_threads(threads);
    }

    #[no_mangle]
    pub unsafe extern "C" fn openblas_set_num_threads_(threads: *const c_int) {
        if !threads.is_null() {
            // SAFETY: Fortran callers pass a readable LP64 integer by reference; it may lie at any address.
            openblas_set_num_threads(unsafe { threads.read_unaligned() });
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

#[cfg(test)]
static HOLD: AtomicBool = AtomicBool::new(false); // stops workers between seeing a job and beginning it
/// A participant that waits for the whole team, because `run` itself does not. A missing one shows in the count.
#[cfg(test)]
fn arrive(calls: &AtomicUsize, team: usize) {
    let start = Instant::now();
    calls.fetch_add(1, Relaxed);
    while calls.load(Relaxed) < team && start.elapsed() < Duration::from_secs(20) { std::thread::yield_now() }
}
/// The pool belongs to the whole process, so a test that stops workers runs in a child of its own: true there. The parent
/// waits for it, but no longer than a minute, because a job that never ends is one of the failures to find.
#[cfg(test)]
fn in_child(test: &str) -> bool {
    if std::env::var_os("BISMUTH_POOL_LATE_CHILD").is_some() { return true }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap()).arg(test)
        .env("BISMUTH_POOL_LATE_CHILD", "1").env("BISMUTH_NUM_THREADS", "4").spawn().unwrap();
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(60) { let _ = child.kill(); }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(child.wait().unwrap().success(), "{} failed or did not end", test);
    false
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
    run(8, &|| arrive(&calls, expected));
    assert_eq!(calls.load(Relaxed), expected);
    assert_eq!(POOL.workers.get().map_or(0, Vec::len), expected - 1);
}

#[cfg(feature = "capi")]
#[test]
fn a_local_limit_holds_for_its_own_thread_only() {
    if !in_child("a_local_limit_holds_for_its_own_thread_only") { return } // the limit belongs to the whole process
    let most = cpus().min(4);
    if most < 3 { return }
    let elsewhere = || std::thread::spawn(threads).join().unwrap();
    capi::openblas_set_num_threads(most as _);
    assert_eq!(capi::openblas_set_num_threads_local(2), most as _);
    assert_eq!((threads(), capi::openblas_get_num_threads(), elsewhere()), (2, 2, most));
    let calls = AtomicUsize::new(0);
    run(most, &|| arrive(&calls, 2)); // the jobs of this thread keep to its limit as well
    assert_eq!(calls.load(Relaxed), 2);
    assert_eq!((capi::openblas_set_num_threads_local(0), capi::openblas_set_num_threads_local(-1), threads()), (2, 2, 2));
    assert_eq!(capi::openblas_set_num_threads_local(most as _), 2);
    assert_eq!(threads(), most);
    // The limit of the process holds for its caller too, and Fortran may pass it at any address.
    let mut bytes = [0u8; 12];
    let at = (0..4).find(|&i| !bytes[i..].as_ptr().cast::<i32>().is_aligned()).unwrap();
    bytes[at..at + 4].copy_from_slice(&3i32.to_ne_bytes());
    // SAFETY: four readable bytes at a misaligned address.
    unsafe { capi::openblas_set_num_threads_(bytes[at..].as_ptr().cast()) };
    assert_eq!((threads(), elsewhere()), (3, 3));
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
    let count = threads().min(workers().len() + 1).min(4);
    if count == 1 { return } // Single allowed CPU or no spawned workers.
    run(4, &|| arrive(&calls, count));
    assert_eq!(calls.swap(0, Relaxed), count);
    struct Bomb;
    impl Drop for Bomb { fn drop(&mut self) { panic!("secondary payload") } }
    let me = std::thread::current().id();
    let failure = catch_unwind(|| run(4, &|| {
        arrive(&calls, count);
        if std::thread::current().id() == me { panic!("primary") }
        std::panic::panic_any(Bomb);
    })).unwrap_err();
    assert_eq!(failure.downcast_ref::<&str>(), Some(&"primary"));
    assert_eq!(calls.swap(0, Relaxed), count);
    run(4, &|| arrive(&calls, count));
    assert_eq!(calls.load(Relaxed), count);
}

#[test]
fn late_workers_do_not_hold_up_the_caller() {
    if !in_child("late_workers_do_not_hold_up_the_caller") { return }
    let team = workers().len() + 1;
    if team == 1 { return }
    let (first, second, all) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    HOLD.store(true, Relaxed);
    run(team, &|| { first.fetch_add(1, Relaxed); }); // returns although no worker can begin
    assert_eq!(first.load(Relaxed), 1);
    // All held workers now come too late for the first job. Only one of them has a place in the second.
    run(2, &|| { HOLD.store(false, Relaxed); arrive(&second, 2); std::thread::sleep(Duration::from_millis(20)) });
    assert_eq!((first.load(Relaxed), second.load(Relaxed)), (1, 2));
    HOLD.store(true, Relaxed);
    for_each_worker(&|| { HOLD.store(false, Relaxed); all.fetch_add(1, Relaxed); }); // must reach every worker, late or not
    assert_eq!(all.load(Relaxed), team);
}

#[test]
fn no_worker_uses_a_job_after_its_caller_has_returned() {
    if !in_child("no_worker_uses_a_job_after_its_caller_has_returned") { return }
    #[derive(Default)]
    struct Shared { // outlives all jobs of its caller, so that a late worker is counted and does not read freed memory
        live: AtomicBool, factor: AtomicUsize, next: AtomicUsize, inside: AtomicUsize, wrong: AtomicUsize, out: [AtomicUsize; 16],
    }
    struct Inside<'a>(&'a Shared);
    impl Drop for Inside<'_> { fn drop(&mut self) { self.0.inside.fetch_sub(1, SeqCst); } }
    let shared: Vec<_> = (0..5).map(|_| Shared::default()).collect();
    let stop = AtomicBool::new(false);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {})); // hundreds of panics on purpose
    std::thread::scope(|s| {
        s.spawn(|| while !stop.load(Relaxed) { // hold workers up between seeing a job and beginning it
            HOLD.store(true, Relaxed);
            for _ in 0..200 { std::hint::spin_loop() }
            HOLD.store(false, Relaxed);
            for _ in 0..200 { std::hint::spin_loop() }
        });
        let callers: Vec<_> = shared.iter().map(|x| s.spawn(move || for k in 1..40_001 {
            x.factor.store(k, Relaxed);
            x.next.store(0, Relaxed);
            x.live.store(true, SeqCst);
            let done = catch_unwind(AssertUnwindSafe(|| run(4, &|| {
                x.inside.fetch_add(1, SeqCst);
                let _leaves = Inside(x);
                if !x.live.load(SeqCst) { x.wrong.fetch_add(1, Relaxed); }
                loop {
                    let i = x.next.fetch_add(1, Relaxed);
                    if i >= 16 { break }
                    if i == 5 && k % 16 == 0 { panic!("on purpose") }
                    x.out[i].fetch_add(i * x.factor.load(Relaxed), Relaxed);
                }
            }))).is_ok();
            x.live.store(false, SeqCst);
            let sums: Vec<_> = x.out.iter().map(|v| v.swap(0, Relaxed)).collect();
            let exact = k % 16 == 0 || sums.iter().enumerate().all(|(i, &v)| v == i * k);
            if x.inside.load(SeqCst) != 0 || done != (k % 16 != 0) || !exact { x.wrong.fetch_add(1, Relaxed); }
        })).collect();
        for (c, x) in callers.into_iter().zip(&shared) { if c.join().is_err() { x.wrong.fetch_add(1, Relaxed); } }
        stop.store(true, Relaxed);
    });
    std::panic::set_hook(hook);
    assert_eq!(shared.iter().map(|x| x.wrong.load(Relaxed)).sum::<usize>(), 0);
    let (calls, team) = (AtomicUsize::new(0), workers().len() + 1);
    run(team, &|| arrive(&calls, team)); // every worker is still there
    assert_eq!(calls.load(Relaxed), team);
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
    // `run` does not wait for a worker that has not begun, so here the caller waits inside the job until its team is there.
    // A worker clears its flag before it begins, so a flag seen after that belongs to a new sleep.
    let team = |n: usize| {
        let calls = AtomicUsize::new(0);
        run(n, &|| arrive(&calls, n));
        assert_eq!(calls.load(Relaxed), n, "a worker sleeps through a job that needs it");
    };
    let all_asleep = |w: &[Worker]| w.iter().all(|w| w.asleep.load(SeqCst));
    let settle = || {
        let start = Instant::now();
        while !all_asleep(workers()) {
            assert!(start.elapsed() < Duration::from_secs(30), "idle workers do not park");
            std::thread::yield_now();
        }
    };
    team(workers().len() + 1);
    settle();
    for _ in 0..1000 {
        team(2);
        assert!(all_asleep(&workers()[1..]));
    }
    for _ in 0..100 { // the needed worker comes out of its sleep each time, the others stay in theirs
        settle();
        team(2);
        assert!(all_asleep(&workers()[1..]));
    }
    for k in 0..10_000 { // and it misses no job that comes just as it falls asleep, in steps of 5 ns around that moment
        let start = Instant::now();
        while start.elapsed() < SPIN + Duration::from_nanos(k % 400 * 5) - Duration::from_micros(1) { std::hint::spin_loop() }
        team(2);
    }
    settle();
    team(workers().len() + 1); // the others still come when a job needs them
}
