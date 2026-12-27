use super::{finish_job, InJob};
use std::any::Any;
use std::ffi::{c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering::{Acquire, Relaxed, Release}};
use std::sync::Mutex;

type DoJob = unsafe extern "C" fn(c_int, *mut c_void, c_int);
pub(super) type Callback = unsafe extern "C" fn(c_int, DoJob, c_int, usize, *mut c_void, c_int);
static CALLBACK: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// # Safety
/// The callback must stay loaded through any in-flight call. It may be invoked
/// concurrently, and must join all job invocations before returning.
#[no_mangle]
pub unsafe extern "C" fn openblas_set_threads_callback_function(callback: Option<Callback>) {
    CALLBACK.store(callback.map_or(std::ptr::null_mut(), |f| f as *mut c_void), Release);
}

pub(super) fn get() -> Option<Callback> {
    let ptr = CALLBACK.load(Acquire);
    if ptr.is_null() { return None }
    // SAFETY: only non-null Callback function pointers are stored at this address.
    Some(unsafe { std::mem::transmute::<*mut c_void, Callback>(ptr) })
}

type Panics = Mutex<Vec<Box<dyn Any + Send>>>;
const PENDING: u8 = 0;
const RUNNING: u8 = 1;
const COMPLETE: u8 = 2;

struct Job<'a> {
    work: &'a (dyn Fn() + Sync),
    errors: &'a Panics,
    state: AtomicU8,
}

/// Marks a job complete when dropped, also on unwind. The job may be freed right after, so this is the last use of it.
struct Complete<'a>(&'a AtomicU8);
impl Drop for Complete<'_> { fn drop(&mut self) { self.0.store(COMPLETE, Release) } }

impl Job<'_> {
    fn run(&self) {
        if self.state.compare_exchange(PENDING, RUNNING, Relaxed, Relaxed).is_err() { return }
        let _complete = Complete(&self.state); // declared first, so it drops last
        // Nothing may unwind into the foreign scheduler. Only the work itself is expected to panic.
        let outer = catch_unwind(AssertUnwindSafe(|| {
            let _nested = InJob::enter();
            if let Err(payload) = catch_unwind(AssertUnwindSafe(self.work)) {
                self.errors.lock().unwrap_or_else(|e| e.into_inner()).push(payload);
            }
        }));
        if let Err(payload) = outer { std::mem::forget(payload) } // its destructor could panic again
    }
}

unsafe extern "C" fn do_job(_thread: c_int, job: *mut c_void, _data: c_int) {
    if job.is_null() { return }
    // SAFETY: the scheduler is required to pass a pointer to one live, opaque
    // Job from the supplied array, synchronously within its callback.
    unsafe { &*job.cast::<Job<'_>>() }.run();
}

pub(super) fn run(callback: Callback, threads: usize, work: &(dyn Fn() + Sync)) {
    let errors = Panics::default();
    let jobs: Vec<_> = (0..threads)
        .map(|_| Job { work, errors: &errors, state: AtomicU8::new(PENDING) })
        .collect();
    let _nested = InJob::enter();
    // SAFETY: the installed callback is live and synchronous. The array and
    // every reference it contains stay live until all invocations have joined.
    unsafe { callback(1, do_job, threads as c_int, size_of::<Job<'_>>(), jobs.as_ptr().cast_mut().cast(), 0) };
    for job in &jobs {
        // The Acquire sees writes from a completed participant. If the
        // scheduler omitted any job, execute it here rather than drop work.
        if job.state.load(Acquire) == PENDING { job.run() }
    }
    // A scheduler that returns too early still has threads inside a job, which use `jobs`, `errors` and `work`.
    for job in &jobs {
        let mut spins = 0u32;
        while job.state.load(Acquire) != COMPLETE {
            if spins < 1 << 14 { spins += 1; std::hint::spin_loop() } else { std::thread::yield_now() }
        }
    }
    drop(jobs);
    finish_job(None, errors.into_inner().unwrap_or_else(|e| e.into_inner()));
}

#[test]
fn callback_panics_join_without_running_a_job_twice() {
    use std::sync::atomic::AtomicUsize;

    unsafe extern "C" fn scheduler(
        _sync: c_int, run: DoJob, _count: c_int, stride: usize, data: *mut c_void, run_data: c_int,
    ) {
        let jobs = std::sync::atomic::AtomicPtr::new(data);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // SAFETY: this test is given two live jobs, and the scoped
                // worker joins before the scheduler returns.
                unsafe { run(1, jobs.load(Relaxed).byte_add(stride), run_data) }
            });
            // SAFETY: data points to the first live job; a duplicate
            // scheduling attempt is ignored by the participant's CAS.
            unsafe {
                run(0, data, run_data);
                run(0, data, run_data);
            }
        });
    }

    let runs = AtomicUsize::new(0);
    let failure = catch_unwind(|| run(scheduler, 2, &|| {
        if runs.fetch_add(1, Relaxed) == 0 { panic!("scheduled panic") }
    }));
    assert_eq!(failure.unwrap_err().downcast_ref::<&str>(), Some(&"scheduled panic"));
    assert_eq!(runs.load(Relaxed), 2);
    run(scheduler, 2, &|| { runs.fetch_add(1, Relaxed); });
    assert_eq!(runs.load(Relaxed), 4);
}

#[test]
fn a_scheduler_that_returns_early_does_not_free_a_running_job() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    static BEGUN: AtomicBool = AtomicBool::new(false);

    unsafe extern "C" fn hasty(_sync: c_int, run: DoJob, _count: c_int, _stride: usize, data: *mut c_void, run_data: c_int) {
        // SAFETY: a null job is ignored.
        unsafe { run(0, std::ptr::null_mut(), run_data) };
        let job = AtomicPtr::new(data);
        // SAFETY: data points to the first live job, which `run` keeps until it is complete.
        std::thread::spawn(move || unsafe { run(1, job.load(Relaxed), run_data) });
        while !BEGUN.load(Acquire) { std::thread::yield_now() } // returns in the middle of that job
    }

    let (caller, ended) = (std::thread::current().id(), AtomicUsize::new(0));
    run(hasty, 2, &|| {
        if std::thread::current().id() != caller {
            BEGUN.store(true, Release);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        ended.fetch_add(1, Release);
    });
    assert_eq!(ended.load(Acquire), 2); // the job left out runs on the caller, the other one is waited for
}
