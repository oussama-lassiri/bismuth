//! Passive timing for existing high-level Rust calls on the calling thread.
//! Nested calls are inclusive. This is not a numerical certificate.
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
pub struct Totals {
    pub calls: usize,
    pub elapsed: Duration,
}

pub type Trace = BTreeMap<&'static str, Totals>;

thread_local! {
    static ENABLED:Cell<bool>=const{Cell::new(false)};
    static CURRENT:RefCell<Trace>=const{RefCell::new(BTreeMap::new())};
}

struct Restore(bool, Trace);
impl Drop for Restore {
    fn drop(&mut self) {
        let _ = ENABLED.try_with(|on| on.set(self.0));
        let _ = CURRENT.try_with(|trace| trace.replace(std::mem::take(&mut self.1)));
    }
}
// A thread that ends gives its storage back, but exit handlers and destructors can still call the library after that.
// Then nothing is measured.
fn take() -> Trace { CURRENT.try_with(RefCell::take).unwrap_or_default() }

/// Observe existing library calls without changing arguments or storing
/// operands. Nested watches return their own measurements.
pub fn watch<T>(work: impl FnOnce() -> T) -> (T, Trace) {
    let _reset = Restore(ENABLED.try_with(|on| on.replace(true)).unwrap_or(false), take());
    let result = work();
    (result, take())
}

pub struct Timer(&'static str, Instant);
#[inline]
pub fn enter(name: &'static str) -> Option<Timer> {
    ENABLED.try_with(Cell::get).unwrap_or(false).then(|| Timer(name, Instant::now()))
}

impl Drop for Timer {
    fn drop(&mut self) {
        let elapsed = self.1.elapsed();
        let _ = CURRENT.try_with(|trace| {
            let mut trace = trace.borrow_mut();
            let record = trace.entry(self.0).or_default();
            record.calls += 1;
            record.elapsed += elapsed;
        });
    }
}

#[test]
fn calls_work_after_the_thread_gave_its_storage_back() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LATE: AtomicUsize = AtomicUsize::new(0);
    struct Last;
    impl Drop for Last {
        fn drop(&mut self) {
            if CURRENT.try_with(|_| ()).is_err() { LATE.fetch_add(1, Relaxed); }
            let ((), trace) = watch(|| drop(enter("late")));
            assert!(trace.len() <= 1);
            LATE.fetch_add(10, Relaxed);
        }
    }
    thread_local!(static LAST: Last = const { Last });
    std::thread::spawn(|| {
        LAST.with(|_| ()); // registered first, so on Linux dropped last
        assert_eq!(watch(|| drop(enter("early"))).1["early"].calls, 1);
    }).join().unwrap();
    // A panic in the destructor would have ended the program. Which storage goes first is up to the system.
    assert!(LATE.load(Relaxed) >= 10);
}
