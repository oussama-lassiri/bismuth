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
        ENABLED.set(self.0);
        CURRENT.set(std::mem::take(&mut self.1));
    }
}

/// Observe existing library calls without changing arguments or storing
/// operands. Nested watches return their own measurements.
pub fn watch<T>(work: impl FnOnce() -> T) -> (T, Trace) {
    let _reset = Restore(ENABLED.replace(true), CURRENT.take());
    let result = work();
    (result, CURRENT.take())
}

pub(crate) struct Timer(&'static str, Instant);
#[inline]
pub(crate) fn enter(name: &'static str) -> Option<Timer> {
    ENABLED.get().then(|| Timer(name, Instant::now()))
}

impl Drop for Timer {
    fn drop(&mut self) {
        let elapsed = self.1.elapsed();
        CURRENT.with_borrow_mut(|trace| {
            let record = trace.entry(self.0).or_default();
            record.calls += 1;
            record.elapsed += elapsed;
        });
    }
}
