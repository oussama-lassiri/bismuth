//! Diagnostic builds only. Sample the retained plane allocations on each
//! participating pool thread, outside any live mutable borrow. An extra pool
//! rendezvous can perturb overlap and cache state. Use an isolated process.
use std::cell::Cell;
use std::sync::Mutex;
use std::time::Instant;

thread_local!(static LAST: Cell<Option<Instant>> = const { Cell::new(None) });

pub(super) fn checkpoint(stage: &str) {
    let end = Instant::now();
    if stage != "start" {
        if let Some(start) = LAST.get() {
            let time = end.duration_since(start).as_secs_f64() * 1e3;
            let workers = Mutex::new(Vec::new());
            crate::pool::run(crate::pool::threads(), &|| {
                let bytes = super::S64.with_borrow(|s| s.capacity() * size_of::<f64>());
                workers
                    .lock()
                    .unwrap()
                    .push((std::thread::current().id(), bytes));
            });
            let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            let peak = status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .unwrap_or("");
            eprintln!(
                "{stage} {time:.3} ms  {peak}  S64 bytes {:?}",
                workers.into_inner().unwrap()
            );
        }
    }
    LAST.set(Some(Instant::now()));
}
