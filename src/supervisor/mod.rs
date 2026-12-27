//! One optional supervisor per machine/device and workload environment.
//! Submit whole tasks from the application's threads, never individual kernels.
//! Observation and advice leave scheduling, storage and computation alone. (A [`manager::Manager`] with a directory
//! still writes its timing hints there in every mode.)
//! See comparisons/supervisor for a CPU/CUDA distillation example.

pub mod distill;
pub mod manager;
pub mod monitor;
mod policy;
mod project;
pub use project::Stage;
mod storage;
#[cfg(test)]
mod tests;

use crate::complex::MesonTable;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Observe,
    Advise,
    Active,
    /// Start passively. Enable management once the preferred route has
    /// three verified samples for this cost class and report size.
    Auto,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    Cpu,
    Gpu,
    Disk,
    Memory,
    Join,
}

#[derive(Clone, Copy, Debug)]
pub struct Job {
    /// Digest of the immutable input manifest, including dependencies, operation,
    /// ordering, conventions and reproducibility requirements. Never an address.
    pub id: [u8; 32],
    pub rows: usize,
    pub cols: usize,
    pub tolerance: f64,
    /// A cost bucket (operation, input size, precision); NOT the result identity.
    pub class: u64,
    /// Must be Cpu or Gpu. Supply measurements on both to train the manager.
    pub preferred: Route,
    /// Both implementations are available and interchangeable for this request.
    pub flexible: bool,
}

/// -0.0 equals 0.0 in every comparison of accuracies, so wherever one is turned into bits (keys, file names,
/// identities) both must give the same bits.
fn unsigned_zero(tolerance: f64) -> f64 {
    if tolerance == 0.0 {
        0.0
    } else {
        tolerance
    }
}

#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
struct Key([u8; 32], usize, usize, u64);

impl Job {
    fn key(self) -> Key {
        let tolerance = unsigned_zero(self.tolerance).to_bits();
        Key(self.id, self.rows, self.cols, tolerance)
    }

    fn bytes(self) -> Option<usize> {
        self.rows.checked_mul(self.cols)?.checked_mul(16)
    }
}

/// A worker must return Err for an unsuccessful computation (including a failed
/// solver residual). Inspection of the actual returned values is separate.
pub struct Output {
    pub values: Vec<[f64; 2]>,
    pub transferred: u64,
}

#[derive(Clone, Debug)]
pub struct Event {
    pub job: Job,
    pub mode: Mode,
    pub route: Route,
    pub suggested: Route,
    pub requested: Instant,
    pub queued: Duration,
    pub elapsed: Duration,
    pub transferred: u64,
    pub retained_bytes: usize,
    pub verified: bool,
    pub saved: bool,
}

pub type Answer = Result<Arc<MesonTable>, &'static str>;
type Flight = Arc<OnceLock<Answer>>;
const HISTORY: usize = 256;

/// Finished answers in the order of their last use. Every use takes a new, higher
/// number: the lowest number goes first, and a key is found without a walk.
#[derive(Default)]
struct Retained {
    entries: HashMap<Key, (u64, Arc<MesonTable>)>,
    order: BTreeMap<u64, Key>,
    uses: u64,
}

impl Retained {
    fn insert(&mut self, key: Key, answer: Arc<MesonTable>) {
        self.uses += 1;
        self.order.insert(self.uses, key);
        self.entries.insert(key, (self.uses, answer));
    }

    fn remove(&mut self, key: &Key) -> Option<Arc<MesonTable>> {
        let (used, answer) = self.entries.remove(key)?;
        self.order.remove(&used);
        Some(answer)
    }
}

#[derive(Default)]
struct Register {
    events: VecDeque<Event>,
    ready: Retained,
    bytes: usize,
    pending: HashMap<Key, Flight>,
    busy: [Option<(Job, Instant)>; 2],
}

impl Register {
    fn retain(&mut self, job: Job, answer: Arc<MesonTable>, limit: usize) {
        let size = job.bytes().unwrap();
        if size > limit {
            return;
        }
        // One entry per KiB of budget, at least 256: an entry costs a few hundred
        // bytes beside its answer, and answers can be as small as 16 bytes.
        let most = 256.max(limit / 1024);
        self.take(&job.key());
        while self.bytes > limit - size || self.ready.entries.len() >= most {
            let key = *self.ready.order.values().next().unwrap();
            self.take(&key);
        }
        self.ready.insert(job.key(), answer);
        self.bytes += size;
    }

    /// Remove an answer and give back its part of the budget.
    fn take(&mut self, key: &Key) -> Option<Arc<MesonTable>> {
        let answer = self.ready.remove(key)?;
        self.bytes -= answer.view().2.len() * 16;
        Some(answer)
    }

    /// A delivery from memory: the answer becomes the last one to be evicted.
    fn reuse(&mut self, key: Key) -> Option<Arc<MesonTable>> {
        let answer = self.ready.remove(&key)?;
        self.ready.insert(key, answer.clone());
        Some(answer)
    }
}

pub struct Supervisor {
    register: Mutex<Register>,
    changed: Condvar,
    limit: usize,
    directory: Option<PathBuf>,
}

thread_local! {
    /// The supervisors this thread is inside, by address. The borrow of a running call keeps each in place.
    static SUBMITTING: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

struct Reset(usize);
impl Drop for Reset {
    fn drop(&mut self) {
        let _ = SUBMITTING.try_with(|inside| inside.borrow_mut().retain(|&x| x != self.0));
    }
}

impl Supervisor {
    /// Budget covers retained answer payloads only. Caller-held answers, workers'
    /// scratch, files and live requests are separate. Use a private, trusted directory.
    pub fn new(limit: usize, directory: Option<PathBuf>) -> Self {
        Self {
            register: Mutex::default(),
            changed: Condvar::new(),
            limit,
            directory,
        }
    }

    /// Last 256 attempts, including failed checks and retries. No raw inputs.
    pub fn events(&self) -> Vec<Event> {
        self.register
            .lock()
            .unwrap()
            .events
            .iter()
            .cloned()
            .collect()
    }

    /// The inspector should enforce the same independent contract for identical
    /// IDs. It runs on every delivery, including memory, disk and joined answers.
    /// Callbacks must not wait on other requests to this supervisor. They may submit to another supervisor,
    /// but not back to one that is already running a call on this thread.
    pub fn submit(
        &self,
        mode: Mode,
        job: Job,
        mut compute: impl FnMut(Route) -> Result<Output, &'static str>,
        inspect: impl Fn(&[[f64; 2]]) -> bool,
    ) -> Answer {
        self.dispatch(mode, job, |route, _| compute(route), inspect)
    }

    fn dispatch(
        &self,
        mode: Mode,
        job: Job,
        mut compute: impl FnMut(Route, Mode) -> Result<Output, &'static str>,
        inspect: impl Fn(&[[f64; 2]]) -> bool,
    ) -> Answer {
        let requested = Instant::now();
        if !matches!(job.preferred, Route::Cpu | Route::Gpu)
            || !job.tolerance.is_finite()
            || job.tolerance < 0.0
            || !matches!(job.bytes(),Some(n) if n > 0 && n <= isize::MAX as usize - storage::OVERHEAD)
        {
            return Err("invalid job");
        }
        let own = std::ptr::from_ref(self) as usize;
        // The list is gone only while this thread is being torn down; a submission from there goes unchecked.
        let recursive = SUBMITTING.try_with(|inside| {
            let mut inside = inside.borrow_mut();
            let found = inside.contains(&own);
            if !found {
                inside.push(own);
            }
            found
        });
        if recursive.unwrap_or(false) {
            return Err("recursive submission");
        }
        let _reset = Reset(own);
        let key = job.key();
        let mut state = self.register.lock().unwrap();
        let mode = state.resolve(mode, job);
        let active = mode == Mode::Active;
        let suggested = if mode == Mode::Observe {
            job.preferred
        } else if !active
            && job.bytes().unwrap() <= self.limit
            && state
                .events
                .iter()
                .any(|e| e.verified && e.job.key() == key)
        {
            Route::Memory
        } else {
            state.recommend(job)
        };
        let mut attempt = Attempt {
            manager: self,
            job,
            mode,
            suggested,
            requested,
        };
        let mut claim = None;
        if active {
            let hit = if let Some(result) = state.reuse(key) {
                Some((Route::Memory, Ok(result)))
            } else if let Some(flight) = state.pending.get(&key).cloned() {
                while flight.get().is_none() {
                    state = self.changed.wait(state).unwrap();
                }
                Some((Route::Join, flight.get().unwrap().clone()))
            } else {
                None
            };
            if let Some((route, answer)) = hit {
                drop(state);
                let queued = requested.elapsed();
                let checked = answer.and_then(|table| validate(table, &inspect));
                attempt.record(route, queued, 0, checked.is_ok(), false);
                return checked;
            }
            state.pending.insert(key, Arc::default());
            claim = Some(Claim {
                manager: self,
                job,
                armed: true,
            });
        }
        let disk = active
            && self.directory.is_some()
            && match (
                state.estimate(job, Route::Disk),
                state.estimate(job, suggested),
            ) {
                (Some(load), Some(work)) => load < work,
                _ => true,
            };
        drop(state);
        if disk {
            let path = storage::path(self.directory.as_ref().unwrap(), key);
            if path.exists() {
                let result =
                    storage::load(&path, job).and_then(|table| validate(Arc::new(table), &inspect));
                attempt.record(Route::Disk, Duration::ZERO, 0, result.is_ok(), false);
                if result.is_ok() {
                    claim.unwrap().finish(result.clone());
                    return result;
                }
                attempt.requested = Instant::now();
            }
        }
        let mut route = if active { suggested } else { job.preferred };
        let mut retry = active && job.flexible;
        loop {
            let slot = if active {
                Some(self.acquire(job, &mut route, retry))
            } else {
                None
            };
            let queued = attempt.requested.elapsed();
            let mut transferred = 0;
            let result = compute(route, mode).and_then(|output| {
                transferred = output.transferred;
                let table = MesonTable::from_checked(
                    job.id,
                    job.rows,
                    job.cols,
                    output.values.into_boxed_slice().into_vec(),
                )?;
                validate(Arc::new(table), &inspect)
            });
            drop(slot);
            let saved = match (&self.directory, &result) {
                (Some(dir), Ok(table)) if active => storage::save(dir, key, table).is_ok(),
                _ => false,
            };
            attempt.record(route, queued, transferred, result.is_ok(), saved);
            if result.is_ok() || !retry {
                if let Some(owner) = claim {
                    owner.finish(result.clone());
                }
                return result;
            }
            retry = false;
            route = if route == Route::Gpu {
                Route::Cpu
            } else {
                Route::Gpu
            };
            attempt.requested = Instant::now();
        }
    }

    // One active job per device; CPU and GPU can progress simultaneously.
    fn acquire(&self, job: Job, route: &mut Route, flexible: bool) -> Slot<'_> {
        let mut state = self.register.lock().unwrap();
        let mut index = usize::from(*route == Route::Gpu);
        while state.busy[index].is_some() {
            let other = if index == 0 { Route::Gpu } else { Route::Cpu };
            if flexible
                && state.busy[1 - index].is_none()
                && state.divert(job, *route, other, index)
            {
                *route = other;
                index = 1 - index;
                break;
            }
            state = self.changed.wait(state).unwrap();
        }
        state.busy[index] = Some((job, Instant::now()));
        Slot(self, index)
    }
}

fn validate(table: Arc<MesonTable>, inspect: &impl Fn(&[[f64; 2]]) -> bool) -> Answer {
    if !inspect(table.view().2) {
        return Err("inspection failed");
    }
    Ok(table)
}

struct Slot<'a>(&'a Supervisor, usize);
impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.register.lock().unwrap().busy[self.1] = None;
        self.0.changed.notify_all();
    }
}

struct Claim<'a> {
    manager: &'a Supervisor,
    job: Job,
    armed: bool,
}

impl Claim<'_> {
    fn finish(mut self, result: Answer) {
        self.publish(result);
        self.armed = false;
    }

    fn publish(&self, result: Answer) {
        let mut state = self.manager.register.lock().unwrap();
        if let Some(flight) = state.pending.remove(&self.job.key()) {
            if let Ok(table) = &result {
                state.retain(self.job, table.clone(), self.manager.limit);
            }
            let _ = flight.set(result);
            self.manager.changed.notify_all();
        }
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.publish(Err("worker panicked"));
        }
    }
}

struct Attempt<'a> {
    manager: &'a Supervisor,
    job: Job,
    mode: Mode,
    suggested: Route,
    requested: Instant,
}

impl Attempt<'_> {
    fn record(
        &self,
        route: Route,
        queued: Duration,
        transferred: u64,
        verified: bool,
        saved: bool,
    ) {
        let mut state = self.manager.register.lock().unwrap();
        let retained_bytes = state.bytes;
        if state.events.len() == HISTORY {
            state.events.pop_front();
        }
        state.events.push_back(Event {
            job: self.job,
            mode: self.mode,
            route,
            suggested: self.suggested,
            requested: self.requested,
            queued,
            elapsed: self.requested.elapsed(),
            transferred,
            retained_bytes,
            verified,
            saved,
        });
    }
}
