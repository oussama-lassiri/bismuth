//! An opt-in application manager. One run is a stream of related tasks. Keep
//! the manager across runs, and use one worker per independent compute resource.
pub mod campaign;
mod cluster;
mod demand;
pub use demand::Demand;
mod identity;
mod inbox;
mod lease;
pub use inbox::{inbox, Department, Inbox};
pub mod matrix;
mod model;
mod plan;
mod roster;
mod runtime;
pub mod series;
mod service;
#[cfg(test)]
mod tests;

use super::{storage, unsigned_zero, Job, MesonTable, Mode, Output, Register, Route};
pub use identity::{digest, Manifest};
use model::Model;
use plan::Plan;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub type Report = Arc<MesonTable>;
type Sink<'s> = dyn FnMut(usize, &MesonTable) -> Result<(), &'static str> + 's;
pub type Batch = Result<Vec<Output>, &'static str>;

#[derive(Clone, Debug)]
pub struct Task {
    /// id names the operation, version and all immutable non-parent inputs.
    /// The manager incorporates the ordered parent identities and contracts.
    pub job: Job,
    pub needs: Vec<usize>,
    /// Requester, not part of result identity.
    pub team: u64,
    pub deadline: Option<Instant>,
    /// Explicitly deliver even when also consumed by another task.
    pub deliver: bool,
    /// Equal Some values within one class allow a single batched worker call.
    pub group: Option<u64>,
}

impl Task {
    pub fn new(job: Job, team: u64) -> Self {
        Self {
            job,
            team,
            needs: vec![],
            deadline: None,
            deliver: false,
            group: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Device {
    pub route: Route,
    /// CPU team or CUDA device number, local to this process.
    pub index: usize,
}

impl Device {
    pub fn cpu(index: usize) -> Self {
        Self {
            route: Route::Cpu,
            index,
        }
    }
    pub fn gpu(index: usize) -> Self {
        Self {
            route: Route::Gpu,
            index,
        }
    }
}

pub struct Work {
    /// Index in the original task list, not the coalesced work order.
    pub index: usize,
    pub parents: Vec<Report>,
}

#[derive(Debug, Default)]
pub struct Stats {
    pub operations: super::monitor::Trace,
    /// Successful original submissions, not retry attempts.
    pub demand: Vec<Demand>,
    pub requested: usize,
    pub teams: usize,
    pub merged_teams: usize,
    /// Additional leads combined as remaining work converged.
    pub regrouped_teams: usize,
    pub leads_released: usize,
    pub common_steps: usize,
    pub avoided: usize,
    pub shared_between_teams: usize,
    pub cpu: usize,
    pub gpu: usize,
    pub batches: usize,
    pub failed_attempts: usize,
    pub transferred: u64,
    pub memory_hits: usize,
    pub disk_hits: usize,
    pub peer_deferrals: usize,
    pub prefetched: usize,
    pub peak_in_flight_bytes: usize,
    pub peak_supervisors: usize,
    pub helpers_added: usize,
    pub helpers_released: usize,
    pub learned_samples: usize,
    pub elapsed: Duration,
}

pub struct Delivery {
    /// Original order of terminal and explicitly requested reports.
    pub reports: Vec<Report>,
    pub stats: Stats,
}

pub struct Manager {
    environment: u64,
    cache: Register,
    limit: usize,
    directory: Option<PathBuf>,
    model: Model,
    partition: Option<(usize, usize)>,
    /// Upper bound on simultaneous CPU preparation/inspection workers.
    pub max_supervisors: usize,
    /// Capture one small identity record per original task, without values.
    pub capture_demand: bool,
    /// Upper bound on compatible tasks sent in one call.
    pub max_batch: usize,
    /// Admission budget for outstanding answer payloads. This is separate
    /// from retained reports, live inputs, caller-owned outputs and scratch.
    pub max_in_flight_bytes: usize,
    /// Optional per-answer ceiling, independent of the total reservation pool.
    pub max_item_bytes: usize,
    /// Do not wait indefinitely on a crashed peer's claim. The run also fails
    /// if a live peer takes longer than this over one task, so set it above the
    /// longest task.
    pub peer_timeout: Duration,
}

impl Manager {
    /// Use a different environment ID for different hardware, builds or
    /// allocations. It separates the timing files only: a shared private
    /// directory enables cross-process reuse, whatever the ID. Stored results do
    /// not name the build of this library, so use a new directory after any
    /// update, or old results come back as current ones.
    pub fn new(environment: u64, retained_bytes: usize, directory: Option<PathBuf>) -> Self {
        let model = Model::open(environment, directory.as_deref());
        Self {
            environment,
            cache: Register::default(),
            limit: retained_bytes,
            directory,
            model,
            partition: None,
            capture_demand: false,
            max_item_bytes: usize::MAX,
            max_supervisors: std::thread::available_parallelism().map_or(1, |n| n.get().min(4)),
            max_batch: 8,
            max_in_flight_bytes: 1 << 30,
            peer_timeout: Duration::from_secs(600),
        }
    }

    /// Initialize each worker on its own thread so even non-Send CUDA contexts
    /// stay on their original device thread. Inspectors run on CPU supervisors.
    /// A rejected answer never unlocks a dependent task. Independent requests
    /// may finish in any order. Run repeatedly for a continuous application.
    pub fn run<F>(
        &mut self,
        mode: Mode,
        tasks: &[Task],
        devices: &[Device],
        initialize: impl Fn(Device) -> Result<F, &'static str> + Sync,
        inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
    ) -> Result<Delivery, &'static str>
    where
        F: FnMut(&[Work]) -> Batch,
    {
        self.schedule(mode, tasks, devices, initialize, inspect, None)
    }

    /// Devices and caps that no run can do without, whatever its tasks.
    fn resources(&self, devices: &[Device]) -> Result<(), &'static str> {
        if self.max_supervisors == 0
            || self.max_batch == 0
            || devices.is_empty()
            || devices.iter().enumerate().any(|(i, d)| {
                !matches!(d.route, Route::Cpu | Route::Gpu) || devices[..i].contains(d)
            })
        {
            return Err("invalid or duplicate resources");
        }
        Ok(())
    }

    /// The plan of these tasks, if these devices and budgets can carry it out.
    fn admit(&self, mode: Mode, tasks: &[Task], devices: &[Device]) -> Result<Plan, &'static str> {
        self.resources(devices)?;
        let plan = Plan::new(tasks, mode)?;
        if plan
            .nodes
            .iter()
            .any(|n| n.job.bytes().unwrap() > self.max_in_flight_bytes.min(self.max_item_bytes))
        {
            return Err("task exceeds admission budget");
        }
        if plan.nodes.iter().any(|n| {
            !devices.iter().any(|d| {
                d.route == n.job.preferred
                    || (n.job.flexible && matches!(mode, Mode::Active | Mode::Auto))
            })
        }) {
            return Err("required worker unavailable");
        }
        Ok(plan)
    }

    fn schedule<F>(
        &mut self,
        mode: Mode,
        tasks: &[Task],
        devices: &[Device],
        initialize: impl Fn(Device) -> Result<F, &'static str> + Sync,
        inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
        sink: Option<&mut Sink<'_>>,
    ) -> Result<Delivery, &'static str>
    where
        F: FnMut(&[Work]) -> Batch,
    {
        let start = Instant::now();
        let mut plan = self.admit(mode, tasks, devices)?;
        if sink.is_some() {
            for id in plan.outputs.drain(..) {
                plan.nodes[id].readers -= 1;
            }
        }
        if matches!(mode, Mode::Active | Mode::Auto) {
            plan.partition = self.partition;
        }
        let mut stats = Stats {
            requested: tasks.len(),
            common_steps: plan.repeats,
            avoided: tasks.len() - plan.nodes.len(),
            shared_between_teams: plan
                .nodes
                .iter()
                .filter(|n| {
                    n.consumers
                        .iter()
                        .any(|&i| tasks[i].team != tasks[n.original].team)
                })
                .count(),
            learned_samples: self.model.len(),
            ..Stats::default()
        };
        if !tasks.is_empty() {
            self.execute(
                start,
                mode,
                tasks,
                devices,
                &initialize,
                &inspect,
                &mut plan,
                &mut stats,
                sink,
            )?;
        }
        if stats.cpu + stats.gpu > 0 {
            // The file holds scheduling hints only, and every answer is here: a failed write must not lose them.
            let _ = self.model.save();
        }
        let reports = plan
            .outputs
            .iter()
            .map(|&id| plan.nodes[id].answer.clone().unwrap())
            .collect();
        stats.elapsed = start.elapsed();
        Ok(Delivery { reports, stats })
    }
}
