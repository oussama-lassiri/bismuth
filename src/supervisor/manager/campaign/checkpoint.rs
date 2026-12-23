//! Decentralized producers. No allocation owns the queue or waits at a barrier.
use super::super::{lease, lease::Lease, storage, Plan};
use super::{
    plan::{Graph, Op},
    Campaign, Gpu, Job, MesonTable, Mode, Request, Route,
};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct Assignment {
    pub rank: usize,
    pub workers: usize,
    /// Finish an in-progress strip, but stop taking new work at this instant.
    pub deadline: Option<Instant>,
}

#[derive(Default, Debug)]
pub struct Progress {
    pub completed: usize,
    pub restored: usize,
    pub stolen: usize,
    pub busy: usize,
    pub deferred: usize,
    pub stopped: bool,
    pub transferred: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub start: usize,
    pub first: usize,
    pub count: usize,
}

pub struct Checkpoints<'c, 'a> {
    campaign: &'c Campaign<'a>,
    dir: PathBuf,
    work: Vec<(Part, Job)>,
}

impl<'a> Campaign<'a> {
    /// Build the same leaf identities used by run/stream. Input order is
    /// preserved, repeated starts are coalesced. Use a private shared directory.
    pub fn checkpoints(
        &self,
        dir: PathBuf,
        starts: &[usize],
        job: Job,
    ) -> Result<Checkpoints<'_, 'a>, &'static str> {
        if starts.is_empty() || dir.as_os_str().is_empty() {
            return Err("empty checkpoint plan");
        }
        let requests: Vec<_> = starts
            .iter()
            .map(|&start| Request::Slice { team: 0, start })
            .collect();
        let graph = Graph::build(self, &requests, job)?;
        let plan = Plan::new(&graph.tasks, Mode::Active)?;
        let work = plan
            .nodes
            .into_iter()
            .filter_map(|n| match graph.ops[n.original] {
                Op::Solve(p) => Some((p, n.job)),
                _ => None,
            })
            .collect();
        Ok(Checkpoints {
            campaign: self,
            dir,
            work,
        })
    }
}

impl<'a> Checkpoints<'_, 'a> {
    /// Planned locations, not evidence that a file exists or is valid.
    pub fn records(&self) -> impl Iterator<Item = (Part, PathBuf)> + '_ {
        self.work
            .iter()
            .map(|&(part, job)| (part, storage::path(&self.dir, job.key())))
    }

    /// Visit every strip in plan order, holding one record at a time.
    /// Only a successful return certifies completeness. On failure a prefix
    /// may have been delivered; downstream sinks should be idempotent.
    pub fn verify(
        &self,
        mut visit: impl FnMut(Part, &MesonTable) -> Result<(), &'static str>,
    ) -> Result<usize, &'static str> {
        for &(part, job) in &self.work {
            let path = storage::path(&self.dir, job.key());
            let table = storage::load(&path, job).map_err(|error| lease::blocked(error, &path))?;
            visit(part, &table)?;
        }
        Ok(self.work.len())
    }

    /// Validate our stripe and steal missing work. A peer's existing file
    /// is deferred, NOT counted as verified. Finish with one verify pass.
    /// Open the GPU lazily so restart with no work needs no CUDA context.
    pub fn produce<G>(
        &self,
        assignment: Assignment,
        open: impl FnOnce() -> Result<Gpu<'a, G>, &'static str>,
        mut inspect: impl FnMut(Part, &MesonTable) -> bool,
    ) -> Result<Progress, &'static str> {
        let Assignment {
            rank,
            workers,
            deadline,
        } = assignment;
        if rank >= workers {
            return Err("invalid checkpoint assignment");
        }
        std::fs::create_dir_all(&self.dir).map_err(|_| "cannot create checkpoint directory")?;
        let mut stats = Progress::default();
        let mut open = Some(open);
        let mut gpu = None;
        let local = |i: &usize| *i % workers == rank;
        let all = 0..self.work.len();
        for index in all.clone().filter(local).chain(all.filter(|i| !local(i))) {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                stats.stopped = true;
                break;
            }
            let (part, job) = self.work[index];
            let path = storage::path(&self.dir, job.key());
            let steal = !local(&index);
            if steal && path.try_exists().map_err(|_| "cannot stat checkpoint")? {
                stats.deferred += 1;
                continue;
            }
            let Some(_lease) = Lease::take(&path)? else {
                stats.busy += 1;
                continue;
            };
            if let Ok(table) = storage::load(&path, job) {
                if inspect(part, &table) {
                    stats.restored += 1;
                    continue;
                }
            }
            let output = if job.preferred == Route::Gpu {
                if let Some(init) = open.take() {
                    gpu = Some(init()?);
                }
                gpu.as_mut()
                    .unwrap()
                    .solve(self.campaign, part, job.tolerance, Mode::Auto)?
            } else {
                part.cpu(&self.campaign.series, job.tolerance)?
            };
            let table = MesonTable::from_checked(job.id, job.rows, job.cols, output.values)?;
            if !inspect(part, &table) {
                return Err("strip inspection failed");
            }
            storage::save(&self.dir, job.key(), &table)
                .map_err(|_| "checkpoint publication failed")?;
            stats.completed += 1;
            stats.stolen += usize::from(steal);
            stats.transferred = stats.transferred.saturating_add(output.transferred);
        }
        Ok(stats)
    }
}
