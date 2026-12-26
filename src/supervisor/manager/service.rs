//! CPU-only stages run independently from arithmetic, including during GPU work.
use super::{storage, Job, MesonTable, Output, Report};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use super::lease::Lease;

pub(super) struct Packet {
    pub id: usize,
    pub job: Job,
    pub consumers: Vec<usize>,
    pub lease: Option<Lease>,
}

pub(super) enum Duty {
    Prepare(Option<Report>),
    Check(usize, Duration, Output),
}

pub(super) enum Outcome {
    Claimed,
    Peer,
    Retry,
    Memory(Report),
    Disk(Report),
    Computed(Report, usize, Duration),
}

impl Packet {
    pub fn process(
        &mut self,
        task: Duty,
        dir: Option<&Path>,
        inspect: &(impl Fn(usize, &MesonTable) -> bool + Sync),
    ) -> Result<Outcome, &'static str> {
        let job = self.job;
        let check = |table: &MesonTable| self.consumers.iter().all(|&i| inspect(i, table));
        match task {
            Duty::Prepare(cached) => {
                if let Some(answer) = cached {
                    if check(&answer) {
                        return Ok(Outcome::Memory(answer));
                    }
                }
                if let Some(dir) = dir {
                    fs::create_dir_all(dir).map_err(|_| "cannot create work directory")?;
                    let path = storage::path(dir, job.key());
                    let stored = || storage::load(&path, job).ok().filter(&check).map(Arc::new);
                    // Files appear complete or not at all, so a finished one needs no reservation.
                    if let Some(table) = stored() {
                        return Ok(Outcome::Disk(table));
                    }
                    self.lease = Lease::take(&path)?;
                    if self.lease.is_none() {
                        return Ok(Outcome::Peer);
                    }
                    // Inspect again AFTER election: the previous worker may
                    // just have finished publishing this file.
                    if let Some(table) = stored() {
                        return Ok(Outcome::Disk(table));
                    }
                }
                Ok(Outcome::Claimed)
            }
            Duty::Check(worker, elapsed, output) => {
                let Ok(table) = MesonTable::from_checked(
                    job.id,
                    job.rows,
                    job.cols,
                    output.values.into_boxed_slice().into_vec(),
                ) else {
                    return Ok(Outcome::Retry);
                };
                if !check(&table) {
                    return Ok(Outcome::Retry);
                }
                if let Some(dir) = dir {
                    storage::save(dir, job.key(), &table)
                        .map_err(|_| "cannot publish verified result")?;
                }
                Ok(Outcome::Computed(Arc::new(table), worker, elapsed))
            }
        }
    }
}
