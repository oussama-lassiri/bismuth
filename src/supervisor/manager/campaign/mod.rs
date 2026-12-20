//! Automatic scheduling from physics requests. No caller-generated task keys.
//! Keep a Campaign for one operator and basis, and a Manager across campaigns.
mod checkpoint;
mod gpu;
pub use checkpoint::{Assignment, Checkpoints, Part, Progress};
mod identity;
mod plan;
#[cfg(test)]
mod tests;

use super::{Delivery, Device, Job, Manager, Manifest, Mode, Output, Route, Task, Work};
use crate::complex::{meson_correlators, MesonOp, MesonTable};
use crate::dirac::op::DiracOp;
use crate::supervisor::distill::Series;
pub use gpu::{Gpu, StripFn};

#[derive(Clone, Copy)]
pub enum Request<'a> {
    /// All sinks, flattened in Series order.
    Slice { team: u64, start: usize },
    /// One column-major matrix, no output for the other sinks.
    Sink { team: u64, start: usize, end: usize },
    /// Connected table, solving both directions rather than inferring the reverse.
    Connected {
        team: u64,
        start: usize,
        end: usize,
        sink: &'a [MesonOp<'a>],
        source: &'a [MesonOp<'a>],
    },
}

pub struct Campaign<'a> {
    series: Series<'a>,
    id: [u8; 32],
}

type Strip = Part;

impl Strip {
    fn len(self, s: &Series) -> usize {
        s.op.lat.dims[0] * self.count * 4 * s.vectors
    }

    fn cpu(self, s: &Series, tol: f64) -> Result<Output, &'static str> {
        let parts = s.cpu_columns(self.start, self.first..self.first + self.count, tol)?;
        Ok(Output {
            values: parts.into_iter().flatten().collect(),
            transferred: 0,
        })
    }
}

impl<'a> Campaign<'a> {
    /// Import once. The request list, not Series.starts, selects the times.
    pub fn new(s: &Series<'a>) -> Result<Self, &'static str> {
        let lat = &s.op.lat;
        let n = s.vectors;
        let lt = lat.dims[0];
        if lt == 0
            || lt > i32::MAX as usize
            || n == 0
            || n > i32::MAX as usize / 4
            || !(1..=32).contains(&s.batch)
            || s.iterations < 0
            || lat.vol.checked_mul(3).and_then(|v| v.checked_mul(n)) != Some(s.basis.len())
            || n > 3 * lat.vol / lt
            || (4 * n)
                .checked_mul(4 * n)
                .and_then(|v| v.checked_mul(lt))
                .is_none_or(|v| v > isize::MAX as usize / 16)
        {
            return Err("invalid campaign geometry");
        }
        Ok(Self {
            series: Series { starts: &[], ..*s },
            id: identity::fingerprint(s)?,
        })
    }

    /// Job.id namespaces conventions (e.g. build/reproducibility); shapes,
    /// inputs and dependencies are bound automatically. Include a CPU team
    /// for assembly. Inspect receives each final report in request numbering.
    #[allow(clippy::too_many_arguments)]
    pub fn run<G>(
        &self,
        manager: &mut Manager,
        mode: Mode,
        requests: &[Request],
        job: Job,
        devices: &[Device],
        open_gpu: impl Fn(usize) -> Result<Gpu<'a, G>, &'static str> + Sync,
        inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
    ) -> Result<Delivery, &'static str> {
        let graph = plan::Graph::build(self, requests, job)?;
        self.dispatch(manager, mode, &graph, job, devices, open_gpu, inspect, None)
    }

    /// Hand off each approved answer on this thread, in completion order.
    /// No final answer list is retained. An error stops further deliveries;
    /// previous successful deliveries remain valid.
    #[allow(clippy::too_many_arguments)]
    pub fn stream<G>(
        &self,
        manager: &mut Manager,
        mode: Mode,
        requests: &[Request],
        job: Job,
        devices: &[Device],
        open_gpu: impl Fn(usize) -> Result<Gpu<'a, G>, &'static str> + Sync,
        inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
        mut emit: impl FnMut(usize, &MesonTable) -> Result<(), &'static str>,
    ) -> Result<super::Stats, &'static str> {
        let graph = plan::Graph::build(self, requests, job)?;
        let mut deliver = |i: usize, t: &MesonTable| match graph.final_index[i] {
            Some(index) => emit(index, t),
            None => Ok(()),
        };
        Ok(self
            .dispatch(
                manager,
                mode,
                &graph,
                job,
                devices,
                open_gpu,
                inspect,
                Some(&mut deliver),
            )?
            .stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch<G>(
        &self,
        manager: &mut Manager,
        mode: Mode,
        graph: &plan::Graph,
        job: Job,
        devices: &[Device],
        open_gpu: impl Fn(usize) -> Result<Gpu<'a, G>, &'static str> + Sync,
        inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
        sink: Option<&mut super::Sink<'_>>,
    ) -> Result<Delivery, &'static str> {
        let s = &self.series;
        let ops = &graph.ops;
        let directory = manager.directory.as_ref().map(|d| d.join("tuning"));
        let environment = manager.environment;
        manager.schedule(
            mode,
            &graph.tasks,
            devices,
            |device| {
                let mut gpu = if device.route == Route::Gpu {
                    let gpu = open_gpu(device.index)?;
                    Some(gpu.with_default_history(directory.as_deref(), environment, device.index))
                } else {
                    None
                };
                let mut scratch = Vec::new();
                Ok(move |batch: &[Work]| {
                    batch
                        .iter()
                        .map(|w| match &ops[w.index] {
                            plan::Op::Solve(p) => match &mut gpu {
                                Some(g) => g.solve(self, *p, job.tolerance, mode),
                                None => p.cpu(s, job.tolerance),
                            },
                            op => op.finish(w, s, &mut scratch),
                        })
                        .collect()
                })
            },
            |i, table| graph.final_index[i].is_none_or(|r| inspect(r, table)),
            sink,
        )
    }
}
