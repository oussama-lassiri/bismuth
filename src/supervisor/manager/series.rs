//! Split a distillation workload by source, not a second approximate solver.
//! Each batch uses the same checked CPU or GPU path as standalone Series.
use super::{Delivery, Device, Job, Manager, Manifest, Mode, Output, Route, Task, Work};
use crate::supervisor::{
    distill::{Cuda, Series},
    Supervisor,
};

impl Manager {
    /// One report per requested start, including repeated requests. job.id
    /// identifies the common operator and immutable basis, NOT the start list.
    /// The caller can compute it once when loading the configuration.
    /// open_gpu sets the thread's current device and returns its worker and
    /// an owning guard that keeps the context alive until this thread exits.
    #[allow(clippy::too_many_arguments)]
    pub fn run_series<'a, G>(
        &mut self,
        mode: Mode,
        series: &Series<'a>,
        job: Job,
        teams: &[u64],
        devices: &[Device],
        open_gpu: impl Fn(usize) -> Result<(Cuda<'a>, G), &'static str> + Sync,
        inspect: impl Fn(usize, &[[f64; 2]]) -> bool + Sync,
    ) -> Result<Delivery, &'static str> {
        if teams.len() != series.starts.len() || teams.is_empty() {
            return Err("one team per source required");
        }
        let [lt, x, y, z] = series.op.lat.dims;
        let n = series.vectors;
        if n == 0
            || n > 3 * x * y * z
            || n > i32::MAX as usize / 4
            || !(1..=32).contains(&series.batch)
            || series.iterations < 0
            || (3 * x * y * z)
                .checked_mul(lt)
                .and_then(|len| len.checked_mul(n))
                != Some(series.basis.len())
        {
            return Err("invalid source geometry");
        }
        let rows = (4 * n)
            .checked_mul(4 * n)
            .and_then(|r| r.checked_mul(lt))
            .ok_or("report too large")?;
        let mut common = Manifest::default();
        common.update(b"bismuth/series/v1");
        common.update(&job.id);
        for size in [lt, x, y, z, n, series.batch, series.iterations as usize] {
            common.update(&(size as u64).to_le_bytes());
        }
        let mut tasks = Vec::new();
        for (&start, &team) in series.starts.iter().zip(teams) {
            if start < 0 || start as usize >= lt {
                return Err("invalid start");
            }
            let mut identity = common.clone();
            identity.update(&start.to_le_bytes());
            let mut task = Task::new(
                Job {
                    id: identity.finish(),
                    rows,
                    cols: 1,
                    ..job
                },
                team,
            );
            task.group = Some(0);
            tasks.push(task);
        }
        self.run(
            mode,
            &tasks,
            devices,
            |device| {
                let mut gpu = if device.route == Route::Gpu {
                    Some(open_gpu(device.index)?)
                } else {
                    None
                };
                let local = Supervisor::new(0, None);
                Ok(move |work: &[Work]| {
                    let starts: Vec<_> = work.iter().map(|w| series.starts[w.index]).collect();
                    let batch = Series {
                        starts: &starts,
                        ..*series
                    };
                    let local_mode = if matches!(mode, Mode::Active | Mode::Auto) {
                        Mode::Active
                    } else {
                        Mode::Observe
                    };
                    // Private zero-retention pass: solver checks first, then the
                    // manager inspects each complete column before publication.
                    let table = batch.submit(
                        &local,
                        local_mode,
                        Job {
                            preferred: device.route,
                            flexible: false,
                            ..job
                        },
                        gpu.as_mut().map(|(worker, _)| worker),
                        |_| true,
                    )?;
                    let bytes = gpu
                        .as_ref()
                        .and_then(|(g, _)| g.stats)
                        .map_or(0, |s| s.basis_bytes.saturating_add(s.result_bytes));
                    Ok(table
                        .view()
                        .2
                        .chunks_exact(rows)
                        .enumerate()
                        .map(|(i, col)| Output {
                            values: col.to_vec(),
                            transferred: if i == 0 { bytes } else { 0 },
                        })
                        .collect())
                })
            },
            |i, table| inspect(i, table.view().2),
        )
    }
}
