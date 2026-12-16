//! CPU and optional CUDA workers for a series of perambulator slices.
//! One report column per start, ordered as supplied. Within a column:
//! sink time, source spin/vector, sink spin/vector (last index fastest).
use super::{Answer, Job, Mode, Output, Route, Supervisor};
use crate::dirac::{
    distill::{stream_slice, DistillationBasis},
    op::DiracOp,
    solver::solve_mrhs_bicgstab,
};
use std::ffi::c_void;

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub basis_bytes: u64,
    pub result_bytes: u64,
    pub delivery_waits: u64,
    pub streamed_sources: u64,
    pub delivery_ms: f64,
    pub worst_residual: f64,
}

/// Signature of dirac_gpu_distill_series from gpu/distill_series.h.
pub type SeriesFn = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const i32,
    i32,
    i32,
    i32,
    f64,
    i32,
    *const f64,
    *const *mut f64,
    i32,
    u64,
    *mut Stats,
) -> i32;

pub struct Cuda<'a> {
    op: &'a DiracOp,
    ctx: *mut c_void,
    run: SeriesFn,
    pub basis_budget: u64,
    pub group_returns: bool,
    /// Last GPU attempt, None on a CPU-only or reused delivery.
    pub stats: Option<Stats>,
}

impl<'a> Cuda<'a> {
    /// # Safety
    /// Supply the matching series symbol and a live GPU context built from
    /// this exact operator. Keep both alive on the correct device until drop.
    pub unsafe fn new(op: &'a DiracOp, ctx: *mut c_void, run: SeriesFn) -> Self {
        Self {
            op,
            ctx,
            run,
            basis_budget: u64::MAX,
            group_returns: false,
            stats: None,
        }
    }
}

pub struct Series<'a> {
    pub op: &'a DiracOp,
    pub starts: &'a [i32],
    /// Flattened [time][vector][spatial colour]. Borrowed for this call only.
    pub basis: &'a [[f64; 2]],
    pub vectors: usize,
    pub batch: usize,
    pub iterations: i32,
}

impl Series<'_> {
    /// job.id must identify the field, operator, exact patterns, ordered starts
    /// and required conventions. Shape is derived here, not trusted from job.
    pub fn submit(
        &self,
        supervisor: &Supervisor,
        mode: Mode,
        mut job: Job,
        mut gpu: Option<&mut Cuda<'_>>,
        inspect: impl Fn(&[[f64; 2]]) -> bool,
    ) -> Answer {
        let [lt, x, y, z] = self.op.lat.dims;
        let v3 = x * y * z;
        let n = self.vectors;
        if let Some(worker) = gpu.as_mut() {
            worker.stats = None;
            if !std::ptr::eq(worker.op, self.op) {
                return Err("GPU operator mismatch");
            }
        } else if job.preferred == Route::Gpu {
            return Err("missing GPU");
        } else {
            job.flexible = false;
        }
        if n == 0
            || n > 3 * v3
            || n > i32::MAX as usize / 4
            || !(1..=32).contains(&self.batch)
            || self.iterations < 0
            || self.starts.len() > i32::MAX as usize
            || self.starts.iter().any(|&t| t < 0 || t as usize >= lt)
            || (3 * v3).checked_mul(lt).and_then(|len| len.checked_mul(n)) != Some(self.basis.len())
        {
            return Err("invalid series");
        }
        job.rows = (4 * n)
            .checked_mul(4 * n)
            .and_then(|r| r.checked_mul(lt))
            .ok_or("report too large")?;
        job.cols = self.starts.len();
        supervisor.dispatch(
            mode,
            job,
            |route, mode| {
                let count = job.rows * job.cols;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(count)
                    .map_err(|_| "report allocation failed")?;
                if route == Route::Cpu {
                    let basis = DistillationBasis {
                        lt,
                        v3,
                        n_ev: n,
                        vecs: self
                            .basis
                            .chunks_exact(3 * v3 * n)
                            .map(<[_]>::to_vec)
                            .collect(),
                    };
                    for &t in self.starts {
                        let result =
                            stream_slice(self.op, &basis, t as usize, self.batch, false, |rhs| {
                                let (x, s) = solve_mrhs_bicgstab(
                                    self.op,
                                    rhs,
                                    job.tolerance,
                                    self.iterations as usize,
                                );
                                if !s.converged
                                    || !s.max_true_rel_res.is_finite()
                                    || s.max_true_rel_res > job.tolerance
                                {
                                    return Err("CPU solve failed");
                                }
                                Ok(x)
                            })?;
                        values.extend(result.into_iter().flatten());
                    }
                    return Ok(Output {
                        values,
                        transferred: 0,
                    });
                }
                let worker = gpu.as_mut().ok_or("missing GPU")?;
                values.resize(count, [f64::NAN; 2]);
                let pointers: Vec<_> = values
                    .chunks_exact_mut(job.rows)
                    .map(|p| p.as_mut_ptr().cast())
                    .collect();
                let policy = if mode != Mode::Active {
                    0
                } else if worker.group_returns {
                    2
                } else {
                    1
                };
                let _timer = super::monitor::enter("gpu.distill_series");
                let mut stats = Stats::default();
                // SAFETY: Cuda binds context and function to this operator. All inputs
                // are size checked and live, outputs are disjoint whole slices, and
                // the series call synchronizes before returning.
                let rc = unsafe {
                    (worker.run)(
                        worker.ctx,
                        job.cols as i32,
                        self.starts.as_ptr(),
                        n as i32,
                        self.batch as i32,
                        4,
                        job.tolerance,
                        self.iterations,
                        self.basis.as_ptr().cast(),
                        pointers.as_ptr(),
                        policy,
                        worker.basis_budget,
                        &mut stats,
                    )
                };
                worker.stats = Some(stats);
                if rc != 0
                    || !stats.worst_residual.is_finite()
                    || stats.worst_residual > job.tolerance
                {
                    return Err("GPU solve failed");
                }
                Ok(Output {
                    values,
                    transferred: stats.basis_bytes.saturating_add(stats.result_bytes),
                })
            },
            inspect,
        )
    }
}
