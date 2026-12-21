use super::{Campaign, DiracOp, Mode, Output, Strip};
use crate::supervisor::{distill::Stats, monitor::enter};
use std::ffi::c_void;
mod history;
use history::History;
use std::ptr::null_mut;
use std::time::Instant;

pub type StripFn = unsafe extern "C" fn(
    *mut c_void,
    *mut *mut f64,
    i32,
    i32,
    i32,
    i32,
    i32,
    f64,
    i32,
    *const f64,
    *mut f64,
    u64,
    *mut Stats,
) -> i32;

/// Single-device session, constructed and destroyed on its worker thread.
/// Only Campaign can use it, so no other basis can reuse a live upload.
pub struct Gpu<'a, G> {
    op: &'a DiracOp,
    ctx: *mut c_void,
    run: StripFn,
    resident: *mut f64,
    pub basis_budget: u64,
    /// Disable probes when a fixed solve width is part of the contract.
    pub adaptive_width: bool,
    widths: Widths,
    history: Option<History>,
    _owner: G,
}

impl<'a, G> Gpu<'a, G> {
    /// # Safety
    /// Supply dirac_gpu_distill_strip and a context built from this exact op.
    /// The guard must keep both live and the same CUDA device current until drop.
    pub unsafe fn new(op: &'a DiracOp, ctx: *mut c_void, run: StripFn, guard: G) -> Self {
        Self {
            op,
            ctx,
            run,
            resident: null_mut(),
            basis_budget: u64::MAX,
            adaptive_width: true,
            widths: Widths::default(),
            history: None,
            _owner: guard,
        }
    }

    /// Reuse timing evidence, never answers. platform must identify the GPU
    /// model, driver and solver build. Configure before returning a fresh worker.
    pub fn remember_width(mut self, directory: std::path::PathBuf, platform: [u8; 32]) -> Self {
        self.history = Some(History::new(directory, platform));
        self
    }

    pub(super) fn with_default_history(
        mut self,
        directory: Option<&std::path::Path>,
        environment: u64,
        device: usize,
    ) -> Self {
        if let Some(dir) = directory {
            if self.history.is_none() {
                let mut m = super::Manifest::default();
                m.update(b"manager-device/v1");
                m.update(&environment.to_le_bytes());
                m.update(&(device as u64).to_le_bytes());
                self = self.remember_width(dir.to_owned(), m.finish());
            }
        }
        self
    }

    pub(super) fn solve(
        &mut self,
        campaign: &Campaign,
        p: Strip,
        tol: f64,
        mode: Mode,
    ) -> Result<Output, &'static str> {
        let s = &campaign.series;
        if !std::ptr::eq(self.op, s.op) || self.ctx.is_null() {
            return Err("strip context mismatch");
        }
        let mut values = vec![[f64::NAN; 2]; p.len(s)];
        let mut stats = Stats::default();
        let active = matches!(mode, Mode::Auto | Mode::Active);
        // Poly8 rounds up to 8, 16 or 32 lanes. Splitting eight already
        // launches the same tile twice, so there is no narrower team to try.
        let adaptive = self.adaptive_width && active && p.count == s.batch && s.batch > 8;
        let mut warming = false;
        if adaptive {
            if let Some(h) = &mut self.history {
                warming = h.open(campaign.id, tol, self.basis_budget, &mut self.widths);
            }
        }
        let split = adaptive && self.widths.split();
        let width = if split { p.count.div_ceil(2) } else { p.count };
        let timer = enter(if split {
            "gpu.strip.half"
        } else {
            "gpu.strip.full"
        });
        let before = Instant::now();
        // SAFETY: the private session binds a live context and one borrowed basis.
        // Validated strip indices fit i32. Output is [lt][count][4*n] complex
        // doubles. The synchronous call never retains host pointers.
        let rc = unsafe {
            (self.run)(
                self.ctx,
                &mut self.resident,
                p.start as i32,
                s.vectors as i32,
                p.first as i32,
                p.count as i32,
                width as i32,
                tol,
                s.iterations,
                s.basis.as_ptr().cast(),
                values.as_mut_ptr().cast(),
                self.basis_budget,
                &mut stats,
            )
        };
        if !active {
            self.release()?;
        }
        if rc != 0
            || !stats.worst_residual.is_finite()
            || stats.worst_residual < 0.
            || stats.worst_residual > tol
            || !values.iter().flatten().all(|v| v.is_finite())
        {
            return Err("GPU strip failed verification");
        }
        drop(timer);
        if adaptive && !warming {
            self.widths.record(before.elapsed().as_secs_f64());
            if let Some(h) = &mut self.history {
                h.save(&self.widths);
            }
        }
        Ok(Output {
            values,
            transferred: stats.basis_bytes.saturating_add(stats.result_bytes),
        })
    }
    fn release(&mut self) -> Result<(), &'static str> {
        if !self.resident.is_null() {
            // SAFETY: width/count zero is release only. The guard still owns
            // this device and this is the only owner of the uploaded buffer.
            let rc = unsafe {
                (self.run)(
                    self.ctx,
                    &mut self.resident,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0.,
                    0,
                    std::ptr::null(),
                    null_mut(),
                    0,
                    null_mut(),
                )
            };
            if rc != 0 {
                return Err("GPU basis release failed");
            }
        }
        Ok(())
    }
}

impl<G> Drop for Gpu<'_, G> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

/// Compare equal amounts of actual work; ignore initialization and tails.
/// Three trials of each, then keep the winner for 24 strips before rechecking.
#[derive(Default)]
struct Widths {
    seen: usize,
    times: [f64; 6],
    smaller: bool,
}

impl Widths {
    fn split(&self) -> bool {
        match self.seen {
            0..=3 => false,
            4..=6 => true,
            _ => self.smaller,
        }
    }
    fn record(&mut self, seconds: f64) {
        if (1..=6).contains(&self.seen) {
            self.times[self.seen - 1] = seconds;
        }
        if self.seen == 6 {
            for group in self.times.chunks_exact_mut(3) {
                group.sort_by(f64::total_cmp);
            }
            self.smaller = self.times[4] < 0.9 * self.times[1];
        }
        self.seen = if self.seen == 30 { 1 } else { self.seen + 1 };
    }
}

#[test]
fn changes_width_only_after_evidence_and_reconsiders() {
    let mut w = Widths::default();
    for t in [50., 1., 1., 1., 0.4, 2., 0.5] {
        w.record(t);
    }
    for _ in 0..24 {
        assert!(w.split());
        w.record(0.5);
    }
    for t in [1., 1., 1., 0.98, 1., 1.] {
        w.record(t);
    }
    assert!(!w.split());
}
