//! Timing affects scheduling only. Never infer that two answers are equal.
use super::{Duration, Job, Mode, Register, Route};

impl Register {
    pub(super) fn resolve(&self, mode: Mode, job: Job) -> Mode {
        if mode != Mode::Auto {
            return mode;
        }
        if self.ready.iter().any(|(id, _)| *id == job.key())
            || self.pending.contains_key(&job.key())
            || self.estimate(job, job.preferred).is_some()
        {
            Mode::Active
        } else {
            Mode::Observe
        }
    }

    pub(super) fn divert(&self, job: Job, route: Route, other: Route, index: usize) -> bool {
        let Some((running, since)) = self.busy[index] else {
            return false;
        };
        let (Some(a), Some(b)) = (self.estimate(job, route), self.estimate(job, other)) else {
            return false;
        };
        let wait = self
            .estimate(running, route)
            .unwrap_or_default()
            .saturating_sub(since.elapsed());
        b < (a + wait).mul_f64(0.9)
    }

    // Only successful, independent deliveries train a route. Recent samples
    // expire automatically, including old estimates after a change of load.
    pub(super) fn estimate(&self, job: Job, route: Route) -> Option<Duration> {
        let mut times: Vec<_> = self
            .events
            .iter()
            .rev()
            .filter(|e| {
                e.verified
                    && e.route == route
                    && e.job.class == job.class
                    && e.job.rows == job.rows
                    && e.job.cols == job.cols
                    && e.job.tolerance == job.tolerance
            })
            .take(9)
            .map(|e| e.elapsed.saturating_sub(e.queued))
            .collect();
        times.sort_unstable();
        (times.len() >= 3).then(|| times[times.len() / 2])
    }

    pub(super) fn recommend(&self, job: Job) -> Route {
        let first = job.preferred;
        if !job.flexible {
            return first;
        }
        let other = if first == Route::Cpu {
            Route::Gpu
        } else {
            Route::Cpu
        };
        if let (Some(a), Some(b)) = (self.estimate(job, first), self.estimate(job, other)) {
            if b < a.mul_f64(0.9) {
                return other;
            }
        }
        first
    }
}
