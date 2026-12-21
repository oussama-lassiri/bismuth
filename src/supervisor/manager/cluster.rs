//! Cooperating allocations share answers, never raw pointers or device numbers.
use super::{Duration, Instant, Manager, PathBuf};

impl Manager {
    /// Every participant submits the same plan. Matching IDs and atomic claims,
    /// not the rank assignment, determine whether work is safe to share.
    pub fn cluster(
        environment: u64,
        retained: usize,
        directory: PathBuf,
        rank: usize,
        size: usize,
    ) -> Result<Self, &'static str> {
        if rank >= size || directory.as_os_str().is_empty() {
            return Err("invalid cluster assignment");
        }
        let mut manager = Self::new(environment, retained, Some(directory));
        manager.partition = Some((rank, size));
        Ok(manager)
    }

    /// Use from an srun step, one process per independent allocation.
    pub fn slurm(
        environment: u64,
        retained: usize,
        directory: PathBuf,
    ) -> Result<Self, &'static str> {
        let number = |key| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.parse().ok())
                .ok_or("missing Slurm rank or task count")
        };
        Self::cluster(
            environment,
            retained,
            directory,
            number("SLURM_PROCID")?,
            number("SLURM_NTASKS")?,
        )
    }
}

pub(super) struct Wait {
    start: Instant,
    interval: u64,
    seed: u64,
}

impl Wait {
    pub fn new(start: Instant, id: usize) -> Self {
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        Self {
            start,
            interval: 20,
            seed: time.as_nanos() as u64 ^ u64::from(std::process::id()) ^ id as u64,
        }
    }

    pub fn next(&mut self, now: Instant, timeout: Duration) -> Result<Instant, &'static str> {
        let left = timeout.saturating_sub(now.duration_since(self.start));
        if left.is_zero() {
            return Err("peer did not publish before timeout");
        }
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let jitter = (self.seed >> 32) % (1 + self.interval / 4);
        let delay = Duration::from_millis(self.interval - jitter);
        self.interval = (self.interval * 2).min(2000);
        Ok(now + delay.min(left))
    }
}
