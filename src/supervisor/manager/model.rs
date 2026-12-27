//! Bounded, hardware-specific history. Corruption only loses timing hints.
use super::{digest, unsigned_zero, Device, Job, Route};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

const LIMIT: usize = 512;
type Sample = [u64; 7];

pub(super) struct Model {
    file: Option<PathBuf>,
    history: VecDeque<Sample>,
}

impl Model {
    pub fn open(environment: u64, dir: Option<&Path>) -> Self {
        let file = dir.map(|d| d.join(format!("rates-v1-{environment:016x}")));
        let mut history = VecDeque::new();
        if let Some(data) = file.as_ref().and_then(|path| {
            (path.metadata().ok()?.len() <= 32 + 56 * LIMIT as u64)
                .then(|| fs::read(path).ok())
                .flatten()
        }) {
            if data.len() >= 32 && (data.len() - 32) % 56 == 0 && digest(&data[32..]) == data[..32]
            {
                for row in data[32..].chunks_exact(56) {
                    history.push_back(std::array::from_fn(|i| {
                        u64::from_le_bytes(row[8 * i..8 * i + 8].try_into().unwrap())
                    }));
                }
            }
        }
        Self { file, history }
    }

    pub fn save(&self) -> Result<(), &'static str> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        let mut data = vec![0; 32];
        for row in &self.history {
            for x in row {
                data.extend(x.to_le_bytes());
            }
        }
        let checksum = digest(&data[32..]);
        data[..32].copy_from_slice(&checksum);
        super::storage::atomic_write(file, &[&data]).map_err(|_| "cannot persist manager timings")
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    fn sample(j: Job, d: Device) -> Sample {
        [
            j.class,
            j.rows as u64,
            j.cols as u64,
            unsigned_zero(j.tolerance).to_bits(),
            u64::from(d.route == Route::Gpu),
            d.index as u64,
            0,
        ]
    }

    pub fn record(&mut self, j: Job, d: Device, duration: Duration) {
        let mut s = Self::sample(j, d);
        s[6] = duration.as_nanos().clamp(1, u64::MAX as u128) as u64;
        if self.history.len() == LIMIT {
            self.history.pop_front();
        }
        self.history.push_back(s);
    }

    pub fn cost(&self, j: Job, d: Device) -> Option<Duration> {
        let key = Self::sample(j, d);
        let mut times: Vec<_> = self
            .history
            .iter()
            .rev()
            .filter(|s| s[..6] == key[..6])
            .take(9)
            .map(|s| s[6])
            .collect();
        times.sort_unstable();
        (times.len() >= 3).then(|| Duration::from_nanos(times[times.len() / 2]))
    }
}
