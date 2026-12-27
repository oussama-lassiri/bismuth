//! Per-device hints only. Concurrent sessions may lose samples; neither a
//! damaged nor an unavailable hint can authorize delivery of a result.
use super::Widths;
use crate::supervisor::{
    manager::{digest, Manifest},
    storage, unsigned_zero,
};
use std::path::PathBuf;

pub(super) struct History {
    root: PathBuf,
    platform: [u8; 32],
    record: Option<(PathBuf, [u8; 32])>,
}

impl History {
    pub fn new(root: PathBuf, platform: [u8; 32]) -> Self {
        Self {
            root,
            platform,
            record: None,
        }
    }

    // True when this session's cold first invocation must not be sampled.
    pub fn open(&mut self, field: [u8; 32], tol: f64, budget: u64, w: &mut Widths) -> bool {
        if self.record.is_some() {
            return false;
        }
        let mut m = Manifest::default();
        m.update(b"strip-width/v1");
        m.update(&self.platform);
        m.update(&field);
        m.update(&unsigned_zero(tol).to_le_bytes());
        m.update(&budget.to_le_bytes());
        let key = m.finish();
        let name: String = key.iter().map(|b| format!("{b:02x}")).collect();
        let file = self.root.join(format!("width-{name}.hint"));
        let loaded = std::fs::metadata(&file)
            .ok()
            .filter(|m| m.len() == 114)
            .and_then(|_| std::fs::read(&file).ok())
            .and_then(|b| Self::decode(&b, &key));
        self.record = Some((file, key));
        if let Some(old) = loaded {
            *w = old;
            return w.seen < 7;
        }
        false
    }

    fn decode(b: &[u8], key: &[u8; 32]) -> Option<Widths> {
        if b.len() != 114
            || b[..32] != *key
            || digest(&b[..82]) != b[82..]
            || !(1..=30).contains(&b[32])
            || b[33] > 1
        {
            return None;
        }
        let mut w = Widths {
            seen: b[32] as usize,
            smaller: b[33] == 1,
            ..Widths::default()
        };
        for (t, bytes) in w.times.iter_mut().zip(b[34..82].chunks_exact(8)) {
            *t = f64::from_le_bytes(bytes.try_into().ok()?);
            if !t.is_finite() || *t < 0. {
                return None;
            }
        }
        Some(w)
    }

    pub fn save(&self, w: &Widths) {
        let Some((file, key)) = &self.record else {
            return;
        };
        let mut data = key.to_vec();
        data.extend([w.seen as u8, u8::from(w.smaller)]);
        for t in w.times {
            data.extend(t.to_le_bytes());
        }
        let _ = storage::atomic_write(file, &[&data, &digest(&data)]);
    }
}

#[test]
fn restores_partial_and_complete_probes_only_for_exact_scope() {
    let dir = std::env::temp_dir().join(format!("width-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let mut w = Widths::default();
    let mut h = History::new(dir.clone(), [1; 32]);
    assert!(!h.open([2; 32], 1e-10, 32, &mut w));
    for t in [10., 4., 4., 4.] {
        w.record(t);
    }
    h.save(&w);
    let mut restored = Widths::default();
    let mut next = History::new(dir.clone(), [1; 32]);
    assert!(next.open([2; 32], 1e-10, 32, &mut restored));
    assert_eq!(restored.seen, 4);
    for _ in 0..3 {
        restored.record(1.);
    }
    next.save(&restored);
    let read = |platform, field, tol, budget| {
        let mut w = Widths::default();
        History::new(dir.clone(), [platform; 32]).open([field; 32], tol, budget, &mut w);
        w.split()
    };
    assert!(read(1, 2, 1e-10, 32));
    assert!(!read(3, 2, 1e-10, 32));
    assert!(!read(1, 3, 1e-10, 32));
    assert!(!read(1, 2, 1e-9, 32));
    assert!(!read(1, 2, 1e-10, 0));
    let key = |tol| {
        let mut h = History::new(dir.clone(), [1; 32]);
        h.open([2; 32], tol, 32, &mut Widths::default());
        h.record.unwrap().1
    };
    assert_eq!(key(0.0), key(-0.0));
    let file = next.record.unwrap().0;
    let mut bytes = std::fs::read(&file).unwrap();
    bytes[33] ^= 1;
    std::fs::write(file, bytes).unwrap();
    assert!(!read(1, 2, 1e-10, 32));
    std::fs::remove_dir_all(dir).unwrap();
}
