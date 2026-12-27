//! Optional private store. No scanning, no shared temp names, no partial reads.
use super::{manager::Manifest, unsigned_zero, Job, Key, MesonTable};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const OVERHEAD: usize = 100;

fn checksum(tolerance: &[u8], table: &[u8]) -> [u8; 32] {
    let mut m = Manifest::default();
    m.update(tolerance);
    m.update(table);
    m.finish()
}

pub(super) fn path(dir: &Path, Key(id, rows, cols, tol): Key) -> PathBuf {
    let name: String = id.iter().map(|b| format!("{b:02x}")).collect();
    dir.join(format!("{name}-{rows}x{cols}-{tol:016x}.bismes"))
}

pub(super) fn load(path: &Path, job: Job) -> Result<MesonTable, &'static str> {
    let file = File::open(path).map_err(|_| "cannot open report")?;
    let size = (job.bytes().unwrap() + OVERHEAD) as u64;
    if file.metadata().map_err(|_| "report metadata")?.len() != size {
        return Err("wrong report size");
    }
    let mut bytes = Vec::new();
    file.take(size + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "cannot read report")?;
    if bytes.len() as u64 != size || bytes[..8] != unsigned_zero(job.tolerance).to_le_bytes() {
        return Err("wrong report accuracy");
    }
    let (record, sum) = bytes.split_at(bytes.len() - 32);
    if checksum(&record[..8], &record[8..]) != sum {
        return Err("wrong report digest");
    }
    let table = MesonTable::decode(job.id, &record[8..])?;
    let (rows, cols, _) = table.view();
    if (rows, cols) != (job.rows, job.cols) {
        return Err("wrong report shape");
    }
    Ok(table)
}

pub(super) fn save(dir: &Path, key: Key, table: &MesonTable) -> io::Result<()> {
    let tolerance = key.3.to_le_bytes();
    let data = table.encode();
    atomic_write(
        &path(dir, key),
        &[&tolerance, &data, &checksum(&tolerance, &data)],
    )
}

pub(super) fn atomic_write(destination: &Path, parts: &[&[u8]]) -> io::Result<()> {
    // The parent of a bare file name is the empty path, which names no directory.
    let dir = match destination.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(dir)?;
    let temp = dir.join(format!(
        ".report-{}-{}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = File::create_new(&temp)?;
    let write = || {
        for part in parts {
            file.write_all(part)?;
        }
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, destination)?;
        #[cfg(unix)]
        File::open(dir)?.sync_all()?;
        Ok(())
    };
    let result = write();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}
