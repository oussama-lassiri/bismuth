//! Publish a NONEMPTY directory in one rename. POSIX rename cannot replace
//! a nonempty directory. No distributed flock, clock agreement or TTL needed.
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

pub(super) struct Lease(PathBuf);

impl Drop for Lease {
    fn drop(&mut self) {
        release(&self.0);
    }
}

fn release(marker: &Path) {
    // The basename is unique to this acquisition. Even if another reaper
    // raced us, we cannot unlink a successor's token or its nonempty dir.
    if fs::remove_file(marker).is_ok() {
        let _ = fs::remove_dir(marker.parent().unwrap());
    }
}

fn start(pid: u32) -> io::Result<u64> {
    let line = fs::read_to_string(format!("/proc/{pid}/stat"))?;
    // Field 22, following the last ')' of the possibly spaced command.
    line.rsplit_once(')')
        .and_then(|(_, s)| s.split_whitespace().nth(19))
        .and_then(|v| v.parse().ok())
        .ok_or(ErrorKind::InvalidData.into())
}

fn host() -> Option<String> {
    let boot = fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    let ns = fs::read_link("/proc/self/ns/pid").ok()?;
    Some(format!("{}-{}", boot.trim(), ns.to_str()?))
}

fn dead(marker: &Path, root: &Path) -> bool {
    let Some(name) = marker.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let parts: Vec<_> = name.split('.').collect();
    let ["v1", machine, pid, born, wave, _, _] = parts.as_slice() else {
        return false;
    };
    if *wave != "-" && valid_wave(wave) && retired(root, wave).is_file() {
        return true;
    }
    let (Ok(pid), Ok(born)) = (pid.parse::<u32>(), born.parse::<u64>()) else {
        return false;
    };
    if host().as_deref() != Some(*machine) || born == 0 {
        return false;
    }
    match start(pid) {
        Ok(actual) => actual != born,
        Err(e) => e.kind() == ErrorKind::NotFound,
    }
}

fn valid_wave(name: &str) -> bool {
    !name.is_empty() && name.len() <= 64 && name.bytes().all(|c| c.is_ascii_alphanumeric())
}

fn retired(root: &Path, wave: &str) -> PathBuf {
    root.join(format!("retired-{wave}"))
}

impl Lease {
    pub fn take(path: &Path) -> Result<Option<Self>, &'static str> {
        Self::acquire(path).map_err(|_| "cannot reserve shared work")
    }

    fn acquire(path: &Path) -> io::Result<Option<Self>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = path.parent().unwrap();
        if path.with_extension("busy").try_exists()? {
            return Ok(None);
        } // legacy protocol
        let dir = path.with_extension("lease");
        match fs::read_dir(&dir) {
            Ok(mut entries) => {
                if let Some(entry) = entries.next() {
                    let marker = entry?.path();
                    if !dead(&marker, root) {
                        return Ok(None);
                    }
                    release(&marker);
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
        let wave = std::env::var("BISMUTH_WAVE").unwrap_or_else(|_| "-".into());
        if wave != "-" && !valid_wave(&wave) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let pid = std::process::id();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let token = format!(
            "v1.{}.{pid}.{}.{wave}.{}.{}",
            host().unwrap_or_default(),
            start(pid).unwrap_or(0),
            now.as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let staging = root.join(format!(".stage-{token}"));
        fs::create_dir(&staging)?;
        let marker = staging.join(&token);
        // The host name is only for the message of `blocked`.
        let name = fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
        let acquired = fs::write(&marker, name).and_then(|_| fs::rename(&staging, &dir));
        if let Err(e) = acquired {
            let _ = fs::remove_file(marker);
            let _ = fs::remove_dir(staging);
            return match e.kind() {
                ErrorKind::DirectoryNotEmpty | ErrorKind::AlreadyExists => Ok(None),
                _ => Err(e),
            };
        }
        let claim = Self(dir.join(token));
        if wave != "-" && retired(root, &wave).try_exists()? {
            return Err(ErrorKind::InvalidInput.into());
        }
        Ok(Some(claim))
    }
}

/// `error`, followed by who has claimed the work at `path`, if anyone has.
pub(super) fn blocked(error: &'static str, path: &Path) -> &'static str {
    let old = path.with_extension("busy");
    let claim = if old.exists() {
        format!("{} is a claim of an older build", old.display())
    } else {
        let dir = path.with_extension("lease");
        let Some(Ok(entry)) = fs::read_dir(&dir).ok().and_then(|mut d| d.next()) else {
            return error;
        };
        let token = entry.file_name().to_string_lossy().into_owned();
        let pid = token.split('.').nth(2).unwrap_or("?");
        let host = fs::read_to_string(entry.path()).unwrap_or_default();
        let (dir, host) = (dir.display(), host.trim());
        format!("{dir} was claimed by process {pid} on host {host} ({token})")
    };
    let advice = "once you know that its owner no longer runs, delete that folder";
    static KEPT: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    keep(&mut kept, error, format!("{error}: {claim}; {advice}"))
}

/// Errors are static strings. Each distinct message is stored once and at most 64 are stored, so a caller that
/// keeps asking does not use more memory each time. Once full, a new message is reduced to `error`.
fn keep(kept: &mut Vec<&'static str>, error: &'static str, message: String) -> &'static str {
    if let Some(&old) = kept.iter().find(|&&old| old == message) {
        return old;
    }
    if kept.len() == 64 {
        return error;
    }
    let message: &'static str = Box::leak(message.into_boxed_str());
    kept.push(message);
    message
}

#[test]
fn repeated_and_endless_messages_take_bounded_memory() {
    let kept = &mut Vec::new(); // not the program's store, which other tests need
    let first = keep(kept, "busy", "busy: claim 0".into());
    assert!(std::ptr::eq(
        first,
        keep(kept, "busy", "busy: claim 0".into())
    ));
    let stored = (1..100)
        .filter(|i| keep(kept, "busy", format!("busy: claim {i}")) != "busy")
        .count();
    assert_eq!((stored, kept.len()), (63, 64));
    assert!(std::ptr::eq(
        first,
        keep(kept, "busy", "busy: claim 0".into())
    ));
}

#[test]
fn only_retired_foreign_owners_can_be_replaced() {
    let dir = std::env::temp_dir().join(format!("lease-retired-{}", std::process::id()));
    let path = dir.join("result.bismes");
    let lease = path.with_extension("lease");
    std::fs::create_dir_all(&lease).unwrap();
    let marker = lease.join("v1.foreign.42.55.prev123.1.1");
    std::fs::File::create_new(&marker).unwrap();
    assert!(Lease::take(&path).unwrap().is_none());
    std::fs::File::create_new(retired(&dir, "prev123")).unwrap();
    let live = Lease::take(&path).unwrap().unwrap();
    release(&marker); // a delayed second reaper
    assert!(Lease::take(&path).unwrap().is_none());
    drop(live);
    assert!(Lease::take(&path).unwrap().is_some());
    std::fs::remove_dir_all(&dir).unwrap();
}
