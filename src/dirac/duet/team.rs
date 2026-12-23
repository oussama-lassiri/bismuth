//! Workers for one step of a solve. Worker `i` gets the same CPU in every step, so it finds what it wrote first in the
//! memory next to it. The threads end with the step: nothing spins or waits after a call, or in a forked child.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};

#[repr(align(128))]
#[derive(Default)]
pub struct Counter(pub AtomicUsize);

type Mask = [u64; 16];
extern "C" {
    fn sched_getaffinity(thread: i32, size: usize, set: *mut u64) -> i32;
    fn sched_setaffinity(thread: i32, size: usize, set: *const u64) -> i32;
}

/// The cores of the process, each with those of its CPUs (hardware threads) that the process may use: the CPUs of the
/// calling thread, or of the main thread if the caller is tied to fewer. Empty if the system does not tell, as with
/// more than 1024 CPUs. A CPU without a known core counts as one.
pub fn process_cores() -> Vec<Vec<usize>> {
    let set = crate::pool::main_cpus().unwrap_or_else(|| {
        let mut set = [0; 16];
        // SAFETY: the call writes at most the 128 bytes given; 0 is the calling thread.
        if unsafe { sched_getaffinity(0, size_of::<Mask>(), set.as_mut_ptr()) } != 0 {
            set = [0; 16];
        }
        set
    });
    let mut cores = std::collections::BTreeMap::<_, Vec<usize>>::new();
    for cpu in (0..1024).filter(|&cpu| set[cpu / 64] >> (cpu % 64) & 1 != 0) {
        let threads = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings"));
        cores.entry(threads.unwrap_or_else(|_| cpu.to_string())).or_default().push(cpu);
    }
    let mut cores: Vec<_> = cores.into_values().collect();
    cores.sort();
    cores
}

pub struct Team {
    /// The CPUs each worker may use. Empty: leave it where the system puts it.
    sets: Vec<Mask>,
    workers: usize,
    failed: AtomicBool,
}

impl Team {
    /// Each worker gets a core of its own if they fill all of `cores`, which come from [`process_cores`]. With fewer,
    /// the system places them, so that two processes do not tie their workers to the same cores.
    pub fn new(cores: &[Vec<usize>], workers: usize) -> Self {
        let set = |cores: &[Vec<usize>]| {
            let mut set = [0; 16];
            cores.iter().flatten().for_each(|&cpu| set[cpu / 64] |= 1 << (cpu % 64));
            set
        };
        let sets = if cores.is_empty() {
            Vec::new()
        } else if workers == cores.len() {
            cores.chunks(1).map(set).collect()
        } else {
            vec![set(cores); workers]
        };
        Self { sets, workers, failed: AtomicBool::new(false) }
    }

    /// Run `f(i)` once on every worker and wait for all of them. A single worker is the caller itself, untouched.
    ///
    /// # Panics
    /// If a worker panics or cannot be started. The others notice through [`Team::failed`].
    pub fn run(&self, f: impl Fn(usize) + Sync) {
        if self.workers == 1 {
            return f(0);
        }
        std::thread::scope(|scope| {
            for i in 0..self.workers {
                let (f, failed, set) = (&f, &self.failed, self.sets.get(i));
                let body = move || {
                    let _alarm = Alarm(failed);
                    if let Some(set) = set {
                        // Placement is a speed matter only, so a refusal is not an error.
                        // SAFETY: the call reads the 128 bytes of `set`; 0 is the calling thread.
                        unsafe { sched_setaffinity(0, size_of::<Mask>(), set.as_ptr()) };
                    }
                    f(i)
                };
                if std::thread::Builder::new().spawn_scoped(scope, body).is_err() {
                    self.failed.store(true, Release);
                    panic!("cannot start a solver thread");
                }
            }
        });
    }

    /// Whether any worker ever panicked. Others that wait for it must then stop waiting.
    pub fn failed(&self) -> bool {
        self.failed.load(Acquire)
    }
}

/// Raises the flag if its thread unwinds.
struct Alarm<'a>(&'a AtomicBool);

impl Drop for Alarm<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Release);
        }
    }
}

/// Spin briefly, then give the core away: other work may share it.
pub fn pause(spins: &mut u32) {
    *spins = spins.wrapping_add(1);
    if *spins < 1 << 14 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}
