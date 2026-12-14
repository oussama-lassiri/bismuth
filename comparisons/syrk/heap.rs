use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
struct Counter;
static USED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
// SAFETY: all requests are forwarded to System with their original layouts.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the allocator caller supplies a valid layout.
        let ptr = unsafe { System.alloc(l) };
        if !ptr.is_null() {
            PEAK.fetch_max(USED.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        USED.fetch_sub(l.size(), Relaxed);
        // SAFETY: p was allocated using System with this layout.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOC: Counter = Counter;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let k: usize = args[2].parse().unwrap();
    macro_rules! measure {
        ($ty:ty,$f:ident) => {{
            let a = vec![1. as $ty; n * k];
            let mut c = vec![0. as $ty; n * n];
            let start = USED.load(Relaxed);
            PEAK.store(start, Relaxed);
            bismuth::$f(
                bismuth::Layout::ColMajor,
                bismuth::Uplo::Lower,
                bismuth::Transpose::NoTrans,
                n,
                k,
                1.,
                &a,
                n,
                0.,
                &mut c,
                n,
            );
            let peak = PEAK.load(Relaxed) - start;
            let retained = USED.load(Relaxed) - start;
            assert_eq!(c[n * n - 1], k as $ty);
            println!("{n},{k},{},{peak},{retained}", stringify!($ty));
        }};
    }
    if args[3] == "64" {
        measure!(f64, syrk_f64)
    } else {
        measure!(f32, syrk_f32)
    }
}
