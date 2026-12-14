//! Dependency-free entry to the existing replay and vendor adapter. Build one engine per process.
#[cfg_attr(not(batch), path = "../../src/bin/bench/meson.rs")]
#[cfg_attr(batch, path = "batch.rs")]
mod replay;
#[cfg(vendor)]
#[path = "../src/native/trace.rs"]
mod trace;

#[cfg(vendor)]
type Zgemm = unsafe extern "C" fn(
    i32, i32, i32, i32, i32, i32, *const f64, *const f64, i32, *const f64, i32,
    *const f64, *mut f64, i32,
);
#[cfg(vendor)]
struct Vendor { z: Zgemm }

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    #[cfg(not(vendor))]
    replay::run(&args);
    #[cfg(vendor)]
    {
        extern "C" {
            fn cblas_zgemm(
                layout: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: *const f64,
                a: *const f64, lda: i32, b: *const f64, ldb: i32, beta: *const f64,
                c: *mut f64, ldc: i32,
            );
        }
        let v = Vendor { z: cblas_zgemm };
        replay::run_with(&args, |n, s, t, f, r, w, out| v.table(n, s, t, f, r, w, out));
    }
}
