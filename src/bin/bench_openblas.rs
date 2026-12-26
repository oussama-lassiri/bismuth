//! Head-to-head GEMM benchmark: system OpenBLAS vs bismuth.
//!
//! Usage: `cargo run --release --bin bench_openblas [suite ...]`
//!   suites: small skinny large-1t large-24t large-8p (default: all)
//!   `allocated` (explicit only): GEMMs on the CPUs this process may use, such as a
//!   Slurm allocation, on any Linux host. Threads = available_parallelism(), L3 comes
//!   from sysfs and peak is N/A.
//!   env BISMUTH_PIN_1T=<cpu> overrides the 1-thread CPU (default 4, a P-core).
//!
//! Anti-cheat rules:
//! - each suite runs in a fresh child process with OPENBLAS_NUM_THREADS=<n>
//!   and openblas_set_num_threads(n); it panics unless OpenBLAS reports n;
//! - every thread of the child (including OpenBLAS workers) is pinned to the
//!   suite's CPU set with sched_setaffinity;
//! - OpenBLAS and bismuth run on the same buffers, shapes, alpha/beta and CPUs;
//! - large shapes rotate through enough buffer sets to exceed 2x L3, so each
//!   call starts cold; small/skinny shapes stay hot;
//! - median of timed samples after warmup; inputs and outputs go through
//!   `black_box`.
//!
//! Shapes are m x n x k, column-major, NoTrans/NoTrans, alpha = beta = 1.
//! GFLOP/s = 2mnk / time.

use bismuth::ffi_openblas as ob;
use bismuth::{gemm_f32, gemm_f64, Layout, Transpose};
use std::collections::BTreeSet;
use std::hint::black_box;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

// ---- Host constants: must match SPEC.md section 1 ----------------------------
// Clocks come from each CPU's cpuinfo_max_freq (P 0-11: 5.7, P 12-15: 6.0, E: 4.4 GHz).
/// Raptor Cove: 2 FMA units x 256-bit = 2 x 4 lanes x 2 flops.
const P_FLOP_PER_CYCLE_F64: f64 = 16.0;
/// Gracemont: 2 FMA pipes x 128-bit = 2 x 2 lanes x 2 flops.
const E_FLOP_PER_CYCLE_F64: f64 = 8.0;
const P_CPUS: &str = "0-15";
const E_CPUS: &str = "16-31";
const DEFAULT_PIN_1T: usize = 4;
const L2_BYTES: usize = 2 << 20;
const L3_BYTES: usize = 36 << 20;
/// One logical CPU per physical core.
const P_CORES: [usize; 8] = [0, 2, 4, 6, 8, 10, 12, 14];
const E_CORES: [usize; 16] = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
/// Opt-in suite; the only one that may run on a host SPEC.md does not describe.
const ALLOCATED: &str = "allocated";

type Shape = (usize, usize, usize);

struct Suite {
    name: &'static str,
    title: &'static str,
    threads: usize,
    cpus: Vec<usize>,
    shapes: &'static [Shape],
}

fn suites() -> Vec<Suite> {
    let pin = std::env::var("BISMUTH_PIN_1T")
        .map(|v| v.parse().expect("BISMUTH_PIN_1T must be a CPU number"))
        .unwrap_or(DEFAULT_PIN_1T);
    let all: Vec<usize> = P_CORES.iter().chain(E_CORES.iter()).copied().collect();
    vec![
        Suite { name: "small", title: "Small (1T)", threads: 1, cpus: vec![pin],
            shapes: &[(16, 16, 16), (32, 32, 32), (64, 64, 64)] },
        Suite { name: "skinny", title: "Skinny (1T)", threads: 1, cpus: vec![pin],
            shapes: &[(4096, 16, 64), (16, 4096, 64), (1024, 32, 1024)] },
        Suite { name: "large-1t", title: "Large (1T)", threads: 1, cpus: vec![pin],
            shapes: &[(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048)] },
        Suite { name: "large-24t", title: "Large (24 cores, 8P+16E)", threads: all.len(), cpus: all,
            shapes: &[(1024, 1024, 1024), (2048, 2048, 2048)] },
        Suite { name: "large-8p", title: "Large (8 P-cores)", threads: P_CORES.len(), cpus: P_CORES.to_vec(),
            shapes: &[(1024, 1024, 1024), (2048, 2048, 2048)] },
    ]
}

/// The inherited CPU affinity, with no assumption about the host.
fn allocated_suite() -> Suite {
    let status = read("/proc/self/status");
    let list = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).expect("Cpus_allowed_list");
    let cpu = |s: &str| s.parse::<usize>().expect("CPU number in Cpus_allowed_list");
    let cpus = list.trim().split(',').flat_map(|range| {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        cpu(first)..=cpu(last)
    }).collect();
    let threads = std::thread::available_parallelism().expect("available_parallelism").get();
    Suite { name: ALLOCATED, title: "Allocated CPUs", threads, cpus,
        shapes: &[(1024, 1024, 1024), (2048, 2048, 2048)] }
}

/// Total size of the distinct L3 caches that serve `cpus`.
fn l3_bytes(cpus: &[usize]) -> usize {
    let l3s: BTreeSet<(String, String)> = cpus.iter().map(|c| {
        let dir = format!("/sys/devices/system/cpu/cpu{c}/cache/index3");
        (read(&format!("{dir}/shared_cpu_list")), read(&format!("{dir}/size")))
    }).collect();
    l3s.iter().map(|(_, size)| {
        size.strip_suffix('K').and_then(|kib| kib.parse::<usize>().ok()).expect("L3 size in sysfs") << 10
    }).sum()
}

/// Theoretical f64 peak of a CPU set (GFLOP/s): sum of max clock x FLOP/cycle
/// per core class. f32 is twice this.
fn peak_f64(cpus: &[usize]) -> f64 {
    cpus.iter()
        .map(|&c| {
            let khz: f64 = read(&format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"))
                .parse()
                .expect("cpuinfo_max_freq");
            let per_cycle = if c >= 16 { E_FLOP_PER_CYCLE_F64 } else { P_FLOP_PER_CYCLE_F64 };
            khz / 1e6 * per_cycle
        })
        .sum()
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).map(|s| s.trim().to_string()).unwrap_or_else(|_| "?".into())
}

/// Panics if this is not the host SPEC.md describes.
fn check_host() {
    let (p, e) = (read("/sys/devices/cpu_core/cpus"), read("/sys/devices/cpu_atom/cpus"));
    assert!(
        p == P_CPUS && e == E_CPUS,
        "host topology P={p} E={e} differs from SPEC.md (P={P_CPUS} E={E_CPUS}); update SPEC.md and the bench constants"
    );
}

extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
}

/// Pins every thread of this process (OpenBLAS workers included) to `cpus`.
fn pin_all_threads(cpus: &[usize]) {
    let words = cpus.iter().max().map_or(16, |&c| (c / 64 + 1).max(16));
    let mut mask = vec![0u64; words];
    for &c in cpus {
        mask[c / 64] |= 1 << (c % 64);
    }
    for entry in std::fs::read_dir("/proc/self/task").expect("/proc/self/task") {
        let tid: i32 = entry.unwrap().file_name().to_string_lossy().parse().unwrap();
        // SAFETY: mask is a valid CPU bitmap of the passed byte size that outlives the call.
        let rc = unsafe { sched_setaffinity(tid, std::mem::size_of_val(mask.as_slice()), mask.as_ptr()) };
        assert_eq!(rc, 0, "sched_setaffinity({tid}) failed: {}", std::io::Error::last_os_error());
    }
}

/// Median seconds per call. `f(set)` runs one GEMM on buffer set `set`.
fn time_median(nsets: usize, mut f: impl FnMut(usize)) -> f64 {
    let mut rot = 0usize;
    let mut call = |f: &mut dyn FnMut(usize)| {
        f(rot % nsets);
        rot += 1;
    };
    // Warmup: at least one call and 100 ms.
    let t0 = Instant::now();
    let mut calls = 0u32;
    while calls == 0 || t0.elapsed() < Duration::from_millis(100) {
        call(&mut f);
        calls += 1;
    }
    let per_call = t0.elapsed().as_secs_f64() / calls as f64;
    // Batch fast calls so one sample lasts at least ~200 us.
    let batch = ((200e-6 / per_call).ceil() as usize).max(1);
    let (min_samples, budget) = if per_call > 0.2 { (3, 0.0) } else { (7, 0.4) };
    let mut samples = Vec::new();
    let t1 = Instant::now();
    while samples.len() < min_samples || (t1.elapsed().as_secs_f64() < budget && samples.len() < 2000) {
        let s = Instant::now();
        for _ in 0..batch {
            call(&mut f);
        }
        samples.push(s.elapsed().as_secs_f64() / batch as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

/// Buffer sets so that large problems are cold on every call.
fn n_sets(bytes_per_set: usize, l3_bytes: usize) -> usize {
    if bytes_per_set <= L2_BYTES { 1 } else { (2 * l3_bytes).div_ceil(bytes_per_set).max(2) }
}

struct Sets<T> {
    a: Vec<Vec<T>>,
    b: Vec<Vec<T>>,
    c: Vec<Vec<T>>,
}

fn make_sets<T: Copy>((m, n, k): Shape, l3_bytes: usize, conv: fn(f64) -> T) -> Sets<T> {
    let nsets = n_sets((m * k + k * n + m * n) * std::mem::size_of::<T>(), l3_bytes);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut vec_of = |len: usize| -> Vec<T> {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                conv((seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
            })
            .collect()
    };
    let mut s = Sets { a: vec![], b: vec![], c: vec![] };
    for _ in 0..nsets {
        s.a.push(vec_of(m * k));
        s.b.push(vec_of(k * n));
        s.c.push(vec_of(m * n));
    }
    s
}

/// Runs one suite inside this (child) process and prints ROW lines.
fn run_suite(suite: &Suite) {
    let env = std::env::var("OPENBLAS_NUM_THREADS").unwrap_or_default();
    assert_eq!(env, suite.threads.to_string(), "OPENBLAS_NUM_THREADS must equal the suite thread count");
    pin_all_threads(&suite.cpus);
    ob::set_num_threads(suite.threads);
    let got = ob::num_threads();
    assert_eq!(got, suite.threads, "OpenBLAS reports {got} threads, suite requires {}", suite.threads);
    pin_all_threads(&suite.cpus);
    println!(
        "[{}] openblas_get_corename() = {} | openblas_get_num_threads() = {} | cpus = {:?}",
        suite.name, ob::corename(), got, suite.cpus
    );
    // What Bismuth's pool really runs on: every participant of a team enters the closure once. The caller does not wait for
    // a thread that has not come yet, so it stays long enough for all of them.
    let team = std::sync::atomic::AtomicUsize::new(0);
    bismuth::parallel_team(usize::MAX, &|| {
        team.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(100));
    });
    println!("[{}] Bismuth threads = {}", suite.name, team.into_inner());

    // A NaN peak is reported as N/A.
    let (peak, l3) = if suite.name == ALLOCATED {
        (f64::NAN, l3_bytes(&suite.cpus))
    } else {
        (peak_f64(&suite.cpus), L3_BYTES)
    };
    let (cm, nt) = (Layout::ColMajor, Transpose::NoTrans);
    for &(m, n, k) in suite.shapes {
        let flops = 2.0 * (m * n * k) as f64;

        let mut s = make_sets::<f64>((m, n, k), l3, |x| x);
        let nsets = s.a.len();
        let t_ob = time_median(nsets, |i| {
            ob::dgemm(false, false, false, m, n, k, black_box(1.0), black_box(&s.a[i]), m,
                black_box(&s.b[i]), k, black_box(1.0), black_box(&mut s.c[i]), m);
            black_box(&s.c[i]);
        });
        let t_bi = time_median(nsets, |i| {
            gemm_f64(cm, nt, nt, m, n, k, black_box(1.0), black_box(&s.a[i]), m,
                black_box(&s.b[i]), k, black_box(1.0), black_box(&mut s.c[i]), m);
            black_box(&s.c[i]);
        });
        drop(s);
        println!("ROW\t{}\t{m}x{n}x{k}\tf64\t{}\t{}\t{}\t{peak}",
            suite.title, suite.threads, flops / t_ob / 1e9, flops / t_bi / 1e9);

        let mut s = make_sets::<f32>((m, n, k), l3, |x| x as f32);
        let nsets = s.a.len();
        let t_ob = time_median(nsets, |i| {
            ob::sgemm(false, false, false, m, n, k, black_box(1.0), black_box(&s.a[i]), m,
                black_box(&s.b[i]), k, black_box(1.0), black_box(&mut s.c[i]), m);
            black_box(&s.c[i]);
        });
        let t_bi = time_median(nsets, |i| {
            gemm_f32(cm, nt, nt, m, n, k, black_box(1.0), black_box(&s.a[i]), m,
                black_box(&s.b[i]), k, black_box(1.0), black_box(&mut s.c[i]), m);
            black_box(&s.c[i]);
        });
        println!("ROW\t{}\t{m}x{n}x{k}\tf32\t{}\t{}\t{}\t{}",
            suite.title, suite.threads, flops / t_ob / 1e9, flops / t_bi / 1e9, 2.0 * peak);
    }
    // After every row is timed, so that no timing moves: one product per shape and type against OpenBLAS.
    for &(m, n, k) in suite.shapes {
        let s = make_sets::<f64>((m, n, k), 0, |x| x);
        check::same(&format!("{} {m}x{n}x{k} f64", suite.title), k, 1e-12, &vec![1.0; m * n],
            |c| ob::dgemm(false, false, false, m, n, k, 1.0, &s.a[0], m, &s.b[0], k, 1.0, c, m),
            |c| gemm_f64(cm, nt, nt, m, n, k, 1.0, &s.a[0], m, &s.b[0], k, 1.0, c, m));
        let s = make_sets::<f32>((m, n, k), 0, |x| x as f32);
        check::same(&format!("{} {m}x{n}x{k} f32", suite.title), k, 1e-4, &vec![1.0; m * n],
            |c| ob::sgemm(false, false, false, m, n, k, 1.0, &s.a[0], m, &s.b[0], k, 1.0, c, m),
            |c| gemm_f32(cm, nt, nt, m, n, k, 1.0, &s.a[0], m, &s.b[0], k, 1.0, c, m));
    }
}

#[path = "bench/check.rs"]
mod check;
#[path = "bench/sparse.rs"]
mod sparse;
/// `sparse` (explicit only, needs `BISMUTH_MKL_LIB`): one pinned child per thread count, see `bench/sparse.rs`.
fn sparse_suite(child: bool) {
    let exe = std::env::current_exe().expect("current_exe");
    if child {
        let threads: usize = std::env::var("BISMUTH_NUM_THREADS").unwrap().parse().unwrap();
        pin_all_threads(if threads == 1 { &[DEFAULT_PIN_1T] } else { &P_CORES });
        return sparse::run(threads);
    }
    check_host();
    println!("loadavg = {}\n\tmatrix\twhat\tthreads\tMKL\tBismuth\tBismuth faster by (GFLOP/s for products, s for solves)", read("/proc/loadavg"));
    for threads in ["1", "8"] {
        let status = Command::new(&exe).args(["sparse", "child"]).env("BISMUTH_NUM_THREADS", threads).status().expect("spawn");
        assert!(status.success());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "sparse") { return sparse_suite(args.get(2).is_some()) }
    let mut all = suites();
    if args[1..].iter().any(|a| a == ALLOCATED) {
        all.push(allocated_suite());
    }
    if args.len() == 3 && args[1] == "--suite" {
        let suite = all.iter().find(|s| s.name == args[2]).expect("unknown suite");
        run_suite(suite);
        return;
    }
    let wanted: Vec<&str> = args[1..].iter().map(String::as_str).collect();
    for w in &wanted {
        assert!(all.iter().any(|s| s.name == *w), "unknown suite {w}; known: small skinny large-1t large-24t large-8p allocated");
    }

    if wanted != [ALLOCATED] {
        check_host();
    }
    // Untimed parent check. The second diagonal panel depends on the first.
    // Keep the single-worker Cholesky kernel reachable in this executable.
    {
        let n = std::hint::black_box(384usize);
        let mut a = vec![0.; n*n];
        for i in 0..n { a[i*(n+1)] = 1.; }
        a[n-1] = 0.5;
        a[n*n-1] = 1.25;
        bismuth::potrf_f64(bismuth::Uplo::Lower,n,&mut a,n).unwrap();
        assert_eq!((a[n-1],a[n*n-1]), (0.5,1.));
    }
    // Check an interleaved LU panel with one scalar tail before spawning the timed children.
    let mut z = [[0.25,-0.25]; 68];
    z[0] = [1.,0.];
    z[34..].fill([0.75,-0.25]);
    z[34] = [2.,1.];
    z[35] = [1.75,-0.25];
    bismuth::zgetrf(std::hint::black_box(34), 2, std::hint::black_box(&mut z), 34, &mut [0;2]).unwrap();
    assert_eq!(z[35], [1.,0.]);
    assert!(z[36..].iter().all(|&v| v == [0.,0.]));
    // The second panel should be the identity followed by zeros after
    // subtracting the first eight columns times the complex diagonal.
    let mut a = vec![[0.,0.]; 264*16];
    for j in 0..16 {
        a[j*264+j] = [1.,0.];
        if j >= 8 { a[j*264+j-8] = [2.,1.]; }
        a[j*264+16..(j+1)*264].fill(if j<8 { [0.25,-0.25] } else { [0.75,-0.25] });
    }
    bismuth::zgetrf(264,std::hint::black_box(16),std::hint::black_box(&mut a),264,&mut [0;16]).unwrap();
    assert!(a.chunks_exact(264).skip(8).all(|c| c[16..].iter().all(|&x| x == [0.;2])));
    // Untimed parent check. Reach both directions of the triangular kernel so the
    // disassembly gate covers substitution as well as GEMM. Timed runs are children.
    for uplo in [bismuth::Uplo::Upper, bismuth::Uplo::Lower] {
        for diag in [bismuth::Diag::NonUnit, bismuth::Diag::Unit] {
            let d = if diag == bismuth::Diag::Unit { 1. } else { 2. };
            let mut a = [0.; 64];
            for j in 0..8 { a[j*9] = if d == 1. { f64::NAN } else { d } }
            let (i, j) = if uplo == bismuth::Uplo::Lower { (7,0) } else { (0,7) };
            a[i+j*8] = 3.;
            let mut b = [d; 32];
            for col in b.chunks_mut(8) { col[i] += 3.; }
            bismuth::trsm_f64(Layout::ColMajor, bismuth::Side::Left, uplo, Transpose::NoTrans,
                diag, 8, 4, 1., black_box(&a), 8, &mut b, 8);
            assert_eq!(b, [1.; 32]);
            let mut a = [0f32; 256];
            for j in 0..16 { a[j*17] = if d == 1. { f32::NAN } else { d as f32 } }
            let (i, j) = if uplo == bismuth::Uplo::Lower { (15,0) } else { (0,15) };
            a[i+j*16] = 3.;
            let mut b = [d as f32; 128];
            for col in b.chunks_mut(16) { col[i] += 3.; }
            bismuth::trsm_f32(Layout::ColMajor, bismuth::Side::Left, uplo, Transpose::NoTrans,
                diag, 16, 8, 1., black_box(&a), 16, &mut b, 16);
            assert_eq!(b, [1.; 128]);
        }
    }
    {
        let gf = bismuth::dirac::GaugeField::unit(bismuth::dirac::Lattice::new([2, 2, 2, 2]));
        let op = bismuth::dirac::op::DiracOp::new(&gf, 0.1, 1.0);
        let (mut x32, mut y32, mut t32) = (bismuth::dirac::mrhs::MrhsHalf::<f32, 8>::zeros(8), bismuth::dirac::mrhs::MrhsHalf::<f32, 8>::zeros(8), bismuth::dirac::mrhs::MrhsHalf::<f32, 8>::zeros(8));
        let (mut x4, mut y4, mut t4) = (bismuth::dirac::mrhs::MrhsHalf::<f32, 4>::zeros(8), bismuth::dirac::mrhs::MrhsHalf::<f32, 4>::zeros(8), bismuth::dirac::mrhs::MrhsHalf::<f32, 4>::zeros(8));
        for (i, (short, full)) in x4.data.chunks_exact_mut(4).zip(x32.data.chunks_exact_mut(8)).enumerate() {
            for j in 0..4 {
                short[j] = ((17 * i + 13 * j) % 31) as f32 / 15. - 1.;
                full[j] = short[j];
            }
        }
        op.apply_schur_f32_w4(black_box(&x4), &mut y4, &mut t4);
        op.apply_schur_f32_w8(black_box(&x32), &mut y32, &mut t32);
        for (small, wide) in [(&t4.data, &t32.data), (&y4.data, &y32.data)] {
            for (short, full) in small.chunks_exact(4).zip(wide.chunks_exact(8)) {
                for j in 0..4 { assert_eq!(short[j].to_bits(), full[j].to_bits()); }
            }
        }
        let (x64, mut y64, mut t64) = (bismuth::dirac::mrhs::MrhsHalf::<f64, 4>::zeros(8), bismuth::dirac::mrhs::MrhsHalf::<f64, 4>::zeros(8), bismuth::dirac::mrhs::MrhsHalf::<f64, 4>::zeros(8));
        op.apply_schur_f64_w4(black_box(&x64), &mut y64, &mut t64);
        black_box((y32.data[0], y64.data[0]));
        // Links the Duet kernels in for the spill scan.
        let gf = bismuth::dirac::GaugeField::unit(bismuth::dirac::Lattice::new([8, 2, 2, 2]));
        let op = bismuth::dirac::op::DiracOp::new(&gf, 0.1, 1.0);
        let mut b = vec![bismuth::dirac::op::Spinor::default(); op.lat.vol];
        b[1][2][0][0] = 1.;
        assert!(bismuth::dirac::solver::solve_mrhs_fast(&op, &[b], 1e-10, 500).1.stats.converged);
    }
    println!("# bismuth bench_openblas");
    println!("openblas_get_corename()     = {}", ob::corename());
    println!("openblas_get_config()       = {}", ob::config());
    println!("openblas_get_num_threads()  = {}", ob::num_threads());
    println!("linked library              = {}", option_env!("BISMUTH_OPENBLAS_LIB").unwrap_or("?"));
    println!("OPENBLAS_NUM_THREADS (env)  = {:?} (each suite child overrides it with its own count)",
        std::env::var("OPENBLAS_NUM_THREADS").ok());
    println!("loadavg at start            = {}", read("/proc/loadavg"));
    println!();

    let exe = std::env::current_exe().expect("current_exe");
    let mut rows: Vec<Vec<String>> = Vec::new();
    for suite in all.iter().filter(|s| wanted.is_empty() || wanted.contains(&s.name)) {
        let out = Command::new(&exe)
            .args(["--suite", suite.name])
            .env("OPENBLAS_NUM_THREADS", suite.threads.to_string())
            // Either would cap Bismuth's pool but not OpenBLAS's explicit count.
            .env_remove("BISMUTH_NUM_THREADS")
            .env_remove("OMP_NUM_THREADS")
            .stderr(Stdio::inherit())
            .output()
            .expect("spawn suite child");
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            match line.strip_prefix("ROW\t") {
                Some(row) => rows.push(row.split('\t').map(String::from).collect()),
                None => println!("{line}"),
            }
        }
        assert!(out.status.success(), "suite {} failed: {}", suite.name, out.status);
    }

    println!();
    println!("| Suite | m x n x k | Type | Threads | OpenBLAS GFLOP/s | Bismuth GFLOP/s | % of OpenBLAS | OpenBLAS % of peak | Bismuth % of peak | Peak GFLOP/s |");
    println!("|---|---|---|--:|--:|--:|--:|--:|--:|--:|");
    for r in &rows {
        let (ob, bi, peak): (f64, f64, f64) = (r[4].parse().unwrap(), r[5].parse().unwrap(), r[6].parse().unwrap());
        let peak_columns = if peak.is_nan() {
            "N/A | N/A | N/A".to_string()
        } else {
            format!("{:.1}% | {:.1}% | {:.1}", 100.0 * ob / peak, 100.0 * bi / peak, peak)
        };
        println!(
            "| {} | {} | {} | {} | {:.2} | {:.2} | {:.1}% | {peak_columns} |",
            r[0], r[1], r[2], r[3], ob, bi, 100.0 * bi / ob
        );
    }
    println!();
    println!("loadavg at end = {}", read("/proc/loadavg"));
}
