//! `bench_dominance [category ...]` (none = standard suite, auto and checked = optional comparisons): OpenBLAS (`bismuth::dl`) vs bismuth in pinned 1t/8p/24c children.
#[cfg(not(feature = "bench"))] fn main() { panic!("enable the bench feature") }
#[cfg(feature = "bench")] fn main() { bench::run() }
#[cfg(feature = "bench")]
mod bench {
use bismuth::{dl::Lib, ffi_openblas::corename, gemm_f32, gemm_f64, Layout::ColMajor, Transpose::NoTrans};
use std::{ffi::c_int, hint::black_box, process::{Command, Stdio}, time::{Duration, Instant}};
mod cabi;
mod level;
mod groups;
mod lapack;
mod z;
mod pivot;
mod spd;
mod real;
const CATS: &[&str] = &["gemm","complex","trsm","syrk","batch","nested","nested1","solve","chol","pivot","zlu","getrf"];
extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn clock_gettime(clock: c_int, ts: *mut [i64; 2]) -> c_int; // struct timespec on x86_64 Linux
}
fn rows(cat: &str, th: &str) {
    if is_lapack(cat) && cat != "cabi" {
        if !th.starts_with("8 ") {
            for n in [1024,2048,4096] { match cat {
                "getrf" => lapack::lu(th,n),
                "solve" => real::solves(th,n),
                "auto" => real::adaptive(th,n),
                "checked" => real::checked(th,n),
                "chol" => spd::run(th,n),
                "pivot" => pivot::run(th,n),
                "zlu" => z::run(th,n),
                _ => unreachable!(),
            } }
        }
        return
    }
    match cat { "gemm" => rows_gemm(th), "complex"|"trsm"|"syrk" => level::rows(cat,th), "batch"|"nested"|"nested1" => groups::rows(cat,th), "cabi" => cabi::rows(th), c => panic!("unknown category {c}") } }
/// One logical CPU per core. The default is the i9-14900KF: 8 P-cores with two each, then 16 E-cores. On another machine set BENCH_CORES to
/// 24 or more such CPUs, near ones first: "0-63" or "0,2,4-9". The names 8p and 24c then mean the first 8 and 24 cores.
fn cores() -> Vec<usize> {
    let list = std::env::var("BENCH_CORES").unwrap_or_else(|_| "0,2,4,6,8,10,12,14,16-31".into());
    let number = |s: &str| s.trim().parse::<usize>().unwrap_or_else(|e| panic!("BENCH_CORES={list}: {e}"));
    let cores: Vec<usize> = list.split(',').flat_map(|part| match part.split_once('-') {
        Some((a, b)) => number(a)..=number(b), None => number(part)..=number(part) }).collect();
    assert!(cores.len() >= 24, "BENCH_CORES={list}: the suites need 24 cores");
    cores
}
fn suite_cpus(name: &str) -> Vec<usize> {
    let all = cores();
    match name { "1t" => vec![all[2]], "8p" => all[..8].to_vec(), "24c" => all[..24].to_vec(), "all" => all, s => panic!("{s}?") }
}
fn pin_all_threads(cpus: &[usize]) { // every thread of this process, OpenBLAS workers included
    let mask = cpus.iter().fold([0u64; 16], |mut m, &c| { m[c / 64] |= 1 << (c % 64); m });
    for entry in std::fs::read_dir("/proc/self/task").expect("/proc/self/task") {
        let tid: i32 = entry.unwrap().file_name().to_string_lossy().parse().unwrap();
        // SAFETY: mask is a valid 1024-bit cpu_set_t that outlives the call.
        let rc = unsafe { sched_setaffinity(tid, std::mem::size_of_val(&mask), mask.as_ptr()) };
        assert_eq!(rc, 0, "sched_setaffinity({tid}) failed: {}", std::io::Error::last_os_error());
    }
}
fn cpu_secs() -> f64 {
    let mut ts = [0i64; 2]; // SAFETY: `ts` is a valid, writable struct timespec; 2 = CLOCK_PROCESS_CPUTIME_ID.
    (unsafe { clock_gettime(2, &mut ts) } == 0).then(|| ts[0] as f64 + ts[1] as f64 * 1e-9).expect("clock_gettime")
}
/// A previous call can return while its workers still spin on the same CPUs.
/// Before either library warms up, wait for every other task in this child
/// (the BLAS, LAPACK and Rust pools) to park. No wait inside a timed group.
fn wait_idle() {
    fn snapshot() -> Option<Vec<(u32,u64)>> {
        let mut parked = Vec::new();
        for entry in std::fs::read_dir("/proc/self/task").expect("task list") {
            let task = entry.expect("task");
            let tid: u32 = task.file_name().to_str().unwrap().parse().unwrap();
            if tid == std::process::id() { continue; } // suite runs on its child main thread
            let read = |file| match std::fs::read_to_string(task.path().join(file)) {
                Ok(data) => Some(data),
                // Linux procfs can report ENOENT or ESRCH as a thread exits.
                Err(e) if matches!(e.raw_os_error(), Some(2 | 3)) => None,
                Err(e) => panic!("worker {tid} {file}: {e}"),
            };
            let stat = read("stat")?;
            if !stat.rsplit_once(") ")?.1.starts_with("S ") { return None; }
            let ns = read("schedstat")?.split_whitespace().next()?.parse().expect("CPU ns");
            parked.push((tid,ns));
        }
        parked.sort_unstable();
        Some(parked)
    }
    let start = Instant::now();
    loop {
        let before = snapshot();
        std::thread::sleep(Duration::from_millis(2));
        if before.is_some() && before == snapshot() { return; }
        assert!(start.elapsed() < Duration::from_secs(3), "workers still active before handoff");
    }
}
fn run_for(ms: u64, f: &mut impl FnMut()) -> f64 { // >= 1 call and >= `ms`; returns seconds per call
    let (t, mut n) = (Instant::now(), 0u32);
    loop { f(); n += 1; if t.elapsed() >= Duration::from_millis(ms) { return t.elapsed().as_secs_f64() / n as f64 } }
}
/// Warmup >= 50 ms, then 3 consecutive >= 30 ms reps -> (s/call, process cpu/wall) of the median-time rep.
fn time3(mut f: impl FnMut()) -> (f64, f64) {
    wait_idle();
    run_for(50, &mut f);
    let mut rep = || { let (w, c) = (Instant::now(), cpu_secs()); let t = run_for(30, &mut f);
        (t, (cpu_secs() - c) / w.elapsed().as_secs_f64()) };
    let mut reps = [rep(), rep(), rep()]; *reps.select_nth_unstable_by(1, |x, y| x.0.total_cmp(&y.0)).1
}
/// Panics on non-finite output or `max |bi - ob| > bound`; returns `max |bi - ob| / max |ob|` (abs if /0).
fn check<T: Copy + Into<f64>>(name: &str, bi: &[T], ob: &[T], bound: f64) -> f64 {
    assert_eq!(bi.len(), ob.len());
    let (mut d, mut m) = (0f64, 0f64);
    for (i, (x, y)) in bi.iter().zip(ob).map(|(&x, &y)| (x.into(), y.into())).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "{name}: non-finite output at {i} (bismuth {x}, OpenBLAS {y})");
        (d, m) = (d.max((x - y).abs()), m.max(y.abs()));
    }
    assert!(d <= bound, "{name}: max |bismuth - OpenBLAS| = {d:.3e} exceeds the pass bound {bound:.3e}");
    if m == 0.0 { d } else { d / m }
}
/// Times `ob`, `bi` on NaN-filled C (beta 0 overwrites all), checks the C each last timed call left; prints a ROW.
fn row<T: Copy + From<f32> + Into<f64>>(cat: &str, shape: &str, ty: &str, th: &str, len: usize, bound: f64,
    ob_first: bool, mut ob: impl FnMut(&mut [T]), mut bi: impl FnMut(&mut [T])) {
    let name = format!("{cat} {shape} {ty} {th}");
    let (mut c_ob, mut c_bi) = (vec![T::from(f32::NAN); len], vec![T::from(f32::NAN); len]);
    if cat == "syrk" { // Only the active triangle must overwrite poison. The untouched half uses a sentinel.
        let n = len.isqrt();
        for j in 0..n { for c in [&mut c_bi, &mut c_ob] { c[j*n..j*n+j].fill(T::from(-0.25)) } }
    }
    let mut tob = || time3(|| { ob(black_box(&mut c_ob)); black_box(&c_ob); });
    let mut tbi = || time3(|| { bi(black_box(&mut c_bi)); black_box(&c_bi); });
    let ((t_ob, u_ob), (t_bi, u_bi)) = if ob_first { (tob(), tbi()) } else { let b = tbi(); (tob(), b) };
    if cat == "syrk" {
        let n = len.isqrt();
        for j in 0..n { for c in [&c_bi, &c_ob] {
            assert!(c[j*n..j*n+j].iter().all(|&x| x.into() == -0.25), "{name}: upper triangle modified");
        } }
    }
    let err = check(&name, &c_bi, &c_ob, if cat == "gemm" { bound } else { f64::MAX });
    assert!(err <= bound, "{name}: relative error {err} exceeds {bound}");
    let n: f64 = th.split(' ').next().unwrap().parse().unwrap();
    let ob_n = if cat == "nested1" { shape.split_whitespace().next().unwrap().parse::<f64>().unwrap() } else { n };
    let hot = n > 1.0 && (u_ob < 0.9 * ob_n || u_bi < 0.9 * n);
    let th = if cat == "nested1" { "24 CPUs, OB 1 per caller, BI pool 24" } else { th };
    if hot { eprintln!("WARNING: {name}: low utilization, cpu/wall OB {u_ob:.2} BI {u_bi:.2} (budgets OB {ob_n}, BI {n})") }
    println!("ROW\t{cat}\t{shape}\t{ty}\t{th}\t{:.3}\t{:.3}\t{:.2}\t{err:.1e}\t{u_ob:.1}\t{u_bi:.1}{}",
        t_ob * 1e3, t_bi * 1e3, t_ob / t_bi, if hot { " ⚠ low utilization" } else { "" });
}
fn rand(len: usize, mut s: u64) -> Vec<f64> { // xorshift64 -> [-1, 1)
    (0..len).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 * 2f64.powi(-52) - 1.0 }).collect()
}
type Gemm<T> = unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, c_int, T, *const T, c_int, *const T, c_int,
    T, *mut T, c_int);
fn rows_gemm(th: &str) {
    let (n, ni, shape, blas) = (2048usize, 2048 as c_int, "2048x2048x2048 NN", Lib::blas());
    // SAFETY: Gemm<f64> / Gemm<f32> are the exact CBLAS signatures of cblas_dgemm / cblas_sgemm.
    let (dg, sg) = unsafe { (blas.sym::<Gemm<f64>>("cblas_dgemm"), blas.sym::<Gemm<f32>>("cblas_sgemm")) };
    let (a, b) = (rand(n * n, 0x9E37_79B9_7F4A_7C15), rand(n * n, 0x2545_F491_4F6C_DD1D));
    let (a32, b32) = (a.iter().map(|&x| x as f32).collect::<Vec<_>>(), b.iter().map(|&x| x as f32).collect::<Vec<_>>());
    let ab = a.iter().fold(0f64, |m, x| m.max(x.abs())) * b.iter().fold(0f64, |m, x| m.max(x.abs())); // |A|max |B|max
    let bound = |eps: f64| 10.0 * eps * (n as f64).sqrt() * (ab * 1.0 + 0.0); // alpha 1; |C0|max |beta| = 0: beta 0
    println!("gemm pass bound = 10 eps sqrt(k) |A||B| (beta 0): f64 {:.1e}, f32 {:.1e}", bound(1e-12), bound(1e-4));
    // SAFETY (both closures): column-major n x n operands with ld = n; a, b, c each hold n * n elements.
    row("gemm", shape, "f64", th, n * n, bound(1e-12), true,
        // SAFETY: see above.
        |c| unsafe { dg(102, 111, 111, ni, ni, ni, 1.0, a.as_ptr(), ni, b.as_ptr(), ni, 0.0, c.as_mut_ptr(), ni) },
        |c| gemm_f64(ColMajor, NoTrans, NoTrans, n, n, n, 1.0, &a, n, &b, n, 0.0, c, n));
    row("gemm", shape, "f32", th, n * n, bound(1e-4), false,
        // SAFETY: see above.
        |c| unsafe { sg(102, 111, 111, ni, ni, ni, 1.0, a32.as_ptr(), ni, b32.as_ptr(), ni, 0.0, c.as_mut_ptr(), ni) },
        |c| gemm_f32(ColMajor, NoTrans, NoTrans, n, n, n, 1.0, &a32, n, &b32, n, 0.0, c, n));
}
fn is_lapack(cat: &str) -> bool { matches!(cat, "cabi" | "checked" | "auto" | "zlu" | "pivot" | "chol" | "solve" | "getrf") }
pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        println!("bench_dominance [category ...]\nStandard suite (default)  {}\nOptional categories  auto (dominant and general solves), checked (solves and verified inverses), cabi (the C library in BISMUTH_CABI_LIB)\nOther machines  BENCH_CORES=0-63 names one CPU per core; --suite all <category ...> then uses every one of them, with OPENBLAS_NUM_THREADS set to their number", CATS.join(" "));
        return
    }
    if args.first().is_some_and(|a| a == "--suite") { // child: --suite <name> <category ...>
        let (cpus, cats) = (suite_cpus(&args[1]), &args[2..]); let th = cpus.len(); // both libraries get these CPUs
        let ob = if cats == ["nested1"] { 1 } else { th };
        assert_eq!(std::env::var("OPENBLAS_NUM_THREADS").ok(), Some(ob.to_string()), "OPENBLAS_NUM_THREADS");
        pin_all_threads(&cpus);
        unsafe { Lib::blas().set_threads(ob) } // SAFETY: only this (main) thread has called into OpenBLAS so far.
        if cats.iter().any(|c| is_lapack(c)) {
            let lap = Lib::lapack();
            // SAFETY: single application thread before any timed calls or user workers.
            unsafe { lap.set_threads(ob) }
            // SAFETY: as above.
            if cats.iter().any(|c| c == "cabi") { unsafe { Lib::cabi().set_threads(th) } }
            println!("LAPACK reference = {} ({} threads)", lap.path(), ob);
        }
        pin_all_threads(&cpus);
        return cats.iter().for_each(|c| rows(c, &format!("{th} ({})", args[1])));
    }
    let mkl = args.iter().any(|a| a == "--mkl") || std::env::var("BISMUTH_REF").is_ok_and(|v| v.eq_ignore_ascii_case("mkl"));
    let cats: Vec<&str> = args.iter().filter(|a| a.as_str() != "--mkl").map(String::as_str).collect();
    let cats: Vec<&str> = if cats.is_empty() { CATS.to_vec() } else { cats };
    let vendor = if mkl { "Intel oneMKL 2025.3" } else { "OpenBLAS 0.3.34" };
    println!("# bismuth bench_dominance ({vendor})");
    if !mkl { println!("OpenBLAS BLAS   = {} ({})", Lib::blas().path(), corename()); }
    if cats.contains(&"checked") {
        println!("checked repeats the solve suite on permuted dominant and general dense inputs. OpenBLAS and pure LU reset inputs outside timing. IR and checked f64 include allocation and residual verification. Checked f64 runs first or last by family and size.");
    }
    if cats.contains(&"auto") {
        println!("auto compares permuted dominant and general dense solves. LU resets inputs outside timing. IR and auto include allocation.");
    }
    if cats.contains(&"cabi") {
        println!("cabi alternates the order by row. The timer includes a copy of the input before each call, and the time of as many copies alone is subtracted. For dsyev, dgeev, dgesvd and dgbsv it also includes clearing the matrix, and for dgeev sorting 100 numbers.");
    }
    println!("All worker pools park before each warmup. Timing excludes that wait.");
    if cats.iter().any(|c| *c != "cabi") {
        println!("In the gemm, complex, trsm, syrk, batch and nested rows the order alternates by precision or caller count; the other categories outside cabi time the reference first. TRSM includes both RHS resets.");
    }
    println!("load = {}", std::fs::read_to_string("/proc/loadavg").unwrap_or_default());
    let mut table = String::new();
    let mkl_lib = std::env::var("BISMUTH_MKL_LIB").ok();
    let ld_path = mkl_lib.as_deref().and_then(|lib| std::path::Path::new(lib).parent())
        .filter(|dir| !dir.as_os_str().is_empty())
        .map(|dir| {
            let mut path = dir.as_os_str().to_os_string();
            if let Some(current) = std::env::var_os("LD_LIBRARY_PATH").filter(|p| !p.is_empty()) {
                path.push(":");
                path.push(current);
            }
            path
        });
    for (suite, single) in [("1t",false), ("8p",false), ("24c",false), ("24c",true)] {
        let run: Vec<_> = cats.iter().filter(|&&c| (c == "nested1") == single).copied().collect();
        if run.is_empty() { continue }
        let count = if single { 1 } else { suite_cpus(suite).len() };
        let mut cmd = Command::new(std::env::current_exe().expect("current_exe"));
        cmd.arg("--suite").arg(suite).args(&run).env("OPENBLAS_NUM_THREADS", count.to_string()).stderr(Stdio::inherit());
        if mkl {
            if let Some(path) = &ld_path {
                cmd.env("LD_LIBRARY_PATH", path);
            }
            cmd.env("BISMUTH_REF", "mkl")
                .env("MKL_THREADING_LAYER", "GNU").env("MKL_INTERFACE_LAYER", "LP64")
                .env("MKL_DYNAMIC", "FALSE").env("MKL_NUM_THREADS", count.to_string()).env("OMP_NUM_THREADS", count.to_string());
        }
        let out = cmd.output().expect("spawn suite child");
        for line in String::from_utf8_lossy(&out.stdout).lines() { match line.strip_prefix("ROW\t") {
            Some(r) => table += &format!("| {} |\n", r.replace('\t', " | ")), None => println!("{line}") } }
        assert!(out.status.success(), "suite {suite} failed: {}", out.status);
    }
    println!("\n| Category | Shape | Type | Threads | {vendor} ms | bismuth ms | Speedup x | Max relative error or residual \
        | Ref cpu/wall | BI cpu/wall |\n|---|---|---|---|--:|--:|--:|--:|--:|--:|\n{table}");
}
}
