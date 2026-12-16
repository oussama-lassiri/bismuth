//! bench_knechtli_em1: standalone end-to-end benchmark of bismuth 4c86b70 at the scale of the Wuppertal
//! charmonium Em1 study (48 x 24^3, N_ev = 200 -> 800 equations per source time slice).
//!
//! Lives OUT OF TREE (an export of 4c86b70 plus this one file) so the repository gate stays untouched.
//! One binary, one subcommand per measured unit; the runner starts every unit in a fresh process so peak
//! memory (VmHWM) and timings never mix between stages or vendors.
//!
//!   gpu    Stage 1: full 800-RHS slices on the RTX 5080 (solve + reconstruct + FP64 residual + V^H X on GPU)
//!   cpu    Stage 2: Bismuth 24-core mRHS-16 on the first 16 columns of a slice, GPU solve-only on the same
//!          16 sources, full-vector GPU-vs-CPU check, CPU projection, perambulator-column check vs Stage 1
//!   prep   Stage 3 inputs: real 800x800 forward/reverse pairs from Stage 1, operator banks, generated 1300 set
//!   tables Stage 3: one engine, one kind (single table or 6-table batch), one size, in its own process
mod compensated;
use bismuth::complex::{meson_correlators, zgemm, CTranspose, MesonOp};
use bismuth::dirac::distill::perambulator_g5_error;
use bismuth::dirac::gauge::Rng;
use bismuth::dirac::op::{DiracOp, Spinor};
use bismuth::dirac::solver::{solve_mrhs_bicgstab, true_rel_residual};
use bismuth::dirac::{BoundaryCond, GaugeField, Lattice};
use bismuth::Layout;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Z = [f64; 2];
const CSW: f64 = 1.769;
const TOL: f64 = 1e-10;
const MAX_ITERS: c_int = 1500;
const BATCH_R: c_int = 16;
const PREC_MODE: c_int = 4; // production scaled-FP16 polynomial-preconditioned mode used by --distill-em1
const SEED_V: u64 = 0xba51_5000_0000_0001;
const M: usize = 21;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_DEEPBIND: c_int = 8;

// ---------------------------------------------------------------- small utilities
struct Args(HashMap<String, String>);
impl Args {
    fn parse() -> (String, Self) {
        let v: Vec<String> = std::env::args().collect();
        let sub = v.get(1).cloned().unwrap_or_default();
        let mut m = HashMap::new();
        let mut i = 2;
        while i < v.len() {
            let k = v[i].trim_start_matches("--").to_string();
            let val = v.get(i + 1).cloned().unwrap_or_default();
            m.insert(k, val);
            i += 2;
        }
        (sub, Self(m))
    }
    fn s(&self, k: &str) -> String { self.0.get(k).cloned().unwrap_or_else(|| panic!("missing --{k}")) }
    fn get(&self, k: &str, d: &str) -> String { self.0.get(k).cloned().unwrap_or_else(|| d.to_string()) }
    fn f(&self, k: &str) -> f64 { self.s(k).parse().unwrap() }
    fn u(&self, k: &str, d: usize) -> usize { self.get(k, &d.to_string()).parse().unwrap() }
    fn bc(&self) -> (BoundaryCond, bool, &'static str) {
        match self.s("bc").as_str() { "per" => (BoundaryCond::AntiPeriodic, false, "per"), "opn" => (BoundaryCond::Open, true, "opn"), b => panic!("bc {b}") }
    }
}
fn ms(t: Instant) -> f64 { t.elapsed().as_secs_f64() * 1e3 }
fn status_kib(key: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix(key).and_then(|r| r.split_whitespace().next()).and_then(|v| v.parse::<f64>().ok())).unwrap_or(f64::NAN)
}
fn vmhwm_mib() -> f64 { status_kib("VmHWM:") / 1024.0 }
fn cpu_temp_c() -> f64 {
    for e in std::fs::read_dir("/sys/class/hwmon").into_iter().flatten().flatten() {
        if std::fs::read_to_string(e.path().join("name")).map(|s| s.trim() == "coretemp").unwrap_or(false) {
            if let Ok(v) = std::fs::read_to_string(e.path().join("temp1_input")) { return v.trim().parse::<f64>().unwrap_or(f64::NAN) / 1000.0; }
        }
    }
    f64::NAN
}
fn median(v: &mut [f64]) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); let n = v.len(); if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) } }
fn as_bytes<T>(x: &[T]) -> &[u8] {
    assert!(cfg!(target_endian = "little"));
    // SAFETY: T is f64 or [f64; 2] (plain old data, no padding); the byte view covers exactly the slice.
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) }
}
fn write_bin<T>(p: &Path, x: &[T]) { std::fs::write(p, as_bytes(x)).unwrap_or_else(|e| panic!("{}: {e}", p.display())); }
fn read_f64(p: &Path) -> Vec<f64> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    assert_eq!(b.len() % 8, 0);
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_z(p: &Path) -> Vec<Z> { read_f64(p).chunks_exact(2).map(|c| [c[0], c[1]]).collect() }
fn data_dir(a: &Args) -> PathBuf { PathBuf::from(a.get("data", "data")) }

/// Background sampler: peak GPU memory of this process and of the device, GPU temperature, power and SM clock, CPU package temperature.
struct Monitor { stop: Arc<AtomicBool>, h: Option<std::thread::JoinHandle<String>> }
impl Monitor {
    fn start(gpu: bool) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let pid = std::process::id().to_string();
        let h = std::thread::spawn(move || {
            let (mut proc_mib, mut dev_mib, mut gtemp, mut gpow, mut cmax, mut clk_min, mut clk_max) = (0f64, 0f64, 0f64, 0f64, 0f64, f64::MAX, 0f64);
            let c0 = cpu_temp_c();
            loop {
                cmax = cmax.max(cpu_temp_c());
                if gpu {
                    if let Ok(o) = std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).output() {
                        for l in String::from_utf8_lossy(&o.stdout).lines() {
                            let f: Vec<&str> = l.split(',').map(|s| s.trim()).collect();
                            if f.len() == 2 && f[0] == pid { proc_mib = proc_mib.max(f[1].parse().unwrap_or(0.0)); }
                        }
                    }
                    if let Ok(o) = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used,temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits"]).output() {
                        let s = String::from_utf8_lossy(&o.stdout);
                        let f: Vec<f64> = s.trim().split(',').map(|x| x.trim().parse().unwrap_or(f64::NAN)).collect();
                        if f.len() == 4 { dev_mib = dev_mib.max(f[0]); gtemp = gtemp.max(f[1]); gpow = gpow.max(f[2]); if f[3] > 0.0 { clk_min = clk_min.min(f[3]); clk_max = clk_max.max(f[3]); } }
                    }
                }
                if st.load(Ordering::Relaxed) { break; }
                std::thread::sleep(Duration::from_millis(200));
            }
            if gpu {
                format!("peak_vram_proc_mib={proc_mib:.0} peak_vram_dev_mib={dev_mib:.0} gpu_temp_max_c={gtemp:.0} gpu_power_max_w={gpow:.1} gpu_sm_clock_mhz={clk_min:.0}..{clk_max:.0} cpu_temp_start_c={c0:.0} cpu_temp_max_c={cmax:.0}")
            } else {
                format!("cpu_temp_start_c={c0:.0} cpu_temp_max_c={cmax:.0}")
            }
        });
        Self { stop, h: Some(h) }
    }
    fn finish(mut self) -> String { self.stop.store(true, Ordering::Relaxed); self.h.take().unwrap().join().unwrap() }
}

// ---------------------------------------------------------------- GPU Dirac library (repo gpu/dirac_gpu.cu, built from the 4c86b70 export)
type FnCreate = unsafe extern "C" fn(c_int, c_int, c_int, c_int, *const f32, *const c_void, *const c_void, *const f64, *const c_void, *const c_void, *const c_int, *const c_int, *const u8) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnAllocPin = unsafe extern "C" fn(usize) -> *mut c_void;
type FnFreePin = unsafe extern "C" fn(*mut c_void);
type FnDistill = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int, f64, c_int, *const f64, *mut f64, *mut f64, *mut f64) -> c_int;
type FnSolveFull = unsafe extern "C" fn(*mut c_void, c_int, c_int, f64, c_int, *const f64, *const f64, *mut f64, *mut f64, *mut f64, *mut c_int, *mut c_int, *mut f64) -> c_int;
type FnGpuMeson = unsafe extern "C" fn(c_int, *const Z, *const Z, *const *const f64, *const *const Z, *mut Z);
type FnRelease = unsafe extern "C" fn() -> c_int;

fn open_lib(path: &str, flags: c_int) -> *mut c_void {
    let c = CString::new(path).unwrap();
    // SAFETY: `c` is NUL-terminated and outlives the call; the handle is never closed.
    let h = unsafe { dlopen(c.as_ptr(), flags) };
    if h.is_null() {
        // SAFETY: dlerror returns a valid C string after a failed dlopen.
        panic!("dlopen({path}) failed: {}", unsafe { CStr::from_ptr(dlerror()) }.to_string_lossy());
    }
    h
}
fn sym(h: *mut c_void, name: &str) -> *mut c_void {
    let c = CString::new(name).unwrap();
    // SAFETY: valid handle from open_lib, NUL-terminated name.
    let p = unsafe { dlsym(h, c.as_ptr()) };
    assert!(!p.is_null(), "symbol {name} missing");
    p
}
fn gpu_dir() -> String { std::env::var("KB_GPU_DIR").expect("KB_GPU_DIR (directory holding libdirac_gpu.so / libmeson_gpu.so)") }

struct DiracGpu { create: FnCreate, destroy: FnDestroy, release_ws: FnDestroy, alloc_pin: FnAllocPin, free_pin: FnFreePin, distill: FnDistill, solve_full: FnSolveFull }
impl DiracGpu {
    fn load() -> Self {
        let h = open_lib(&format!("{}/libdirac_gpu.so", gpu_dir()), RTLD_NOW);
        // SAFETY: each symbol is transmuted to the exact C signature declared in gpu/dirac_gpu.cu at 4c86b70.
        unsafe { Self {
            create: std::mem::transmute(sym(h, "dirac_gpu_create")), destroy: std::mem::transmute(sym(h, "dirac_gpu_destroy")),
            release_ws: std::mem::transmute(sym(h, "dirac_gpu_release_workspace")), alloc_pin: std::mem::transmute(sym(h, "dirac_gpu_alloc_pinned")),
            free_pin: std::mem::transmute(sym(h, "dirac_gpu_free_pinned")), distill: std::mem::transmute(sym(h, "dirac_gpu_distill_slice")),
            solve_full: std::mem::transmute(sym(h, "dirac_gpu_solve_full_f64")),
        } }
    }
    /// Same flattening as src/bin/bench_dirac.rs `make_ctx` (gauge f32/f64 links, clover and inverse, neighbour tables, time-wrap flags).
    fn make_ctx(&self, op: &DiracOp) -> *mut c_void {
        let d = op.lat.dims;
        let fwd_i: Vec<c_int> = op.lat.fwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
        let bwd_i: Vec<c_int> = op.lat.bwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
        let l32: Vec<f32> = op.links12_f32.iter().flat_map(|a| a.iter().copied()).collect();
        let l64: Vec<f64> = op.links12_f64.iter().flat_map(|a| a.iter().copied()).collect();
        // SAFETY: all host arrays are live, sized for this lattice, and only read during the call (#[repr(C)] clovers).
        let ctx = unsafe { (self.create)(d[0] as c_int, d[1] as c_int, d[2] as c_int, d[3] as c_int,
            l32.as_ptr(), op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
            l64.as_ptr(), op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
            fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr()) };
        assert!(!ctx.is_null(), "dirac_gpu_create failed");
        ctx
    }
}

// ---------------------------------------------------------------- configuration, operator and distillation basis
fn cnfg_path(a: &Args, open: bool) -> PathBuf { PathBuf::from(a.get("cnfg", "cnfg")).join(if open { "Em1Opn_n1" } else { "Em1Per_n1" }) }
fn load_field(a: &Args, open: bool) -> GaugeField {
    let p = cnfg_path(a, open);
    let t0 = Instant::now();
    let gf = GaugeField::from_openqcd_file(&p, open).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let load_ms = ms(t0);
    let hdr = std::fs::read(&p).unwrap();
    let file_plaq = f64::from_le_bytes(hdr[16..24].try_into().unwrap());
    let calc = gf.openqcd_plaq(open);
    println!("RESULT what=gauge file={} dims={:?} load_ms={load_ms:.0} plaq_file={file_plaq:.15} plaq_bismuth={calc:.15} plaq_diff={:.3e} plaq_per_colour={:.6}",
             p.display(), gf.lat.dims, (calc - file_plaq).abs(), calc / 3.0);
    gf
}
fn mass(a: &Args) -> (f64, &'static str) { match a.s("quark").as_str() { "charm" => (0.15, "charm"), "light" => (-0.33, "light"), q => panic!("quark {q}") } }

/// Orthonormal spatial basis V(t) of one time slice, column-major `(3 V3) x n_ev`, entry `xyz * 3 + colour`.
/// Random complex columns + two passes of modified Gram-Schmidt (same construction as `DistillationBasis::random_orthonormal`,
/// with an independent seed per slice so any slice can be regenerated alone). NOT Laplacian eigenvectors.
fn basis_slice(t: usize, nrow: usize, n_ev: usize, out: &mut [Z]) {
    let mut rng = Rng(SEED_V ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for k in 0..n_ev {
        let (prev, rest) = out.split_at_mut(k * nrow);
        let col = &mut rest[..nrow];
        for z in col.iter_mut() { *z = [rng.sym(), rng.sym()]; }
        for _pass in 0..2 {
            for j in 0..k {
                let cj = &prev[j * nrow..(j + 1) * nrow];
                let (mut dr, mut di) = (0.0, 0.0);
                for i in 0..nrow { dr += cj[i][0] * col[i][0] + cj[i][1] * col[i][1]; di += cj[i][0] * col[i][1] - cj[i][1] * col[i][0]; }
                for i in 0..nrow { col[i][0] -= dr * cj[i][0] - di * cj[i][1]; col[i][1] -= dr * cj[i][1] + di * cj[i][0]; }
            }
        }
        let n = col.iter().map(|z| z[0] * z[0] + z[1] * z[1]).sum::<f64>().sqrt();
        for z in col.iter_mut() { z[0] /= n; z[1] /= n; }
    }
}
/// Fill `buf` (one `(3 V3) x n_ev` block per listed slice) in parallel on all available cores.
fn basis_many(slices: &[usize], nrow: usize, n_ev: usize, buf: &mut [Z]) {
    let nt = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut groups: Vec<Vec<(usize, &mut [Z])>> = (0..nt).map(|_| Vec::new()).collect();
    for (i, c) in buf.chunks_mut(nrow * n_ev).enumerate() { groups[i % nt].push((slices[i], c)); }
    std::thread::scope(|s| for g in groups { s.spawn(move || for (t, c) in g { basis_slice(t, nrow, n_ev, c) }); });
}
fn orthonormality_error(v: &[Z], nrow: usize, n_ev: usize) -> f64 {
    let mut g = vec![[0.0; 2]; n_ev * n_ev];
    zgemm(Layout::ColMajor, CTranspose::ConjTrans, CTranspose::NoTrans, n_ev, n_ev, nrow, [1., 0.], v, nrow, v, nrow, [0., 0.], &mut g, n_ev);
    let mut e = 0f64;
    for j in 0..n_ev { for i in 0..n_ev { let w = if i == j { 1.0 } else { 0.0 }; e = e.max((g[i + n_ev * j][0] - w).hypot(g[i + n_ev * j][1])); } }
    e
}
fn tau_path(d: &Path, bc: &str, quark: &str, t: usize, n_ev: usize) -> PathBuf { d.join(format!("tau_{bc}_{quark}_nev{n_ev}_t{t}.bin")) }

// ---------------------------------------------------------------- Stage 1: full slices on the RTX 5080
fn stage_gpu(a: &Args) {
    let (bc, open, bcs) = a.bc();
    let (m0, quark) = mass(a);
    let n_ev = a.u("nev", 200);
    let ts: Vec<usize> = a.s("ts").split(',').map(|x| x.parse().unwrap()).collect();
    let dd = data_dir(a);
    let mon = Monitor::start(true);
    let gpu = DiracGpu::load();
    let gf = load_field(a, open);
    let lat = gf.lat.clone();
    let (lt, v3) = (lat.dims[0], lat.dims[1] * lat.dims[2] * lat.dims[3]);
    let (nrow, dim) = (3 * v3, 4 * n_ev);
    let t0 = Instant::now();
    let op = DiracOp::new_with_bc(&gf, m0, CSW, bc);
    let op_ms = ms(t0);
    drop(gf);
    // V for all 48 slices goes into pinned host memory (library API dirac_gpu_alloc_pinned): 48 x 41,472 x 200 complex doubles.
    let vlen = lt * nrow * n_ev;
    let pinned = a.get("pinned", "1") == "1";
    let t0 = Instant::now();
    // SAFETY: pinned buffer of vlen complex doubles from cudaHostAlloc, zeroed before a slice is formed, freed at the end.
    let (vptr, mut vown): (*mut Z, Vec<Z>) = if pinned {
        let p = unsafe { (gpu.alloc_pin)(vlen * 16) } as *mut Z;
        assert!(!p.is_null(), "pinned allocation of {} MiB failed", vlen * 16 >> 20);
        unsafe { std::ptr::write_bytes(p, 0, vlen) };
        (p, Vec::new())
    } else { let mut v = vec![[0.0; 2]; vlen]; (v.as_mut_ptr(), std::mem::take(&mut v)) };
    let vall: &mut [Z] = if pinned { unsafe { std::slice::from_raw_parts_mut(vptr, vlen) } } else { &mut vown[..] };
    let all: Vec<usize> = (0..lt).collect();
    basis_many(&all, nrow, n_ev, vall);
    let basis_ms = ms(t0);
    let orth = orthonormality_error(&vall[ts[0] * nrow * n_ev..(ts[0] + 1) * nrow * n_ev], nrow, n_ev);
    println!("RESULT what=gpu_setup bc={bcs} quark={quark} m0={m0} nev={n_ev} rhs_per_slice={dim} op_build_ms={op_ms:.0} basis_ms={basis_ms:.0} basis_gib={:.2} pinned={pinned} orth_err={orth:.2e} threads={}",
             (vlen * 16) as f64 / (1u64 << 30) as f64, std::thread::available_parallelism().map_or(0, |n| n.get()));
    let t0 = Instant::now();
    let ctx = gpu.make_ctx(&op);
    let setup_ms = ms(t0);
    println!("RESULT what=gpu_ctx bc={bcs} quark={quark} ctx_setup_ms={setup_ms:.1}");
    let mut taus: Vec<Vec<f64>> = Vec::new();
    for (i, &t) in ts.iter().enumerate() {
        let mut tau = vec![0.0f64; lt * dim * dim * 2];
        let (mut mres, mut lib_ms) = (0.0, 0.0);
        let t0 = Instant::now();
        // SAFETY: ctx live; vall holds lt x (3 V3 x n_ev) complex doubles; tau holds lt x dim x dim complex doubles.
        let rc = unsafe { (gpu.distill)(ctx, t as c_int, n_ev as c_int, BATCH_R, PREC_MODE, TOL, MAX_ITERS, vptr as *const f64, tau.as_mut_ptr(), &mut mres, &mut lib_ms) };
        let wall = ms(t0);
        assert_eq!(rc, 0, "dirac_gpu_distill_slice(t={t}) rc={rc} max_res={mres:.2e}");
        assert!(mres <= TOL, "residual {mres:.2e} > {TOL:.0e}");
        let tmax = tau.chunks_exact(2).map(|z| z[0].hypot(z[1])).fold(0f64, f64::max);
        println!("RESULT what=gpu_slice bc={bcs} quark={quark} nev={n_ev} slice_index={i} state={} t_src={t} rhs={dim} wall_ms={wall:.1} lib_ms={lib_ms:.1} ms_per_rhs={:.3} max_true_f64_res={mres:.3e} tau_max_abs={tmax:.3e} sinks_projected={lt}",
                 if i == 0 { "cold" } else { "warm" }, wall / dim as f64);
        let t0 = Instant::now();
        write_bin(&tau_path(&dd, bcs, quark, t, n_ev), &tau);
        println!("RESULT what=gpu_write t_src={t} write_ms={:.0} bytes={}", ms(t0), tau.len() * 8);
        taus.push(tau);
    }
    let block = |tau: &[f64], t: usize| -> Vec<Z> { (0..dim * dim).map(|i| [tau[(t * dim * dim + i) * 2], tau[(t * dim * dim + i) * 2 + 1]]).collect() };
    let frob = |b: &[Z]| b.iter().map(|z| z[0] * z[0] + z[1] * z[1]).sum::<f64>().sqrt();
    // g5_err is relative to the block's own norm; abs_err = g5_err x |block|_F, and block/source_block compares the block with
    // the source-slice block tau(t,t) (the solver residual is relative to the whole solution, so far blocks carry larger relative error).
    for (i, &t) in ts.iter().enumerate() {
        let bt = block(&taus[i], t);
        let e = perambulator_g5_error(&bt, &bt, n_ev);
        println!("RESULT what=g5 bc={bcs} quark={quark} pair={t}<-{t} g5_err={e:.3e} block_frob={:.3e}", frob(&bt));
    }
    if ts.len() >= 2 {
        let (a0, b0) = (ts[0], ts[1]);
        let (fw, rv, src) = (block(&taus[0], b0), block(&taus[1], a0), block(&taus[0], a0));
        let e = perambulator_g5_error(&fw, &rv, n_ev);
        println!("RESULT what=g5 bc={bcs} quark={quark} pair={b0}<-{a0}_vs_{a0}<-{b0} g5_err={e:.3e} block_frob={:.3e} abs_err_frob={:.3e} block_over_source_block={:.3e} err_over_source_block={:.3e}",
                 frob(&fw), e * frob(&fw), frob(&fw) / frob(&src), e * frob(&fw) / frob(&src));
    }
    // SAFETY: ctx is exclusively owned here; release then destroy; pinned buffer no longer referenced.
    unsafe { (gpu.release_ws)(ctx); (gpu.destroy)(ctx); if pinned { (gpu.free_pin)(vptr as *mut c_void); } }
    println!("RESULT what=gpu_resources bc={bcs} quark={quark} vmhwm_mib={:.0} {}", vmhwm_mib(), mon.finish());
}

// ---------------------------------------------------------------- Stage 2: Bismuth CPU (and GPU solve-only) on the first 16 columns
fn stage_cpu(a: &Args) {
    let (bc, open, bcs) = a.bc();
    let (m0, quark) = mass(a);
    let n_ev = a.u("nev", 200);
    let t_src = a.u("tsrc", 16);
    let nrhs = a.u("nrhs", 16);
    let dd = data_dir(a);
    let mon = Monitor::start(true);
    let gf = load_field(a, open);
    let lat = gf.lat.clone();
    let op = DiracOp::new_with_bc(&gf, m0, CSW, bc);
    drop(gf);
    let (lt, v3, vol, half) = (lat.dims[0], lat.dims[1] * lat.dims[2] * lat.dims[3], lat.vol, lat.half);
    let (nrow, dim) = (3 * v3, 4 * n_ev);
    let mut vall = vec![[0.0; 2]; lt * nrow * n_ev];
    let all: Vec<usize> = (0..lt).collect();
    basis_many(&all, nrow, n_ev, &mut vall);
    // The first `nrhs` columns of the slice in build_perambulator_slice order: rhs r -> spin r / n_ev, mode r % n_ev.
    let mut bs: Vec<Vec<Spinor>> = vec![vec![[[[0.0; 2]; 3]; 4]; vol]; nrhs];
    for (r, b) in bs.iter_mut().enumerate() {
        let (sp, k) = (r / n_ev, r % n_ev);
        let col = &vall[(t_src * n_ev + k) * nrow..][..nrow];
        for xyz in 0..v3 { let id = lat.eo_of_lex[t_src * v3 + xyz]; for c in 0..3 { b[id][sp][c] = col[xyz * 3 + c]; } }
    }
    println!("RESULT what=cpu_setup bc={bcs} quark={quark} m0={m0} nrhs={nrhs} threads={}", std::thread::available_parallelism().map_or(0, |n| n.get()));
    let t0 = Instant::now();
    let (xs, st) = solve_mrhs_bicgstab(&op, &bs, TOL, MAX_ITERS as usize);
    let solve_ms = ms(t0);
    assert!(st.converged, "CPU mRHS did not converge: {st:?}");
    let mut res_ind = 0f64;
    for r in 0..nrhs { res_ind = res_ind.max(true_rel_residual(&op, &xs[r], &bs[r])); }
    println!("RESULT what=cpu_solve bc={bcs} quark={quark} nrhs={nrhs} solve_ms={solve_ms:.1} ms_per_rhs={:.2} iters={} restarts={} solver_res={:.3e} independent_res={res_ind:.3e}",
             solve_ms / nrhs as f64, st.inner_matvecs, st.outer_restarts, st.max_true_rel_res);
    // CPU projection onto all lt sink slices (same loop as distill::build_perambulator_slice, timed separately).
    let t0 = Instant::now();
    let mut tau_cpu = vec![[0.0; 2]; lt * dim * nrhs]; // [t][col j][row]
    let mut xsl = vec![[0.0; 2]; nrow * nrhs];
    let mut proj = vec![[0.0; 2]; n_ev * nrhs];
    for t in 0..lt { for sp in 0..4 {
        for j in 0..nrhs { for xyz in 0..v3 { let id = lat.eo_of_lex[t * v3 + xyz]; for c in 0..3 { xsl[j * nrow + xyz * 3 + c] = xs[j][id][sp][c]; } } }
        zgemm(Layout::ColMajor, CTranspose::ConjTrans, CTranspose::NoTrans, n_ev, nrhs, nrow, [1., 0.], &vall[t * nrow * n_ev..][..nrow * n_ev], nrow, &xsl, nrow, [0., 0.], &mut proj, n_ev);
        for j in 0..nrhs { for k in 0..n_ev { tau_cpu[(t * nrhs + j) * dim + sp * n_ev + k] = proj[j * n_ev + k]; } }
    } }
    let proj_ms = ms(t0);
    println!("RESULT what=cpu_projection bc={bcs} quark={quark} nrhs={nrhs} sinks={lt} proj_ms={proj_ms:.1} ms_per_rhs={:.2}", proj_ms / nrhs as f64);
    // Perambulator columns vs the Stage 1 GPU slice (same sources, all lt sink times).
    let tp = tau_path(&dd, bcs, quark, t_src, n_ev);
    if tp.exists() {
        let g = read_f64(&tp);
        assert_eq!(g.len(), lt * dim * dim * 2);
        let (mut dmax, mut tmax, mut worst_col) = (0f64, 0f64, 0f64);
        for j in 0..nrhs {
            let (mut num, mut den) = (0.0, 0.0);
            for t in 0..lt { for row in 0..dim {
                let gi = (t * dim * dim + j * dim + row) * 2;
                let (gr, gm) = (g[gi], g[gi + 1]);
                let c = tau_cpu[(t * nrhs + j) * dim + row];
                let d = (gr - c[0]).hypot(gm - c[1]);
                dmax = dmax.max(d); tmax = tmax.max(gr.hypot(gm)); num += d * d; den += gr * gr + gm * gm;
            } }
            worst_col = worst_col.max((num / den).sqrt());
        }
        println!("RESULT what=tau_gpu_vs_cpu bc={bcs} quark={quark} columns={nrhs} entries={} max_abs_diff={dmax:.3e} max_abs_tau={tmax:.3e} rel_to_max={:.3e} worst_column_rel_frob={worst_col:.3e}",
                 nrhs * lt * dim, dmax / tmax);
    } else { println!("RESULT what=tau_gpu_vs_cpu skipped=no_stage1_file path={}", tp.display()); }
    // GPU solve-only on the same sources (full even-odd solve + FP64 residual), cold then warm; full solution-vector comparison.
    if a.get("gpu", "1") == "1" {
        let gpu = DiracGpu::load();
        let ctx = gpu.make_ctx(&op);
        let r = nrhs;
        let pack = |src: &[Vec<Spinor>], par: usize| -> Vec<f64> {
            let mut o = vec![0.0f64; half * 24 * r];
            for (q, x) in src.iter().enumerate() { for s in 0..half { for sp in 0..4 { for c in 0..3 { let k = (sp * 3 + c) * 2;
                o[(s * 24 + k) * r + q] = x[par * half + s][sp][c][0]; o[(s * 24 + k + 1) * r + q] = x[par * half + s][sp][c][1]; } } } }
            o
        };
        let (be, bo) = (pack(&bs, 0), pack(&bs, 1));
        let (mut xe, mut xo) = (vec![0.0f64; half * 24 * r], vec![0.0f64; half * 24 * r]);
        for pass in ["cold", "warm"] {
            let (mut mres, mut mv, mut rst, mut gms) = (0.0, 0 as c_int, 0 as c_int, 0.0);
            let t0 = Instant::now();
            // SAFETY: ctx live; be/bo/xe/xo each hold half_vol x 24 x R doubles in the R-interleaved layout of solve_schur.
            let rc = unsafe { (gpu.solve_full)(ctx, r as c_int, PREC_MODE, TOL, MAX_ITERS, be.as_ptr(), bo.as_ptr(), xe.as_mut_ptr(), xo.as_mut_ptr(), &mut mres, &mut mv, &mut rst, &mut gms) };
            let wall = ms(t0);
            assert_eq!(rc, 0, "dirac_gpu_solve_full_f64 rc={rc} res={mres:.2e}");
            println!("RESULT what=gpu_solve_only bc={bcs} quark={quark} pass={pass} nrhs={r} wall_ms={wall:.1} device_ms={gms:.1} ms_per_rhs_wall={:.2} ms_per_rhs_device={:.2} iters={mv} restarts={rst} max_true_f64_res={mres:.3e}",
                     wall / r as f64, gms / r as f64);
        }
        let (mut dmax, mut xmax, mut worst) = (0f64, 0f64, 0f64);
        for q in 0..r {
            let (mut num, mut den) = (0.0, 0.0);
            for (par, buf) in [(0usize, &xe), (1, &xo)] { for s in 0..half { for sp in 0..4 { for c in 0..3 { let k = (sp * 3 + c) * 2;
                let g = [buf[(s * 24 + k) * r + q], buf[(s * 24 + k + 1) * r + q]];
                let cpu = xs[q][par * half + s][sp][c];
                let d = (g[0] - cpu[0]).hypot(g[1] - cpu[1]);
                dmax = dmax.max(d); xmax = xmax.max(cpu[0].hypot(cpu[1])); num += d * d; den += cpu[0] * cpu[0] + cpu[1] * cpu[1];
            } } } }
            worst = worst.max((num / den).sqrt());
        }
        println!("RESULT what=solution_gpu_vs_cpu bc={bcs} quark={quark} vectors={r} entries_per_vector={} max_abs_diff={dmax:.3e} max_abs_x={xmax:.3e} rel_to_max={:.3e} worst_vector_rel_norm={worst:.3e}",
                 vol * 12, dmax / xmax);
        // SAFETY: exclusive ctx.
        unsafe { (gpu.release_ws)(ctx); (gpu.destroy)(ctx); }
    }
    println!("RESULT what=cpu_resources bc={bcs} quark={quark} vmhwm_mib={:.0} {}", vmhwm_mib(), mon.finish());
}

// ---------------------------------------------------------------- Stage 3 inputs
/// Operator bank of one time slice, sink form: 7 Diagonal, 7 Cross, 7 Paired (the 7+7+7 families of the GPU engine).
struct Bank { d: Vec<Vec<f64>>, h: Vec<Vec<Z>> }
impl Bank {
    fn views(&self) -> Vec<MesonOp<'_>> {
        self.d.iter().map(|v| MesonOp::Diagonal(v)).chain(self.h[..7].iter().map(|x| MesonOp::Cross(x))).chain(self.h[7..].iter().map(|x| MesonOp::Paired(x))).collect()
    }
    /// Source form B = gamma_0 A^dagger gamma_0 in the openQCD chiral basis: Diagonal swaps its spin halves, Cross/Paired take H -> H^dagger.
    fn source_form(&self, n: usize) -> Bank {
        let h = n / 2;
        Bank {
            d: self.d.iter().map(|v| v[h..].iter().chain(&v[..h]).copied().collect()).collect(),
            h: self.h.iter().map(|m| (0..h * h).map(|i| { let z = m[i / h + h * (i % h)]; [z[0], -z[1]] }).collect()).collect(),
        }
    }
    fn save(&self, d: &Path, tag: &str) {
        let flat_d: Vec<f64> = self.d.iter().flatten().copied().collect();
        let flat_h: Vec<Z> = self.h.iter().flatten().copied().collect();
        write_bin(&d.join(format!("ops_{tag}_diag.bin")), &flat_d);
        write_bin(&d.join(format!("ops_{tag}_h.bin")), &flat_h);
    }
    fn load(d: &Path, tag: &str, n: usize) -> Bank {
        let h = n / 2;
        let fd = read_f64(&d.join(format!("ops_{tag}_diag.bin")));
        let fh = read_z(&d.join(format!("ops_{tag}_h.bin")));
        assert_eq!((fd.len(), fh.len()), (7 * n, 14 * h * h), "ops_{tag}");
        Bank { d: fd.chunks(n).map(|c| c.to_vec()).collect(), h: fh.chunks(h * h).map(|c| c.to_vec()).collect() }
    }
}
const SIGMAS: [f64; 7] = [0.12, 0.2, 0.3, 0.45, 0.65, 1.0, f64::INFINITY];
fn profile(p: usize, k: usize, n_ev: usize) -> f64 { let x = k as f64 / n_ev as f64; if SIGMAS[p].is_infinite() { 1.0 } else { (-x * x / (2.0 * SIGMAS[p] * SIGMAS[p])).exp() } }

/// Real operator bank on slice `t`: D_i = V(t)^H nabla_i V(t) from the gauge links (central covariant difference),
/// profiles f_p over the mode index, Diagonal = gamma_5 (x) f_p, Cross = sum_i gamma_i (x) f_p D_i f_p, Paired = sum_i diag(s_i, s_i) (x) f_p D_i f_p.
fn build_bank(gf: &GaugeField, v: &[Z], t: usize, n_ev: usize) -> Bank {
    use bismuth::dirac::{cmul, su3_dag};
    let lat = &gf.lat;
    let v3 = lat.dims[1] * lat.dims[2] * lat.dims[3];
    let nrow = 3 * v3;
    let (n, h) = (4 * n_ev, 2 * n_ev);
    let mut dmat: Vec<Vec<Z>> = Vec::new();
    let mut nv = vec![[0.0; 2]; nrow * n_ev];
    for mu in 1..4 {
        for xyz in 0..v3 {
            let id = lat.eo_of_lex[t * v3 + xyz];
            let (fw, bw) = (gf.step(id, mu, true), gf.step(id, mu, false));
            let (xf, xb) = (lat.lex_of_eo[fw] - t * v3, lat.lex_of_eo[bw] - t * v3);
            let (u, ub) = (gf.link(id, mu), su3_dag(gf.link(bw, mu)));
            for k in 0..n_ev {
                let col = &v[k * nrow..][..nrow];
                for c in 0..3 {
                    let mut s = [0.0; 2];
                    for e in 0..3 {
                        let p = cmul(u[c][e], col[xf * 3 + e]);
                        let q = cmul(ub[c][e], col[xb * 3 + e]);
                        s[0] += 0.5 * (p[0] - q[0]); s[1] += 0.5 * (p[1] - q[1]);
                    }
                    nv[k * nrow + xyz * 3 + c] = s;
                }
            }
        }
        let mut dm = vec![[0.0; 2]; n_ev * n_ev];
        zgemm(Layout::ColMajor, CTranspose::ConjTrans, CTranspose::NoTrans, n_ev, n_ev, nrow, [1., 0.], v, nrow, &nv, nrow, [0., 0.], &mut dm, n_ev);
        dmat.push(dm);
    }
    // Pauli matrices sigma_1..3 (row, col) and gamma_k block -i sigma_k for Cross.
    let pauli = |i: usize, r: usize, c: usize| -> Z { match (i, r, c) {
        (0, 0, 1) | (0, 1, 0) => [1., 0.], (1, 0, 1) => [0., -1.], (1, 1, 0) => [0., 1.], (2, 0, 0) => [1., 0.], (2, 1, 1) => [-1., 0.], _ => [0., 0.] } };
    let mut b = Bank { d: Vec::new(), h: Vec::new() };
    for p in 0..7 { b.d.push((0..n).map(|r| { let sp = r / n_ev; (if sp < 2 { 1.0 } else { -1.0 }) * profile(p, r % n_ev, n_ev) }).collect()); }
    for cross in [true, false] { for p in 0..7 {
        let mut m = vec![[0.0; 2]; h * h];
        for bcol in 0..2 { for l in 0..n_ev { for arow in 0..2 { for k in 0..n_ev {
            let mut s = [0.0; 2];
            for i in 0..3 {
                let pz = pauli(i, arow, bcol);
                if pz == [0., 0.] { continue; }
                let coef = if cross { [pz[1], -pz[0]] } else { pz }; // -i * sigma for gamma_k blocks
                let w = profile(p, k, n_ev) * profile(p, l, n_ev);
                let dz = dmat[i][k + n_ev * l];
                let z = cmul(coef, [w * dz[0], w * dz[1]]);
                s[0] += z[0]; s[1] += z[1];
            }
            m[(arow * n_ev + k) + h * (bcol * n_ev + l)] = s;
        } } } }
        b.h.push(m);
    } }
    b
}
fn gamma5_dagger(f: &[Z], n: usize) -> Vec<Z> {
    let h = n / 2;
    (0..n * n).map(|i| { let (r, c) = (i % n, i / n); let z = f[c + n * r]; let s = if (r < h) == (c < h) { 1.0 } else { -1.0 }; [s * z[0], -s * z[1]] }).collect()
}
fn extract(tau: &[f64], t: usize, dim: usize) -> Vec<Z> { (0..dim * dim).map(|i| [tau[(t * dim * dim + i) * 2], tau[(t * dim * dim + i) * 2 + 1]]).collect() }
/// Dense check of one table entry: -Tr(A F B R) with A, B assembled as full n x n matrices.
fn dense_entry(n: usize, a: &MesonOp, b: &MesonOp, f: &[Z], r: &[Z]) -> Z {
    let h = n / 2;
    let dense = |op: &MesonOp| -> Vec<Z> {
        let mut m = vec![[0.0; 2]; n * n];
        match *op {
            MesonOp::Diagonal(d) => for i in 0..n { m[i * (n + 1)] = [d[i], 0.] },
            MesonOp::Paired(x) => for (k, v) in x.iter().enumerate() { let (i, j) = (k % h, k / h); m[i + n * j] = *v; m[h + i + n * (h + j)] = *v },
            MesonOp::Cross(x) => for (k, v) in x.iter().enumerate() { let (i, j) = (k % h, k / h); m[i + n * (h + j)] = *v; m[h + i + n * j] = [-v[0], -v[1]] },
        }
        m
    };
    let (da, db) = (dense(a), dense(b));
    let (mut af, mut br) = (vec![[0.0; 2]; n * n], vec![[0.0; 2]; n * n]);
    zgemm(Layout::ColMajor, CTranspose::NoTrans, CTranspose::NoTrans, n, n, n, [1., 0.], &da, n, f, n, [0., 0.], &mut af, n);
    zgemm(Layout::ColMajor, CTranspose::NoTrans, CTranspose::NoTrans, n, n, n, [1., 0.], &db, n, r, n, [0., 0.], &mut br, n);
    let mut s = [0.0; 2];
    for i in 0..n { for j in 0..n { let (x, y) = (af[i + n * j], br[j + n * i]); s[0] += x[0] * y[0] - x[1] * y[1]; s[1] += x[0] * y[1] + x[1] * y[0]; } }
    [-s[0], -s[1]]
}
fn stage_prep(a: &Args) {
    let n_ev = a.u("nev", 200);
    let (t_src, t_snk) = (a.u("tsrc", 16), a.u("tsnk", 24));
    let dd = data_dir(a);
    let out = dd.join(format!("s3_nev{n_ev}"));
    std::fs::create_dir_all(&out).unwrap();
    let n = 4 * n_ev;
    let gf = load_field(a, false);
    let lat = gf.lat.clone();
    let v3 = lat.dims[1] * lat.dims[2] * lat.dims[3];
    let nrow = 3 * v3;
    let batch_t: Vec<usize> = (0..6).map(|k| t_snk - 5 + k).collect(); // six sink times ending at t_snk
    let mut slices = vec![t_src];
    slices.extend(&batch_t);
    let mut v = vec![[0.0; 2]; slices.len() * nrow * n_ev];
    basis_many(&slices, nrow, n_ev, &mut v);
    for (i, &t) in slices.iter().enumerate() {
        let b = build_bank(&gf, &v[i * nrow * n_ev..][..nrow * n_ev], t, n_ev);
        b.save(&out, &format!("t{t}"));
    }
    let fwd = read_f64(&tau_path(&dd, "per", "charm", t_src, n_ev));
    let rev = read_f64(&tau_path(&dd, "per", "charm", t_snk, n_ev));
    let (f, r) = (extract(&fwd, t_snk, n), extract(&rev, t_src, n));
    let rg = gamma5_dagger(&f, n);
    let (mut num, mut den) = (0.0, 0.0);
    for (x, y) in r.iter().zip(&rg) { num += (x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2); den += x[0] * x[0] + x[1] * x[1]; }
    write_bin(&out.join("F_single.bin"), &f);
    write_bin(&out.join("R_single.bin"), &r);
    println!("RESULT what=prep single=F(t{t_snk}<-t{t_src}),R(t{t_src}<-t{t_snk}) measured_reverse_vs_g5_relation={:.3e} n={n}", (num / den).sqrt());
    for (k, &t) in batch_t.iter().enumerate() {
        let fk = extract(&fwd, t, n);
        write_bin(&out.join(format!("F_b{k}.bin")), &fk);
        write_bin(&out.join(format!("R_b{k}.bin")), &gamma5_dagger(&fk, n));
    }
    println!("RESULT what=prep batch_sink_times={batch_t:?} batch_reverse=gamma5_F^dagger_gamma5 source_t={t_src}");
    // Dense cross-check entries for the single table (compared later against the oneMKL reference).
    let sink = Bank::load(&out, &format!("t{t_snk}"), n);
    let src = Bank::load(&out, &format!("t{t_src}"), n).source_form(n);
    let (sv, bv) = (sink.views(), src.views());
    let picks = [(0usize, 0usize), (3, 10), (7, 7), (9, 16), (14, 14), (20, 2)];
    let mut dense = Vec::new();
    for &(i, j) in &picks { dense.push(dense_entry(n, &sv[i], &bv[j], &f, &r)); }
    write_bin(&out.join("dense_single.bin"), &dense);
    println!("RESULT what=prep dense_entries={picks:?}");
    // Generated 1300 x 1300 set (325 modes): random F, R and banks. Timing/size control only, not physics.
    if a.get("gen1300", "1") == "1" {
        let (ng, hg) = (1300usize, 650usize);
        let mut rng = Rng(0x1300_1300);
        let mut rz = |len: usize, s: f64| -> Vec<Z> { (0..len).map(|_| [s * rng.sym(), s * rng.sym()]).collect() };
        let (fg, rgg) = (rz(ng * ng, 1e-3), rz(ng * ng, 1e-3));
        write_bin(&out.join("F_gen1300.bin"), &fg);
        write_bin(&out.join("R_gen1300.bin"), &rgg);
        for tag in ["gA", "gB"] {
            let b = Bank { d: (0..7).map(|_| rz(ng, 1.0).iter().map(|z| z[0]).collect()).collect(), h: (0..14).map(|_| rz(hg * hg, 0.05)).collect() };
            b.save(&out, tag);
        }
        println!("RESULT what=prep gen1300=written");
    }
}

// ---------------------------------------------------------------- Stage 3 engines
type CblasZgemm = unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, c_int, *const Z, *const Z, c_int, *const Z, c_int, *const Z, *mut Z, c_int);
struct Vendor { zgemm: CblasZgemm, set_threads: Box<dyn Fn(usize) + Sync>, get_threads: Box<dyn Fn() -> usize + Sync>, desc: String }
fn load_vendor(kind: &str) -> Vendor {
    if kind.starts_with("blis-") {
        let path = std::env::var("KB_BLIS").expect("KB_BLIS");
        let h = open_lib(&path, RTLD_NOW);
        // SAFETY: Debian x86-64 BLIS 2.1, pthread, dim_t i64 and LP64 CBLAS.
        unsafe {
            let ver: unsafe extern "C" fn() -> *const c_char = std::mem::transmute(sym(h, "bli_info_get_version_str"));
            let setn: unsafe extern "C" fn(i64) = std::mem::transmute(sym(h, "bli_thread_set_num_threads"));
            let getn: unsafe extern "C" fn() -> i64 = std::mem::transmute(sym(h, "bli_thread_get_num_threads"));
            Vendor { zgemm: std::mem::transmute(sym(h, "cblas_zgemm")), set_threads: Box::new(move |n| setn(n as i64)), get_threads: Box::new(move || getn() as usize),
                     desc: format!("BLIS {} [{}]", CStr::from_ptr(ver()).to_string_lossy(), path) }
        }
    } else if kind.starts_with("mkl") {
        let path = std::env::var("KB_MKL").expect("KB_MKL");
        let h = open_lib(&path, RTLD_NOW | RTLD_DEEPBIND);
        // SAFETY: MKL C API exports with these exact signatures.
        unsafe {
            let ver: unsafe extern "C" fn(*mut c_char, c_int) = std::mem::transmute(sym(h, "mkl_get_version_string"));
            let mut buf = [0 as c_char; 256];
            ver(buf.as_mut_ptr(), 255);
            let setn: unsafe extern "C" fn(c_int) = std::mem::transmute(sym(h, "MKL_Set_Num_Threads"));
            let dynf: unsafe extern "C" fn(c_int) = std::mem::transmute(sym(h, "MKL_Set_Dynamic"));
            let getn: unsafe extern "C" fn() -> c_int = std::mem::transmute(sym(h, "MKL_Get_Max_Threads"));
            dynf(0);
            Vendor { zgemm: std::mem::transmute(sym(h, "cblas_zgemm")), set_threads: Box::new(move |n| setn(n as c_int)), get_threads: Box::new(move || getn() as usize),
                     desc: format!("{} [{}]", CStr::from_ptr(buf.as_ptr()).to_string_lossy().trim(), path) }
        }
    } else {
        let path = std::env::var("KB_OPENBLAS").expect("KB_OPENBLAS");
        let h = open_lib(&path, RTLD_NOW);
        // SAFETY: OpenBLAS exports with these exact signatures.
        unsafe {
            let cfg: unsafe extern "C" fn() -> *const c_char = std::mem::transmute(sym(h, "openblas_get_config"));
            let setn: unsafe extern "C" fn(c_int) = std::mem::transmute(sym(h, "openblas_set_num_threads"));
            let getn: unsafe extern "C" fn() -> c_int = std::mem::transmute(sym(h, "openblas_get_num_threads"));
            Vendor { zgemm: std::mem::transmute(sym(h, "cblas_zgemm")), set_threads: Box::new(move |n| setn(n as c_int)), get_threads: Box::new(move || getn() as usize),
                     desc: format!("{} [{}]", CStr::from_ptr(cfg()).to_string_lossy(), path) }
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn vz(v: &Vendor, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: Z, a: *const Z, lda: usize, b: *const Z, ldb: usize, c: *mut Z, ldc: usize) {
    let fl = |t: bool| if t { 112 } else { 111 };
    // SAFETY: column-major LP64 CBLAS call; callers pass pointers into live buffers whose extents cover (ld x cols) and a disjoint C.
    unsafe { (v.zgemm)(102, fl(ta), fl(tb), m as c_int, n as c_int, k as c_int, &alpha, a, lda as c_int, b, ldb as c_int, &[0.0, 0.0], c, ldc as c_int) }
}
const CHUNK: usize = 4096;
/// The same 42-product reuse algorithm as bismuth's generic meson_correlators path (U_i = A_i F, W_j = (B_j R)^T, then
/// out = -sum_x U_i[x] W_j[x]) with every GEMM done by the vendor library.
/// outer = 24 worker threads over operators and trace chunks, vendor at 1 thread (the earlier harness's setup);
/// inner = operators in sequence with the vendor's own 24 threads, one vendor GEMM for the whole trace.
#[allow(clippy::too_many_arguments)]
fn vendor_table(v: &Vendor, outer: bool, nthreads: usize, n: usize, sink: &[MesonOp], source: &[MesonOp], f: &[Z], r: &[Z], work: &mut Vec<Z>, out: &mut [Z]) {
    let (h, nn, s, t) = (n / 2, n * n, sink.len(), source.len());
    let nchunks = nn.div_ceil(CHUNK);
    let need = (s + t) * nn + if outer { nchunks * s * t } else { 0 };
    if work.len() < need { work.resize(need, [0.0; 2]); }
    let (ops, parts) = work[..need].split_at_mut((s + t) * nn);
    let block = |q: usize, dst: &mut [Z]| {
        let (op, sunk) = if q < s { (sink[q], true) } else { (source[q - s], false) };
        match op {
            MesonOp::Diagonal(d) => for (k, o) in dst.iter_mut().enumerate() {
                let (x, w) = if sunk { (f[k], d[k % n]) } else { (r[k % n * n + k / n], d[k / n]) };
                *o = [w * x[0], w * x[1]];
            },
            MesonOp::Paired(m) | MesonOp::Cross(m) => for blk in 0..2 {
                let (src, al) = if matches!(op, MesonOp::Cross(_)) { (1 - blk, if blk == 0 { 1. } else { -1. }) } else { (blk, 1.) };
                if sunk { vz(v, false, false, h, n, h, [al, 0.], m.as_ptr(), h, f[src * h..].as_ptr(), n, dst[blk * h..].as_mut_ptr(), n) }
                else { vz(v, true, true, n, h, h, [al, 0.], r[src * h..].as_ptr(), n, m.as_ptr(), h, dst[blk * n * h..].as_mut_ptr(), n) }
            },
        }
    };
    let is_diag = |q: usize| matches!(if q < s { sink[q] } else { source[q - s] }, MesonOp::Diagonal(_));
    let slots: Vec<Mutex<Option<&mut [Z]>>> = ops.chunks_mut(nn).map(|c| Mutex::new(Some(c))).collect();
    let next = AtomicUsize::new(0);
    let run_par = |sel: &dyn Fn(usize) -> bool| {
        let idx: Vec<usize> = (0..s + t).filter(|&q| sel(q)).collect();
        next.store(0, Ordering::SeqCst);
        std::thread::scope(|sc| for _ in 0..nthreads { sc.spawn(|| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= idx.len() { break; }
            let q = idx[i];
            let dst = slots[q].lock().unwrap().take().unwrap();
            block(q, dst);
        }); });
    };
    if outer { run_par(&|_| true); } else {
        run_par(&is_diag); // elementwise diagonal scaling on all threads (no vendor call)
        for q in 0..s + t { if !is_diag(q) { let dst = slots[q].lock().unwrap().take().unwrap(); block(q, dst); } }
    }
    drop(slots);
    let (u, w) = ops.split_at(s * nn);
    if outer {
        let pslots: Vec<Mutex<Option<&mut [Z]>>> = parts.chunks_mut(s * t).map(|c| Mutex::new(Some(c))).collect();
        next.store(0, Ordering::SeqCst);
        std::thread::scope(|sc| for _ in 0..nthreads { sc.spawn(|| loop {
            let q = next.fetch_add(1, Ordering::Relaxed);
            if q >= nchunks { break; }
            let (c0, len) = (q * CHUNK, CHUNK.min(nn - q * CHUNK));
            let p = pslots[q].lock().unwrap().take().unwrap();
            vz(v, true, false, s, t, len, [1., 0.], u[c0..].as_ptr(), nn, w[c0..].as_ptr(), nn, p.as_mut_ptr(), s);
        }); });
        drop(pslots);
        for (x, o) in out.iter_mut().enumerate() {
            let sum = parts.chunks(s * t).fold([0.; 2], |acc, p| [acc[0] + p[x][0], acc[1] + p[x][1]]);
            *o = [-sum[0], -sum[1]];
        }
    } else {
        vz(v, true, false, s, t, nn, [1., 0.], u.as_ptr(), nn, w.as_ptr(), nn, out.as_mut_ptr(), s);
        for o in out.iter_mut() { *o = [-o[0], -o[1]]; }
    }
}

struct GpuMeson { f: FnGpuMeson, release: FnRelease }
impl GpuMeson {
    fn load() -> Self {
        let h = open_lib(&format!("{}/libmeson_gpu.so", gpu_dir()), RTLD_NOW);
        // SAFETY: exact signatures of gpu/meson_gpu.cu at 4c86b70.
        unsafe { Self { f: std::mem::transmute(sym(h, "bismuth_gpu_meson")), release: std::mem::transmute(sym(h, "meson_gpu_release")) } }
    }
    fn table(&self, n: usize, sink: &Bank, src: &Bank, f: &[Z], r: &[Z], out: &mut [Z]) {
        let ds: Vec<*const f64> = sink.d.iter().chain(&src.d).map(|v| v.as_ptr()).collect();
        let hs: Vec<*const Z> = sink.h.iter().chain(&src.h).map(|v| v.as_ptr()).collect();
        assert_eq!((ds.len(), hs.len(), out.len()), (14, 28, M * M));
        // SAFETY: 14 diagonals of n reals, 28 blocks of (n/2)^2 complex, f and r n x n, out 441 entries, all live for the call.
        unsafe { (self.f)(n as c_int, f.as_ptr(), r.as_ptr(), ds.as_ptr(), hs.as_ptr(), out.as_mut_ptr()) }
    }
}

struct Job { f: Vec<Z>, r: Vec<Z>, sink: Bank, src: Bank }
fn load_jobs(a: &Args, kind: &str, n: usize) -> (Vec<Job>, PathBuf) {
    let n_ev = a.u("nev", 200);
    let dir = data_dir(a).join(format!("s3_nev{n_ev}"));
    let (t_src, t_snk) = (a.u("tsrc", 16), a.u("tsnk", 24));
    let jobs = match kind {
        "single" if n == 4 * n_ev => vec![Job { f: read_z(&dir.join("F_single.bin")), r: read_z(&dir.join("R_single.bin")),
                                                 sink: Bank::load(&dir, &format!("t{t_snk}"), n), src: Bank::load(&dir, &format!("t{t_src}"), n).source_form(n) }],
        "single" => vec![Job { f: read_z(&dir.join("F_gen1300.bin")), r: read_z(&dir.join("R_gen1300.bin")), sink: Bank::load(&dir, "gA", n), src: Bank::load(&dir, "gB", n).source_form(n) }],
        "batch6" => (0..6).map(|k| Job { f: read_z(&dir.join(format!("F_b{k}.bin"))), r: read_z(&dir.join(format!("R_b{k}.bin"))),
                                         sink: Bank::load(&dir, &format!("t{}", t_snk - 5 + k), n), src: Bank::load(&dir, &format!("t{t_src}"), n).source_form(n) }).collect(),
        k => panic!("kind {k}"),
    };
    for j in &jobs { assert_eq!((j.f.len(), j.r.len()), (n * n, n * n)); }
    (jobs, dir)
}
fn stage_tables(a: &Args) {
    let engine = a.s("engine");
    let kind = a.s("kind");
    let n = a.u("n", 800);
    let reps = a.u("reps", 5);
    let round = a.u("round", 0);
    let nthreads = std::thread::available_parallelism().map_or(1, |x| x.get());
    let (jobs, dir) = load_jobs(a, &kind, n);
    let nj = jobs.len();
    let ref_path = dir.join(format!("ref_mkl_{kind}_n{n}.bin"));
    let mut outs = vec![vec![[f64::NAN; 2]; M * M]; nj];
    let mut times = Vec::new();
    let mut note = String::new();
    let views: Vec<(Vec<MesonOp>, Vec<MesonOp>)> = jobs.iter().map(|j| (j.sink.views(), j.src.views())).collect();
    let hwm0 = vmhwm_mib();
    let mut cold_ms = f64::NAN;
    match engine.as_str() {
        "bismuth" => {
            let mut work = Vec::new();
            for rep in 0..=reps {
                let t0 = Instant::now();
                for ((j, vw), o) in jobs.iter().zip(&views).zip(outs.iter_mut()) { meson_correlators(n, &vw.0, &vw.1, &j.f, &j.r, &mut work, o); }
                if rep == 0 { cold_ms = ms(t0); } else { times.push(ms(t0)); }
            }
            note = format!("pool_threads={nthreads}");
        }
        "compensated" => {
            for rep in 0..=reps {
                let t0 = Instant::now();
                for ((j, vw), o) in jobs.iter().zip(&views).zip(outs.iter_mut()) { compensated::table(n, &vw.0, &vw.1, &j.f, &j.r, o); }
                if rep == 0 { cold_ms = ms(t0); } else { times.push(ms(t0)); }
            }
            note = format!("variant=compensated pool_threads={nthreads}");
        }
        e if e.starts_with("blis-") || e.starts_with("mkl") || e.starts_with("ob") => {
            let v = load_vendor(e);
            let outer = e.ends_with("outer");
            let want = if outer { 1 } else { nthreads };
            (v.set_threads)(want);
            let got = (v.get_threads)();
            assert_eq!(got, want, "vendor thread count {got} != {want}");
            let mut work = Vec::new();
            for rep in 0..=reps {
                let t0 = Instant::now();
                for ((j, vw), o) in jobs.iter().zip(&views).zip(outs.iter_mut()) { vendor_table(&v, outer, nthreads, n, &vw.0, &vw.1, &j.f, &j.r, &mut work, o); }
                if rep == 0 { cold_ms = ms(t0); } else { times.push(ms(t0)); }
            }
            let mode = if outer { format!("outer{nthreads}x1") } else { format!("inner1x{nthreads}") };
            note = format!("vendor=\"{}\" mode={mode} worker_threads={nthreads} vendor_threads={got}", v.desc);
        }
        "gpu" => {
            let g = GpuMeson::load();
            for rep in 0..=reps {
                let t0 = Instant::now();
                for (j, o) in jobs.iter().zip(outs.iter_mut()) { g.table(n, &j.sink, &j.src, &j.f, &j.r, o); }
                if rep > 0 { times.push(ms(t0)); }
            }
            // SAFETY: no GPU meson call in flight.
            let rc = unsafe { (g.release)() };
            note = format!("release_rc={rc}");
        }
        "dynamic" => {
            // Reimplementation of the gpu/meson_sched.h rule: the CPU takes a table only while its estimate beats
            // 0.92 x (remaining + GPU in flight) x the GPU estimate; estimates seeded from one warm call each.
            let g = GpuMeson::load();
            let mut work = Vec::new();
            let mut tmp = vec![[0.0; 2]; M * M];
            let t0 = Instant::now(); g.table(n, &jobs[0].sink, &jobs[0].src, &jobs[0].f, &jobs[0].r, &mut tmp); let _ = ms(t0);
            let t0 = Instant::now(); g.table(n, &jobs[0].sink, &jobs[0].src, &jobs[0].f, &jobs[0].r, &mut tmp); let tg_est = ms(t0);
            let t0 = Instant::now(); meson_correlators(n, &views[0].0, &views[0].1, &jobs[0].f, &jobs[0].r, &mut work, &mut tmp); let _ = ms(t0);
            let t0 = Instant::now(); meson_correlators(n, &views[0].0, &views[0].1, &jobs[0].f, &jobs[0].r, &mut work, &mut tmp); let tc_est = ms(t0);
            let mut splits = Vec::new();
            for rep in 0..=reps {
                let res: Vec<Mutex<Vec<Z>>> = (0..nj).map(|_| Mutex::new(vec![[f64::NAN; 2]; M * M])).collect();
                let next = AtomicUsize::new(0);
                let gpu_busy = AtomicUsize::new(0);
                let (tg_us, tc_us) = (AtomicI64::new((tg_est * 1e3) as i64), AtomicI64::new((tc_est * 1e3) as i64));
                let (ncpu, ngpu) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    sc.spawn(|| { let mut w = Vec::new(); let mut o = vec![[0.0; 2]; M * M]; loop {
                        let cur = next.load(Ordering::Acquire);
                        if cur >= nj { break; }
                        let (rem, inflight) = ((nj - cur) as f64, gpu_busy.load(Ordering::Acquire) as f64);
                        let (tg, tc) = (tg_us.load(Ordering::Relaxed) as f64, tc_us.load(Ordering::Relaxed) as f64);
                        if tc > 0.92 * (rem + inflight) * tg { break; }
                        let idx = next.fetch_add(1, Ordering::AcqRel);
                        if idx >= nj { break; }
                        let c0 = Instant::now();
                        meson_correlators(n, &views[idx].0, &views[idx].1, &jobs[idx].f, &jobs[idx].r, &mut w, &mut o);
                        tc_us.store(((tc as i64) + c0.elapsed().as_micros() as i64) / 2, Ordering::Relaxed);
                        *res[idx].lock().unwrap() = o.clone(); ncpu.fetch_add(1, Ordering::Relaxed);
                    } });
                    let mut o = vec![[0.0; 2]; M * M];
                    loop {
                        let idx = next.fetch_add(1, Ordering::AcqRel);
                        if idx >= nj { break; }
                        gpu_busy.store(1, Ordering::Release);
                        let g0 = Instant::now();
                        g.table(n, &jobs[idx].sink, &jobs[idx].src, &jobs[idx].f, &jobs[idx].r, &mut o);
                        gpu_busy.store(0, Ordering::Release);
                        tg_us.store((tg_us.load(Ordering::Relaxed) + g0.elapsed().as_micros() as i64) / 2, Ordering::Relaxed);
                        *res[idx].lock().unwrap() = o.clone(); ngpu.fetch_add(1, Ordering::Relaxed);
                    }
                });
                if rep > 0 { times.push(ms(t0)); splits.push(format!("{}g+{}c", ngpu.load(Ordering::Relaxed), ncpu.load(Ordering::Relaxed))); }
                for (k, m) in res.into_iter().enumerate() { outs[k] = m.into_inner().unwrap(); }
            }
            // SAFETY: no GPU meson call in flight.
            let rc = unsafe { (g.release)() };
            note = format!("est_gpu_ms={tg_est:.1} est_cpu_ms={tc_est:.1} splits={} release_rc={rc}", splits.join(","));
        }
        e => panic!("engine {e}"),
    }
    let hwm = vmhwm_mib();
    let results: Vec<Z> = outs.iter().flatten().copied().collect();
    assert!(results.iter().flatten().all(|v| v.is_finite()));
    write_bin(Path::new(&a.s("capture")), &results);
    let mut tv = times.clone();
    let med = median(&mut tv);
    // Verification of every entry of every table against the oneMKL reference (written by the untimed mkl-ref run).
    let mut verdict = String::new();
    if a.get("write-ref", "0") == "1" {
        let flat: Vec<Z> = outs.iter().flatten().copied().collect();
        write_bin(&ref_path, &flat);
        verdict.push_str("wrote_reference=1 ");
        if kind == "single" && n == 4 * a.u("nev", 200) {
            let dense = read_z(&dir.join("dense_single.bin"));
            let picks = [(0usize, 0usize), (3, 10), (7, 7), (9, 16), (14, 14), (20, 2)];
            let mut worst = 0f64;
            for (&(i, j), d) in picks.iter().zip(&dense) { let o = outs[0][i + M * j]; worst = worst.max((o[0] - d[0]).hypot(o[1] - d[1]) / d[0].hypot(d[1])); }
            verdict.push_str(&format!("dense_check_entries={} dense_check_max_rel={worst:.3e} ", picks.len()));
        }
    }
    if ref_path.exists() {
        let rf = read_z(&ref_path);
        assert_eq!(rf.len(), nj * M * M);
        let scale = rf.iter().map(|z| z[0].hypot(z[1])).fold(0f64, f64::max);
        let (mut max_rel, mut max_abs, mut fails, mut nonfinite, mut over_rel) = (0f64, 0f64, 0usize, 0usize, 0usize);
        for (o, rr) in outs.iter().flatten().zip(&rf) {
            if !(o[0].is_finite() && o[1].is_finite()) { nonfinite += 1; continue; }
            let d = (o[0] - rr[0]).hypot(o[1] - rr[1]);
            let m = rr[0].hypot(rr[1]);
            max_abs = max_abs.max(d);
            if m > 0.0 { max_rel = max_rel.max(d / m); }
            if d > 1e-12 * m { over_rel += 1; }
            if d > 1e-12 * m + 1e-15 * scale { fails += 1; }
        }
        verdict.push_str(&format!("entries={} fails_vs_mkl={fails} rel_gt_1e-12_no_floor={over_rel} nonfinite={nonfinite} max_rel_vs_mkl={max_rel:.3e} max_abs_vs_mkl={max_abs:.3e} table_scale={scale:.3e}", nj * M * M));
    }
    let source_id = bismuth::BUW_SOURCE_ID;
    note.push_str(&format!(" first_call_ms={cold_ms:.6}"));
    let tstr: Vec<String> = times.iter().map(|x| format!("{x:.3}")).collect();
    println!("RESULT what=tables engine={engine} kind={kind} n={n} round={round} tables={nj} reps={reps} median_ms={med:.3} per_table_ms={:.3} min_ms={:.3} samples=[{}] vmhwm_mib={hwm:.1} vmhwm_before_compute_mib={hwm0:.1} {verdict} source_id={source_id} {note}",
             med / nj as f64, times.iter().cloned().fold(f64::MAX, f64::min), tstr.join(","));
}

fn gen(a:&Args) {
    let out=data_dir(a).join("s3_nev200");
    std::fs::create_dir_all(&out).unwrap();
        let (ng, hg) = (1300usize, 650usize);
        let mut rng = Rng(0x1300_1300);
        let mut rz = |len: usize, s: f64| -> Vec<Z> { (0..len).map(|_| [s * rng.sym(), s * rng.sym()]).collect() };
        let (fg, rgg) = (rz(ng * ng, 1e-3), rz(ng * ng, 1e-3));
        write_bin(&out.join("F_gen1300.bin"), &fg);
        write_bin(&out.join("R_gen1300.bin"), &rgg);
        for tag in ["gA", "gB"] {
            let b = Bank { d: (0..7).map(|_| rz(ng, 1.0).iter().map(|z| z[0]).collect()).collect(), h: (0..14).map(|_| rz(hg * hg, 0.05)).collect() };
            b.save(&out, tag);
        }
 }
fn main() {
    let (sub, a) = Args::parse();
    match sub.as_str() {
        "gen" => gen(&a),
        "gpu" => stage_gpu(&a),
        "cpu" => stage_cpu(&a),
        "prep" => stage_prep(&a),
        "tables" => stage_tables(&a),
        _ => { eprintln!("usage: bench_knechtli_em1 gpu|cpu|prep|tables --key value ..."); std::process::exit(2); }
    }
}
