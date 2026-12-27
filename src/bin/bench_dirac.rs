//! Bismuth 4D Wilson-Clover mRHS Operator & Solver Benchmark (AVX2 CPU + optional CUDA GPU).
//! Measures honest apples-to-apples throughput vs fair optimized R=1 baselines & hardware rooflines.

use bismuth::dirac::clover::{CloverF32, CloverF64};
use bismuth::dirac::gauge::Rng;
use bismuth::dirac::mg::TwoGridMg;
use bismuth::dirac::mrhs::MrhsHalf;
use bismuth::dirac::op::{DiracOp, Spinor};
use bismuth::dirac::solver::{solve_fgmres_precond, solve_mrhs_bicgstab, solve_mrhs_fast, solve_single_bicgstab, true_rel_residual};
use bismuth::dirac::{GaugeField, Lattice};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::hint::black_box;
use std::time::Instant;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

type FnCreate = unsafe extern "C" fn(c_int, c_int, c_int, c_int, *const f32, *const CloverF32, *const CloverF32, *const f64, *const CloverF64, *const CloverF64, *const c_int, *const c_int, *const u8) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnBench = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *const f32, *mut f32, *mut f64) -> c_int;
type FnSolve = unsafe extern "C" fn(*mut c_void, c_int, c_int, f64, c_int, *const f64, *mut f64, *mut c_int, *mut c_int, *mut f64) -> c_int;
type FnAllocPin = unsafe extern "C" fn(usize) -> *mut c_void;
type FnFreePin = unsafe extern "C" fn(*mut c_void);
type FnStream = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, f64, c_int, *const *const f64, *const *mut f64, *mut f64, *mut f64) -> c_int;
type FnFull = unsafe extern "C" fn(*mut c_void, c_int, c_int, f64, c_int, *const f64, *const f64, *mut f64, *mut f64, *mut f64, *mut c_int, *mut c_int, *mut f64) -> c_int;
type FnDuet = unsafe extern "C" fn(*mut c_void, c_int, c_int, f64, c_int, *const f64, *const f64, *mut f64, *mut f64, *mut f64, *mut c_int, *mut c_int, *mut f64, *const Policy, *mut c_int) -> c_int;
type FnDistill = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int, f64, c_int, *const f64, *mut f64, *mut f64, *mut f64) -> c_int;

/// `DiracDuetPolicy` of gpu/bismuth_gpu.h.
#[repr(C)]
struct Policy { a: f64, cap: c_int, rate: f64 }

struct GpuLib {
    create: FnCreate, destroy: FnDestroy, bench: FnBench, solve: FnSolve,
    release_ws: Option<FnDestroy>, alloc_pin: Option<FnAllocPin>, free_pin: Option<FnFreePin>,
    solve_stream: Option<FnStream>, distill_slice: Option<FnDistill>,
    full: Option<FnFull>, duet: Option<FnDuet>,
}

impl GpuLib {
    fn load() -> Result<Self, String> {
        let path = "target/release/libdirac_gpu.so";
        let p = CString::new(path).unwrap();
        let h = unsafe { dlopen(p.as_ptr(), 2) }; // SAFETY: a NUL-terminated path, to a library of this repository.
        if h.is_null() {
            // SAFETY: dlerror returns null or a valid C string, copied here before any further dl* call.
            let msg = unsafe {
                let e = dlerror();
                (!e.is_null()).then(|| CStr::from_ptr(e).to_string_lossy().into_owned())
            };
            return Err(format!("cannot open {path}: {}", msg.unwrap_or_else(|| "no dlerror".into())));
        }
        let sym = |n: &str| { let s = CString::new(n).unwrap(); unsafe { dlsym(h, s.as_ptr()) } }; // SAFETY: h is the open library, s a NUL-terminated name.
        let required = ["dirac_gpu_create", "dirac_gpu_destroy", "dirac_gpu_bench_schur", "dirac_gpu_solve_schur_f64"];
        let [c, d, b, slv] = required.map(sym);
        let missing: Vec<&str> = required.into_iter().zip([c, d, b, slv]).filter(|(_, f)| f.is_null()).map(|(n, _)| n).collect();
        if !missing.is_empty() { return Err(format!("opened {path}, but required symbols are missing: {}", missing.join(", "))); }
        let opt = |n: &str| { let p = sym(n); if p.is_null() { None } else { Some(p) } };
        // SAFETY: required exports were checked above, optional exports are checked before casting,
        // and the library remains loaded for the lifetime of these CUDA ABI function pointers.
        Ok(unsafe { Self {
            create: core::mem::transmute(c), destroy: core::mem::transmute(d), bench: core::mem::transmute(b), solve: core::mem::transmute(slv),
            release_ws: opt("dirac_gpu_release_workspace").map(|p| core::mem::transmute(p)),
            alloc_pin: opt("dirac_gpu_alloc_pinned").map(|p| core::mem::transmute(p)),
            free_pin: opt("dirac_gpu_free_pinned").map(|p| core::mem::transmute(p)),
            solve_stream: opt("dirac_gpu_solve_stream_f64").map(|p| core::mem::transmute(p)),
            distill_slice: opt("dirac_gpu_distill_slice").map(|p| core::mem::transmute(p)),
            full: opt("dirac_gpu_solve_full_f64").map(|p| core::mem::transmute(p)),
            duet: opt("dirac_gpu_solve_duet_f64").map(|p| core::mem::transmute(p)),
        } })
    }
    /// # Safety
    /// The library behind `self` is loaded; its `dirac_gpu_create` copies the arrays of `op` before it returns.
    unsafe fn make_ctx(&self, op: &DiracOp) -> *mut c_void {
        let d = op.lat.dims;
        let fwd_i: Vec<c_int> = op.lat.fwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
        let bwd_i: Vec<c_int> = op.lat.bwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
        let l32: Vec<f32> = op.links12_f32.iter().flat_map(|a| a.iter().copied()).collect();
        let l64: Vec<f64> = op.links12_f64.iter().flat_map(|a| a.iter().copied()).collect();
        let ctx = (self.create)(d[0] as c_int, d[1] as c_int, d[2] as c_int, d[3] as c_int,
            l32.as_ptr(), op.clover_f32.as_ptr(), op.clover_inv_f32.as_ptr(),
            l64.as_ptr(), op.clover_f64.as_ptr(), op.clover_inv_f64.as_ptr(),
            fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
        assert!(!ctx.is_null(), "dirac_gpu_create failed");
        ctx
    }
}

/// Right-hand side `r` of `n` in the GPU's layout for full solves: each half is `[half_vol][24][n]`, even sites first.
fn full_field(even: &[f64], odd: &[f64], n: usize, r: usize) -> Vec<Spinor> {
    [even, odd].into_iter().flat_map(|half| half.chunks_exact(24 * n).map(move |site| {
        core::array::from_fn(|sp| core::array::from_fn(|c| core::array::from_fn(|re| site[((sp * 3 + c) * 2 + re) * n + r])))
    })).collect()
}

/// Panics unless the CPU finds that `x` solves `D x = b` to `tol`, whatever the solver reported.
fn check_solution(what: &str, op: &DiracOp, x: &[Spinor], b: &[Spinor], tol: f64) {
    let res = true_rel_residual(op, x, b);
    assert!(res <= tol, "{what}: residual on the CPU {res:.2e} > {tol:.0e}");
}

/// The largest difference between the perambulator columns `got` and `want`, and the largest entry of `want`.
fn column_difference(got: &[[f64; 2]], want: &[[f64; 2]]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).fold((0.0f64, 0.0f64), |(far, size), (a, b)| {
        let d = (a[0] - b[0]).hypot(a[1] - b[1]);
        (if far.is_nan() || d <= far { far } else { d }, size.max(b[0].hypot(b[1])))
    })
}

/// 100% On-GPU mixed-precision solver (`dirac_gpu_solve_schur_f64`) with true unpreconditioned f64 residual check!
fn solve_gpu_mixed(
    gpu: &GpuLib, ctx: *mut c_void, op: &DiracOp, bs: &[Vec<Spinor>],
    prec_mode: i32, tol: f64, max_iters: usize,
) -> (Vec<Vec<Spinor>>, usize, usize, f64, f64, f64) {
    let nrhs = bs.len();
    let (v, h) = (op.lat.vol, op.lat.half);
    let mut bts = vec![vec![[[[0.0; 2]; 3]; 4]; h]; nrhs];
    let mut tmp_o = vec![[[[0.0; 2]; 3]; 4]; h];
    for r in 0..nrhs { op.eo_prepare_rhs(&bs[r], &mut bts[r], &mut tmp_o); }

    let mut h_bt64 = vec![0.0f64; h * 24 * nrhs];
    if prec_mode == 2 {
        for s in 0..h { for sp in 0..4 { for co in 0..3 { let k = (sp*3+co)*2;
            h_bt64[k * h + s] = bts[0][s][sp][co][0];
            h_bt64[(k+1) * h + s] = bts[0][s][sp][co][1];
        }}}
    } else {
        for r in 0..nrhs { for s in 0..h { for sp in 0..4 { for co in 0..3 { let k = (sp*3+co)*2;
            h_bt64[(s*24 + k)*nrhs + r] = bts[r][s][sp][co][0];
            h_bt64[(s*24 + k + 1)*nrhs + r] = bts[r][s][sp][co][1];
        }}}}
    }
    let mut h_xe64 = vec![0.0f64; h * 24 * nrhs];
    let (mut mv, mut rst, mut gms) = (0 as c_int, 0 as c_int, 0.0f64);
    let t_wall = Instant::now();
    let rc = unsafe { (gpu.solve)(ctx, nrhs as c_int, prec_mode, tol, max_iters as c_int, h_bt64.as_ptr(), h_xe64.as_mut_ptr(), &mut mv, &mut rst, &mut gms) }; // SAFETY: ctx was built from op and is alive; both arrays hold 24 * h * nrhs numbers.
    assert_eq!(rc, 0, "dirac_gpu_solve_schur_f64 failed");
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3;

    let mut xs = vec![vec![[[[0.0; 2]; 3]; 4]; v]; nrhs];
    let mut xe = vec![[[[0.0; 2]; 3]; 4]; h];
    let mut max_true = 0.0f64;
    for r in 0..nrhs {
        if prec_mode == 2 {
            for s in 0..h { for sp in 0..4 { for co in 0..3 { let k = (sp*3+co)*2;
                xe[s][sp][co] = [h_xe64[k * h + s], h_xe64[(k+1) * h + s]];
            }}}
        } else {
            for s in 0..h { for sp in 0..4 { for co in 0..3 { let k = (sp*3+co)*2;
                xe[s][sp][co] = [h_xe64[(s*24 + k)*nrhs + r], h_xe64[(s*24 + k + 1)*nrhs + r]];
            }}}
        }
        op.eo_reconstruct_x(&bs[r][h..], &xe, &mut xs[r], &mut tmp_o);
        let rr = true_rel_residual(op, &xs[r], &bs[r]);
        max_true = if max_true.is_nan() || rr.is_nan() { f64::NAN } else { max_true.max(rr) };
    }
    assert!(max_true.is_finite() && max_true <= tol, "GPU solver residual {max_true:.2e} > tol {tol:.0e}");
    (xs, mv as usize, rst as usize, max_true, gms, wall_ms)
}

fn bench_solvers(dims: [usize; 4], m0: f64, regime: &str, tol: f64, run_mg: bool, gpu: Option<&GpuLib>) {
    let lat = Lattice::new(dims);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 12, 0x5017);
    let plaq = gf.avg_plaquette();
    let op = DiracOp::new(&gf, m0, 1.769);
    let mut rng = Rng(0x9999);
    let nrhs = 16usize;
    let bs: Vec<Vec<Spinor>> = (0..nrhs).map(|_| (0..lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect()).collect();
    println!("\n=== SOLVER BENCH [{regime}] {:?} m0={m0:+.2} <P>={plaq:.3} tol={tol:.0e} ===", dims);

    // One untimed iteration of each, so that no timing pays for starting threads and loading code.
    black_box(solve_single_bicgstab(&op, &bs[0], tol, 1));
    black_box(solve_mrhs_bicgstab(&op, &bs, tol, 1));

    // 1. CPU Fair R=1 BiCGStab
    let t0 = Instant::now();
    let (x1, st1) = solve_single_bicgstab(&op, black_box(&bs[0]), tol, 1500);
    let cpu_r1_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("  CPU Fair R=1 BiCGStab : {:8.2} ms/RHS | iters={:<4} rst={} res={:.2e}", cpu_r1_ms, st1.inner_matvecs, st1.outer_restarts, st1.max_true_rel_res);

    // 2. CPU mRHS-16 BiCGStab
    let t0 = Instant::now();
    let (x16, st16) = solve_mrhs_bicgstab(&op, black_box(&bs), tol, 1500);
    let cpu_m16_ms = t0.elapsed().as_secs_f64() * 1e3 / nrhs as f64;
    println!("  CPU mRHS-16 BiCGStab  : {:8.2} ms/RHS | iters={:<4} rst={} res={:.2e} ({:.2}x vs CPU R=1)", cpu_m16_ms, st16.inner_matvecs, st16.outer_restarts, st16.max_true_rel_res, cpu_r1_ms / cpu_m16_ms);

    black_box((&x1, &x16));
    let mut x_mg = None;

    // 3. Adaptive Two-Grid MG (DD-alphaAMG) + FGMRES (on light mass or requested)
    if run_mg {
        let t_setup = Instant::now();
        let mg = TwoGridMg::setup(&op, [2, 2, 2, 2], 12, 3, 0x5e70);
        let setup_ms = t_setup.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let (xmg, stmg) = solve_fgmres_precond(&op, black_box(&bs[0]), 24, tol, 120, |re, ze| mg.precondition_schur_vcycle(&op, re, ze));
        let mg_ms = t0.elapsed().as_secs_f64() * 1e3;
        x_mg = Some(black_box(xmg));
        println!("  CPU 2-Grid MG FGMRES  : {:8.2} ms/RHS | outer={:<4} rst={} res={:.2e} (setup={:.1} ms, {:.2}x iter cut!)",
                 mg_ms, stmg.inner_matvecs, stmg.outer_restarts, stmg.max_true_rel_res, setup_ms, st1.inner_matvecs as f64 / stmg.inner_matvecs.max(1) as f64);
    }

    // 4. GPU Fair R=1 vs mRHS-16 (FP32 & Scaled-FP16) — 100% On-GPU f64/f32/f16!
    if let Some(gpu) = gpu {
        let ctx = unsafe { gpu.make_ctx(&op) }; // SAFETY: the library is loaded, and create copies the arrays of op before it returns.
        let (hx, mut ms) = (vec![0.5f32; op.lat.half * 24 * nrhs], 0.0);
        // SAFETY: ctx is alive, the input holds all 16 columns, and the library skips a null output. Untimed warmup.
        assert_eq!(unsafe { (gpu.bench)(ctx, nrhs as c_int, 0, 1, hx.as_ptr(), std::ptr::null_mut(), &mut ms) }, 0);
        println!("  GPU timing: call = host elapsed of the Schur solve call (incl. transfers, any workspace setup; excl. host even-odd prep,");
        println!("              reconstruction, residual check, which CPU times include); device = CUDA event span inside that call");
        let (_, mv1, r1, res1, gms1, wms1) = solve_gpu_mixed(gpu, ctx, &op, &bs[..1], 2, tol, 1500);
        println!("  GPU Fair R=1 BiCGStab : {:8.2} ms/RHS call (device={:6.2} ms/RHS) | iters={:<4} rst={} res={:.2e}", wms1, gms1, mv1, r1, res1);
        for &(mode, lbl) in &[(0, "GPU mRHS-16 FP32  "), (1, "GPU mRHS-16 FP16* "), (3, "GPU mRHS-16 Poly2 "), (4, "GPU mRHS-16 Poly8 ")] {
            let (_, mv, rst, res, gms, wms) = solve_gpu_mixed(gpu, ctx, &op, &bs, mode, tol, 1500);
            println!("  {lbl}    : {:8.2} ms/RHS call (device={:6.2} ms/RHS) | iters={:<4} rst={} res={:.2e} ({:.2}x device vs R=1)",
                     wms / nrhs as f64, gms / nrhs as f64, mv, rst, res, gms1 / (gms / nrhs as f64));
        }
        unsafe { (gpu.destroy)(ctx) }; // SAFETY: ctx came from create and is not used again.
    }
    // The CPU solutions are measured last, so that a failure loses no timing.
    check_solution("CPU R=1 BiCGStab", &op, &x1, &bs[0], tol);
    for (x, b) in x16.iter().zip(&bs) { check_solution("CPU mRHS-16 BiCGStab", &op, x, b, tol) }
    if let Some(x) = x_mg { check_solution("CPU 2-Grid MG FGMRES", &op, &x, &bs[0], tol) }
}

/// The optional solvers of the race against the present ones: 16 right-hand sides, host time of the whole call.
/// The order turns around in every round, and the first round does not count.
fn bench_fast(dims: [usize; 4], (regime, m0, policy): (&str, f64, Policy), tol: f64, rounds: usize, cpu: bool, gpu: Option<&GpuLib>) {
    let op = DiracOp::new(&GaugeField::thermalized(Lattice::new(dims), 5.8, 12, 0x5017), m0, 1.769);
    let (h, n, mut rng) = (op.lat.half, 16, Rng(0x9999));
    let bs: Vec<Vec<Spinor>> = (0..n).map(|_| (0..op.lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect()).collect();
    println!("\n=== {regime} {dims:?} m0={m0:+.2} tol={tol:.0e}, {n} right-hand sides, {rounds} rounds ===");
    // `call` returns its own milliseconds for one call, so that what it checks afterwards is not timed.
    let race = |names: &[&str], call: &mut dyn FnMut(usize) -> (f64, f64, usize, usize)| {
        let mut runs = vec![Vec::new(); names.len()];
        for round in 0..=rounds {
            for i in 0..names.len() {
                let i = if round % 2 == 0 { i } else { names.len() - 1 - i };
                let (ms, res, matvecs, fallback) = call(i);
                let ms = ms / n as f64;
                assert!(res <= tol, "{}: residual {res:.2e}", names[i]);
                if round > 0 { runs[i].push((ms, res, matvecs, fallback)); }
            }
        }
        for r in &mut runs { r.sort_by(|a, b| a.0.total_cmp(&b.0)); }
        for (name, r) in names.iter().zip(&runs) {
            let (ms, res, matvecs, fallback) = r[rounds / 2];
            println!("  {name:<28} {ms:9.3} ms/RHS median ({:.3} to {:.3}) | {:5.2}x | matvecs={matvecs} fallback={fallback} res={res:.2e}", r[0].0, r[rounds - 1].0, runs[0][rounds / 2].0 / ms);
        }
    };
    if cpu { race(&["CPU solve_mrhs_bicgstab", "CPU solve_mrhs_fast"], &mut |i| {
        let t = Instant::now();
        let (xs, res, matvecs, fallback) = if i == 0 {
            let (xs, s) = solve_mrhs_bicgstab(&op, black_box(&bs), tol, 1500);
            (xs, s.max_true_rel_res, s.inner_matvecs, 0)
        } else {
            let (xs, s) = solve_mrhs_fast(&op, black_box(&bs), tol, 1500);
            (xs, s.stats.max_true_rel_res, s.stats.inner_matvecs, s.fallback)
        };
        black_box(&xs);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        for (x, b) in xs.iter().zip(&bs) { check_solution("CPU solver", &op, x, b, tol) }
        (ms, res, matvecs, fallback)
    }) }
    let Some((gpu, full, duet)) = gpu.and_then(|g| Some((g, g.full?, g.duet?))) else { return };
    let half = |from: usize| -> Vec<f64> { (0..h * 24 * n).map(|k| { let (r, c) = (k % n, k / n % 24); bs[r][from + k / n / 24][c / 6][c / 2 % 3][c % 2] }).collect() };
    let (be, bo) = (half(0), half(h));
    for (r, b) in bs.iter().enumerate() { assert!(full_field(&be, &bo, n, r) == *b, "GPU layout of right-hand side {r}") }
    let (mut xe, mut xo) = (vec![0.0f64; be.len()], vec![0.0f64; be.len()]);
    let ctx = unsafe { gpu.make_ctx(&op) }; // SAFETY: the library is loaded, and create copies the arrays of op before it returns.
    race(&["GPU full, Poly8", "GPU duet, default policy", "GPU duet, policy of the race"], &mut |i| {
        let (mut res, mut matvecs, mut restarts, mut ms, mut fallback) = (f64::NAN, 0, 0, 0.0, 0);
        let (r, b, c, x, y) = (n as c_int, be.as_ptr(), bo.as_ptr(), xe.as_mut_ptr(), xo.as_mut_ptr());
        let policy = if i == 2 { &policy as *const Policy } else { core::ptr::null() };
        let (b, c) = (black_box(b), black_box(c));
        let t = Instant::now();
        // SAFETY: ctx is alive, every array holds 24 * h numbers per right-hand side, and policy is null or a live Policy.
        let rc = unsafe {
            if i == 0 { full(ctx, r, 4, tol, 1500, b, c, x, y, &mut res, &mut matvecs, &mut restarts, &mut ms) }
            else { duet(ctx, r, 4, tol, 1500, b, c, x, y, &mut res, &mut matvecs, &mut restarts, &mut ms, policy, &mut fallback) }
        };
        let wall = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(rc, 0, "GPU solve failed");
        for (r, b) in bs.iter().enumerate() { check_solution("GPU solver", &op, &full_field(black_box(&xe), black_box(&xo), n, r), b, tol) }
        (wall, res, matvecs as usize, fallback as usize)
    });
    unsafe { (gpu.destroy)(ctx) }; // SAFETY: ctx came from create and is not used again.
}

fn verify_gpu_vs_cpu(gpu: &GpuLib) {
    let lat = Lattice::new([4, 4, 4, 4]);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 6, 0x7777);
    let op = DiracOp::new(&gf, -0.2, 1.769);
    let h = lat.half;
    let mut rng = Rng(0x1234);
    let mut xs = vec![vec![[[[0.0; 2]; 3]; 4]; h]; 16];
    for r in 0..16 { for s in 0..h { for sp in 0..4 { for c in 0..3 { xs[r][s][sp][c] = [rng.sym(), rng.sym()]; } } } }
    let mut refs = vec![vec![[[[0.0; 2]; 3]; 4]; h]; 16];
    let (mut t1, mut t2) = (vec![[[[0.0;2];3];4]; h], vec![[[[0.0;2];3];4]; h]);
    for r in 0..16 { op.apply_schur_ee(&xs[r], &mut refs[r], &mut t1, &mut t2); }

    // SAFETY: pointers valid for duration of dirac_gpu_create.
    let ctx = unsafe { gpu.make_ctx(&op) }; // SAFETY: the library is loaded, and create copies the arrays of op before it returns.

    // 1. Verify R=16 FP32 and Scaled-FP16
    let mut hx = vec![0.0f32; h * 24 * 16];
    for s in 0..h { for sp in 0..4 { for c in 0..3 { let k = (sp*3+c)*2; for r in 0..16 {
        hx[(s*24 + k)*16 + r] = xs[r][s][sp][c][0] as f32;
        hx[(s*24 + k + 1)*16 + r] = xs[r][s][sp][c][1] as f32;
    }}}}
    for (name, mode, tol) in [("GPU FP32 R=16", 0, 2e-6), ("GPU Scaled-FP16 R=16", 1, 2e-3)] {
        let mut hy = vec![0.0f32; h * 24 * 16];
        let mut ms = 0.0;
        let rc = unsafe { (gpu.bench)(ctx, 16, mode, 1, hx.as_ptr(), hy.as_mut_ptr(), &mut ms) }; // SAFETY: ctx is alive; input and output hold 24 * h numbers per column.
        assert_eq!(rc, 0);
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for s in 0..h { for sp in 0..4 { for c in 0..3 { let k = (sp*3+c)*2; for r in 0..16 {
            let gr = hy[(s*24+k)*16+r] as f64; let gi = hy[(s*24+k+1)*16+r] as f64;
            let [rr, ri] = refs[r][s][sp][c];
            num += (gr - rr).powi(2) + (gi - ri).powi(2);
            den += rr*rr + ri*ri;
        }}}}
        let rel = (num / den).sqrt();
        println!("[VERIFY] {name:22} vs FP64 CPU ref: rel_err = {rel:.3e} (tol {tol:.0e})");
        assert!(rel < tol, "{name} accuracy failed: {rel:.3e}");
    }
    // 2. Verify fair R=1 SoA baseline
    let mut x1 = vec![0.0f32; 24 * h];
    for s in 0..h { for sp in 0..4 { for c in 0..3 { let k = (sp*3+c)*2;
        x1[k * h + s] = xs[0][s][sp][c][0] as f32;
        x1[(k + 1) * h + s] = xs[0][s][sp][c][1] as f32;
    }}}
    let mut y1 = vec![0.0f32; 24 * h];
    let mut ms = 0.0;
    let rc = unsafe { (gpu.bench)(ctx, 1, 2, 1, x1.as_ptr(), y1.as_mut_ptr(), &mut ms) }; // SAFETY: ctx is alive; input and output hold 24 * h numbers per column.
    assert_eq!(rc, 0);
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for s in 0..h { for sp in 0..4 { for c in 0..3 { let k = (sp*3+c)*2;
        let (gr, gi) = (y1[k*h+s] as f64, y1[(k+1)*h+s] as f64);
        let [rr, ri] = refs[0][s][sp][c];
        num += (gr - rr).powi(2) + (gi - ri).powi(2);
        den += rr*rr + ri*ri;
    }}}
    let rel1 = (num / den).sqrt();
    println!("[VERIFY] GPU Fair R=1 SoA       vs FP64 CPU ref: rel_err = {rel1:.3e} (tol 2e-6)");
    assert!(rel1 < 2e-6);
    unsafe { (gpu.destroy)(ctx) }; // SAFETY: ctx came from create and is not used again.
}

fn bench_lattice(dims: [usize; 4], iters_cpu: usize, iters_gpu: usize, gpu: Option<&GpuLib>) {
    let lat = Lattice::new(dims);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 2, 0x1337);
    let op = DiracOp::new(&gf, -0.2, 1.769);
    let h = lat.half;
    // Schur D_hat_ee = A_ee - D_eo A_oo^{-1} D_oe: 2 * 1320 (hops) + 2 * 552 (clovers) + 24 (sub) = 3,768 FLOPs per even site per RHS!
    let flops_per_rhs = h as f64 * 3768.0;
    println!("\n=== Lattice {:?} (V={}, half={}, Schur FLOPs/RHS={:.2} M) ===", dims, lat.vol, h, flops_per_rhs / 1e6);

    let cpu = format!("{:8}", format!("CPU {}t", cpu_threads()));
    // CPU Fair R=1 fused f32
    let x1 = vec![[0.5f32; 24]; h];
    let (mut y1, mut t1) = (vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h]);
    op.apply_schur_single_f32(&x1, &mut y1, &mut t1);
    let t0 = Instant::now();
    for _ in 0..iters_cpu { op.apply_schur_single_f32(black_box(&x1), &mut y1, &mut t1); black_box(&y1); }
    let cpu_r1_ms = t0.elapsed().as_secs_f64() * 1e3 / iters_cpu as f64;
    let cpu_r1_gf = flops_per_rhs / (cpu_r1_ms * 1e6);
    println!("  {cpu} f32 Fair R=1  : {:7.3} ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s (1.00x)", cpu_r1_ms, cpu_r1_ms, cpu_r1_gf);

    // CPU AVX2 mRHS f32 R = 8, 16, 32
    for &r_cnt in &[8usize, 16, 32] {
        let nb = r_cnt / 8;
        let x: Vec<_> = (0..nb).map(|_| { let mut m = MrhsHalf::<f32, 8>::zeros(h); m.data.fill(0.5); m }).collect();
        let mut y: Vec<_> = (0..nb).map(|_| MrhsHalf::<f32, 8>::zeros(h)).collect();
        let mut t: Vec<_> = (0..nb).map(|_| MrhsHalf::<f32, 8>::zeros(h)).collect();
        op.apply_schur_batch_f32(&x, &mut y, &mut t);
        let t0 = Instant::now();
        for _ in 0..iters_cpu { op.apply_schur_batch_f32(black_box(&x), &mut y, &mut t); black_box(&y); }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters_cpu as f64;
        let ms_per_rhs = ms / r_cnt as f64;
        let gf = (flops_per_rhs * r_cnt as f64) / (ms * 1e6);
        println!("  {cpu} f32 mRHS R={:<2} : {:7.3} ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s ({:.2}x vs R=1)", r_cnt, ms, ms_per_rhs, gf, cpu_r1_ms / ms_per_rhs);
    }

    // GPU benchmarks (CUDA event time of the Schur kernels, excluding transfers)
    if let Some(gpu) = gpu {
        let ctx = unsafe { gpu.make_ctx(&op) }; // SAFETY: the library is loaded, and create copies the arrays of op before it returns.

        let hx1 = vec![0.5f32; h * 24];
        let mut gpu_r1_ms = 0.0;
        assert_eq!(unsafe { (gpu.bench)(ctx, 1, 2, iters_gpu as c_int, hx1.as_ptr(), std::ptr::null_mut(), &mut gpu_r1_ms) }, 0); // SAFETY: ctx is alive, the input holds all its columns, and the library skips a null output.
        let gpu_r1_gf = flops_per_rhs / (gpu_r1_ms * 1e6);
        // Ideal minimum bytes for R=1 fused Schur (48 gauge + 72 clover + 48 spinor per full site = 168 floats * 4 B * V)
        let bw_r1 = (lat.vol as f64 * (48.0 + 72.0 + 48.0) * 4.0) / (gpu_r1_ms * 1e6);
        println!("  GPU      f32 Fair R=1  : {:7.3} device ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s (~{:.0} GB/s est. minimum, 1.00x)", gpu_r1_ms, gpu_r1_ms, gpu_r1_gf, bw_r1);

        for &(mode, label, bytes_sp) in &[(0, "f32 ", 4.0), (1, "fp16", 2.0)] {
            for &r_cnt in &[8usize, 16, 32] {
                let hx = vec![0.5f32; h * 24 * r_cnt];
                let mut ms = 0.0;
                assert_eq!(unsafe { (gpu.bench)(ctx, r_cnt as c_int, mode, iters_gpu as c_int, hx.as_ptr(), std::ptr::null_mut(), &mut ms) }, 0); // SAFETY: ctx is alive, the input holds all its columns, and the library skips a null output.
                let ms_per_rhs = ms / r_cnt as f64;
                let gf = (flops_per_rhs * r_cnt as f64) / (ms * 1e6);
                let bytes_min = lat.vol as f64 * ((48.0 * bytes_sp) + (72.0 * 4.0) + (48.0 * r_cnt as f64 * bytes_sp) + if mode == 1 { 2.0 * r_cnt as f64 * 4.0 } else { 0.0 });
                let bw = bytes_min / (ms * 1e6);
                println!("  GPU      {label} mRHS R={:<2}: {:7.3} device ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s (~{:.0} GB/s est. minimum, {:.2}x vs R=1)", r_cnt, ms, ms_per_rhs, gf, bw, gpu_r1_ms / ms_per_rhs);
            }
        }
        unsafe { (gpu.destroy)(ctx) }; // SAFETY: ctx came from create and is not used again.
    }
}

/// Threads the CPU kernels may use: same source as the library pool, so it honours CPU affinity and cgroup limits.
fn cpu_threads() -> usize { std::thread::available_parallelism().map_or(1, |n| n.get()) }

fn print_provenance() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let node = var("SLURMD_NODENAME").or_else(|| std::fs::read_to_string("/proc/sys/kernel/hostname").ok());
    println!("[PROVENANCE] node={} | CPU threads available={}", node.as_deref().map_or("n/a", str::trim), cpu_threads());
    let keys = ["SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES"];
    let alloc: Vec<String> = keys.iter().filter_map(|k| var(k).map(|v| format!("{k}={v}"))).collect();
    println!("[PROVENANCE] allocation: {}", if alloc.is_empty() { "n/a".into() } else { alloc.join(" ") });
    println!("[PROVENANCE] inputs: generated in-process (gauge fields, sources, distillation vectors), not production configurations");
}

fn read_vm_hwm_mib() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()) {
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn bench_distill(dims: [usize; 4], n_ev: usize, m0: f64, run_cpu: bool, gpu: Option<&GpuLib>) {
    use bismuth::dirac::distill::{build_perambulator_slice, perambulator_g5_error, stream_columns, DistillationBasis};
    let lat = Lattice::new(dims);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 8, 0xd157);
    let op = DiracOp::new(&gf, m0, 1.769);
    let basis = DistillationBasis::random_orthonormal(&lat, n_ev, 0xba515);
    let total_rhs = 4 * n_ev;
    println!("\n=== END-TO-END DISTILLATION PERAMBULATOR {:?} n_ev={n_ev} ({total_rhs} RHS/slice) m0={m0:+.2} ===", dims);

    let (tau_cpu, cpu_ms) = if run_cpu {
        let t0 = Instant::now();
        let tau = build_perambulator_slice(&op, &basis, 0, 16, |bs| {
            let (xs, st) = solve_mrhs_bicgstab(&op, bs, 1e-10, 600);
            assert!(st.converged);
            xs
        });
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("  CPU {}t mRHS-16 + ZGEMM proj : {:8.1} ms total ({:6.2} ms/RHS) | VmHWM={:.1} MiB", cpu_threads(), ms, ms / total_rhs as f64, read_vm_hwm_mib());
        (Some(tau), Some(ms))
    } else { (None, None) };

    if let Some(gpu) = gpu {
        let ctx = unsafe { gpu.make_ctx(&op) }; // SAFETY: the library is loaded, and create copies the arrays of op before it returns.
        if let Some(distill_fn) = gpu.distill_slice {
            let v_all: Vec<f64> = basis.vecs.iter().flat_map(|s| s.iter().flat_map(|z| [z[0], z[1]])).collect();
            let dim = 4 * n_ev;
            let mut h_tau0 = vec![0.0f64; dims[0] * dim * dim * 2];
            let mut h_tau1 = vec![0.0f64; dims[0] * dim * dim * 2];
            let (mut mres0, mut ms0, mut mres1, mut ms1) = (0.0, 0.0, 0.0, 0.0);
            // Slice 0 (includes one-time cuBLAS + workspace init) and slice 1 (warm steady-state!)
            let rc0 = unsafe { distill_fn(ctx, 0, n_ev as c_int, 16, 4, 1e-10, 600, v_all.as_ptr(), h_tau0.as_mut_ptr(), &mut mres0, &mut ms0) }; // SAFETY: ctx is alive; v_all holds the vectors of every slice, the output lt * dim * dim complex numbers.
            assert_eq!(rc0, 0, "dirac_gpu_distill_slice(0) failed: rc={rc0} res={mres0:.2e}");
            let rc1 = unsafe { distill_fn(ctx, 1, n_ev as c_int, 16, 4, 1e-10, 600, v_all.as_ptr(), h_tau1.as_mut_ptr(), &mut mres1, &mut ms1) }; // SAFETY: ctx is alive; v_all holds the vectors of every slice, the output lt * dim * dim complex numbers.
            assert_eq!(rc1, 0, "dirac_gpu_distill_slice(1) failed: rc={rc1} res={mres1:.2e}");
            let slice_c64 = |buf: &[f64], t: usize| -> Vec<[f64; 2]> {
                let off = t * dim * dim * 2;
                (0..dim * dim).map(|i| [buf[off + 2*i], buf[off + 2*i + 1]]).collect()
            };
            let g5_err = perambulator_g5_error(&slice_c64(&h_tau0, 1), &slice_c64(&h_tau1, 0), n_ev);
            let speedup = |ms: f64| cpu_ms.map_or("n/a".to_string(), |c| format!("{:.1}x", c / ms));
            println!("  GPU Poly8 Distill (cold): {:7.1} ms call elapsed ({:5.2} ms/RHS, vs CPU: {}) | res={mres0:.2e}", ms0, ms0 / total_rhs as f64, speedup(ms0));
            println!("  GPU Poly8 Distill (warm): {:7.1} ms call elapsed ({:5.2} ms/RHS, vs CPU: {}) | g5_err={g5_err:.2e} | res={mres1:.2e} | VmHWM={:.1} MiB",
                     ms1, ms1 / total_rhs as f64, speedup(ms1), read_vm_hwm_mib());
            // Against the CPU: every column if it computed the slice, else one column, solved here after the timings.
            let one;
            let (want, columns) = match &tau_cpu {
                Some(tau) => (tau, dim),
                None => {
                    let Ok(tau) = stream_columns(&op, n_ev, |t| &basis.vecs[t], 0, 0..1, 1, false, |bs| {
                        let (xs, st) = solve_mrhs_bicgstab(&op, bs, 1e-10, 4000);
                        assert!(st.converged, "CPU check column did not converge");
                        Ok::<_, std::convert::Infallible>(xs)
                    });
                    one = tau;
                    (&one, 1)
                }
            };
            let (far, size) = (0..dims[0]).fold((0.0f64, 0.0f64), |(far, size), t| {
                let (d, s) = column_difference(&slice_c64(&h_tau0, t)[..dim * columns], &want[t]);
                (if far.is_nan() || d <= far { far } else { d }, size.max(s))
            });
            println!("  GPU against CPU        : cpu_vs_gpu={far:.2e} over {columns} columns, entries up to {size:.2e}");
            assert!(mres0 <= 1e-10 && mres1 <= 1e-10, "GPU distill residual {mres0:.2e}, {mres1:.2e}");
            assert!(g5_err <= 1e-6, "GPU perambulators break gamma5 symmetry by {g5_err:.2e}");
            // Both are solved to 1e-10; the margin is for the conditioning of light quarks.
            assert!(far <= 1e-6 * size, "GPU perambulator differs from the CPU's by {far:.2e}");
        } else { println!("  GPU Distill: n/a (library lacks optional symbol dirac_gpu_distill_slice)"); }
        if let Some(rel) = gpu.release_ws { unsafe { rel(ctx) }; } // SAFETY: ctx is alive; it only gives its work arrays back.
        unsafe { (gpu.destroy)(ctx) }; // SAFETY: ctx came from create and is not used again.
    }
}

fn bench_stream_em1(m0: f64, regime: &str, tol: f64, gpu: &GpuLib) {
    let alloc_pin = gpu.alloc_pin.expect("--stream-em1 needs missing symbol dirac_gpu_alloc_pinned");
    let free_pin = gpu.free_pin.expect("--stream-em1 needs missing symbol dirac_gpu_free_pinned");
    let stream_fn = gpu.solve_stream.expect("--stream-em1 needs missing symbol dirac_gpu_solve_stream_f64");
    let dims = [48, 24, 24, 24];
    let lat = Lattice::new(dims);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, m0, 1.769);
    let (h, r_cnt, nb) = (lat.half, 16usize, 4usize);
    let nf = h * 24 * r_cnt;
    let mut rng = Rng(0x9999);
    let mut h_bs = Vec::with_capacity(nb);
    let mut h_xs = Vec::with_capacity(nb);
    for _ in 0..nb {
        let pb = unsafe { alloc_pin(2 * nf * 8) } as *mut f64; // SAFETY: takes any size; null is checked below.
        let px = unsafe { alloc_pin(2 * nf * 8) } as *mut f64; // SAFETY: takes any size; null is checked below.
        assert!(!pb.is_null() && !px.is_null());
        let sb = unsafe { core::slice::from_raw_parts_mut(pb, 2 * nf) }; // SAFETY: pinned just above for 2 * nf numbers, and nothing else uses them yet.
        for v in sb.iter_mut() { *v = rng.sym(); }
        h_bs.push(pb as *const f64); h_xs.push(px);
    }
    let ctx = unsafe { gpu.make_ctx(&op) }; // SAFETY: the library is loaded, and create copies the arrays of op before it returns.
    let (mut mres, mut tot_ms) = (0.0, 0.0);
    // Warmup 1 batch so persistent workspace is allocated, then time 4-batch (64 RHS) overlapped stream!
    assert_eq!(unsafe { stream_fn(ctx, 1, r_cnt as c_int, 4, tol, 1500, h_bs.as_ptr(), h_xs.as_ptr(), &mut mres, &mut tot_ms) }, 0); // SAFETY: ctx is alive; every pointer covers 2 * nf pinned numbers, one per batch.
    let rc = unsafe { stream_fn(ctx, nb as c_int, r_cnt as c_int, 4, tol, 1500, h_bs.as_ptr(), h_xs.as_ptr(), &mut mres, &mut tot_ms) }; // SAFETY: ctx is alive; every pointer covers 2 * nf pinned numbers, one per batch.
    assert_eq!(rc, 0, "Em1 stream failed: rc={rc} mres={mres:.2e}");
    let ms_rhs = tot_ms / (nb * r_cnt) as f64;
    println!("[EM1 STREAM {regime}] GPU Poly8 tol={tol:.0e} 4x16=64 RHS: call elapsed={tot_ms:.1} ms ({ms_rhs:.2} ms/RHS) | max_true_f64_res={mres:.2e} | 38,400 RHS estimate={:.1} min (linear extrapolation, not measured)",
             ms_rhs * 38400.0 / 60000.0);
    assert!(mres <= tol, "Em1 stream residual {mres:.2e} > {tol:.0e}");
    for (&pb, &px) in h_bs.iter().zip(&h_xs) {
        // SAFETY: each pinned buffer holds 2 * nf numbers, even half then odd half, and the call that wrote them returned.
        let (b, x) = unsafe { (core::slice::from_raw_parts(pb, 2 * nf), core::slice::from_raw_parts(px.cast_const(), 2 * nf)) };
        for r in 0..r_cnt {
            let field = |v: &[f64]| full_field(&v[..nf], &v[nf..], r_cnt, r);
            check_solution("Em1 stream", &op, &field(black_box(x)), &field(b), tol);
        }
    }
    if let Some(rel) = gpu.release_ws { unsafe { rel(ctx) }; } // SAFETY: ctx is alive; it only gives its work arrays back.
    unsafe { (gpu.destroy)(ctx) }; // SAFETY: ctx came from create and is not used again.
    for b in 0..nb { unsafe { free_pin(h_bs[b] as *mut c_void); free_pin(h_xs[b] as *mut c_void); } } // SAFETY: pinned above, and freed once after the last use.
}

fn main() {
    print_provenance();
    let gpu = GpuLib::load().inspect_err(|e| println!("[WARN] GPU benchmarks unavailable: {e}")).ok();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--stream-em1") {
        let g = gpu.as_ref().expect("usable libdirac_gpu.so required");
        let tol = if args.iter().any(|a| a == "--tol12") { 1e-12 } else { 1e-10 };
        let light = args.iter().any(|a| a == "--light");
        bench_stream_em1(if light { -0.33 } else { 0.15 }, if light { "LIGHT" } else { "CHARM" }, tol, g);
        return;
    }
    if args.iter().any(|a| a == "--em1-light") {
        let tol = if args.iter().any(|a| a == "--tol12") { 1e-12 } else { 1e-10 };
        bench_solvers([48, 24, 24, 24], -0.33, "LIGHT Em1 48x24^3", tol, false, gpu.as_ref());
        return;
    }
    if args.iter().any(|a| a == "--distill-em1") {
        let light = args.iter().any(|a| a == "--light");
        bench_distill([48, 24, 24, 24], 16, if light { -0.33 } else { 0.15 }, false, gpu.as_ref());
        return;
    }
    if args.iter().any(|a| a == "--distill") {
        bench_distill([16, 8, 8, 8], 16, 0.15, true, gpu.as_ref());
        bench_distill([32, 16, 16, 16], 16, 0.15, true, gpu.as_ref());
        return;
    }
    if args.iter().any(|a| a == "--fast") {
        // The three cases of the race of 20 December 2026 with the policies of its GPU solver, but on generated fields.
        let cases = || [("CHARM", 0.15, Policy { a: 1.9, cap: 6, rate: 1.0 }), ("EM1", -0.23, Policy { a: 2.3, cap: 20, rate: 0.32 }), ("LIGHT", -0.33, Policy { a: 2.625, cap: 40, rate: 0.14 })];
        let has = |flag: &str| args.iter().any(|a| a == flag);
        let sizes: &[_] = if has("--em1") { &[([48, 24, 24, 24], 3)] } else { &[([16, 8, 8, 8], 9), ([32, 16, 16, 16], 3)] };
        for &(dims, rounds) in sizes {
            for case in cases() {
                let named = ["CHARM", "EM1", "LIGHT"].iter().any(|c| has(c));
                if !named || has(case.0) { bench_fast(dims, case, 1e-10, rounds, !has("--gpu"), if has("--cpu") { None } else { gpu.as_ref() }); }
            }
        }
        return;
    }
    if args.iter().any(|a| a == "--solvers") {
        let tol = if args.iter().any(|a| a == "--tol10") { 1e-10 } else { 1e-12 };
        bench_solvers([16, 8, 8, 8], 0.15, "CHARM 16x8^3", tol, false, gpu.as_ref());
        bench_solvers([16, 8, 8, 8], -0.33, "LIGHT 16x8^3", tol, false, gpu.as_ref());
        bench_solvers([32, 16, 16, 16], 0.15, "CHARM 32x16^3", tol, false, gpu.as_ref());
        bench_solvers([32, 16, 16, 16], -0.33, "LIGHT 32x16^3", tol, false, gpu.as_ref());
        bench_solvers([48, 24, 24, 24], 0.15, "CHARM Em1 48x24^3", tol, false, gpu.as_ref());
        println!("Peak process RSS (VmHWM): {:.1} MiB", read_vm_hwm_mib());
        return;
    }
    if let Some(ref g) = gpu { verify_gpu_vs_cpu(g); }
    bench_lattice([16, 8, 8, 8], 10, 40, gpu.as_ref());
    bench_lattice([32, 16, 16, 16], 4, 20, gpu.as_ref());
    bench_lattice([48, 24, 24, 24], 2, 10, gpu.as_ref());
}
