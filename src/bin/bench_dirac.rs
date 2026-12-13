//! Bismuth 4D Wilson-Clover mRHS Operator & Solver Benchmark (24-core AVX2 CPU + RTX 5080 CUDA).
//! Measures honest apples-to-apples throughput vs fair optimized R=1 baselines & hardware rooflines.

use bismuth::dirac::clover::CloverF32;
use bismuth::dirac::gauge::Rng;
use bismuth::dirac::mrhs::MrhsHalf;
use bismuth::dirac::op::DiracOp;
use bismuth::dirac::{GaugeField, Lattice};
use std::ffi::{c_char, c_int, c_void, CString};
use std::time::Instant;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type FnCreate = unsafe extern "C" fn(c_int, c_int, c_int, c_int, *const f32, *const CloverF32, *const CloverF32, *const c_int, *const c_int, *const u8) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnBench = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *const f32, *mut f32, *mut f64) -> c_int;

struct GpuLib { create: FnCreate, destroy: FnDestroy, bench: FnBench }

impl GpuLib {
    fn load() -> Option<Self> {
        let p = CString::new("target/release/libdirac_gpu.so").ok()?;
        // SAFETY: loading our compiled local shared library via RTLD_NOW.
        let h = unsafe { dlopen(p.as_ptr(), 2) };
        if h.is_null() { return None; }
        let sym = |n: &str| {
            let s = CString::new(n).unwrap();
            // SAFETY: valid handle and NUL-terminated symbol name.
            unsafe { dlsym(h, s.as_ptr()) }
        };
        let (c, d, b) = (sym("dirac_gpu_create"), sym("dirac_gpu_destroy"), sym("dirac_gpu_bench_schur"));
        if c.is_null() || d.is_null() || b.is_null() { return None; }
        // SAFETY: function signatures match extern "C" definitions in gpu/dirac_gpu.cu.
        Some(unsafe { Self { create: core::mem::transmute(c), destroy: core::mem::transmute(d), bench: core::mem::transmute(b) } })
    }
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

    let fwd_i: Vec<c_int> = lat.fwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
    let bwd_i: Vec<c_int> = lat.bwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
    let links_flat: Vec<f32> = op.links12_f32.iter().flat_map(|a| a.iter().copied()).collect();
    // SAFETY: pointers valid for duration of dirac_gpu_create.
    let ctx = unsafe { (gpu.create)(4, 4, 4, 4, links_flat.as_ptr(), op.clover_f32.as_ptr(), op.clover_inv_f32.as_ptr(), fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr()) };
    assert!(!ctx.is_null(), "dirac_gpu_create failed");

    // 1. Verify R=16 FP32 and Scaled-FP16
    let mut hx = vec![0.0f32; h * 24 * 16];
    for s in 0..h { for sp in 0..4 { for c in 0..3 { let k = (sp*3+c)*2; for r in 0..16 {
        hx[(s*24 + k)*16 + r] = xs[r][s][sp][c][0] as f32;
        hx[(s*24 + k + 1)*16 + r] = xs[r][s][sp][c][1] as f32;
    }}}}
    for (name, mode, tol) in [("GPU FP32 R=16", 0, 2e-6), ("GPU Scaled-FP16 R=16", 1, 2e-3)] {
        let mut hy = vec![0.0f32; h * 24 * 16];
        let mut ms = 0.0;
        let rc = unsafe { (gpu.bench)(ctx, 16, mode, 1, hx.as_ptr(), hy.as_mut_ptr(), &mut ms) };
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
    let rc = unsafe { (gpu.bench)(ctx, 1, 2, 1, x1.as_ptr(), y1.as_mut_ptr(), &mut ms) };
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
    unsafe { (gpu.destroy)(ctx) };
}

fn bench_lattice(dims: [usize; 4], iters_cpu: usize, iters_gpu: usize, gpu: Option<&GpuLib>) {
    let lat = Lattice::new(dims);
    let gf = GaugeField::thermalized(lat.clone(), 5.8, 2, 0x1337);
    let op = DiracOp::new(&gf, -0.2, 1.769);
    let h = lat.half;
    // Schur D_hat_ee = A_ee - D_eo A_oo^{-1} D_oe: 2 * 1320 (hops) + 2 * 552 (clovers) + 24 (sub) = 3,768 FLOPs per even site per RHS!
    let flops_per_rhs = h as f64 * 3768.0;
    println!("\n=== Lattice {:?} (V={}, half={}, Schur FLOPs/RHS={:.2} M) ===", dims, lat.vol, h, flops_per_rhs / 1e6);

    // CPU Fair R=1 fused f32
    let x1 = vec![[0.5f32; 24]; h];
    let (mut y1, mut t1) = (vec![[0.0f32; 24]; h], vec![[0.0f32; 24]; h]);
    op.apply_schur_single_f32(&x1, &mut y1, &mut t1);
    let t0 = Instant::now();
    for _ in 0..iters_cpu { op.apply_schur_single_f32(&x1, &mut y1, &mut t1); }
    let cpu_r1_ms = t0.elapsed().as_secs_f64() * 1e3 / iters_cpu as f64;
    let cpu_r1_gf = flops_per_rhs / (cpu_r1_ms * 1e6);
    println!("  CPU 24c f32 Fair R=1  : {:7.3} ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s (1.00x)", cpu_r1_ms, cpu_r1_ms, cpu_r1_gf);

    // CPU AVX2 mRHS f32 R = 8, 16, 32
    for &r_cnt in &[8usize, 16, 32] {
        let nb = r_cnt / 8;
        let x: Vec<_> = (0..nb).map(|_| { let mut m = MrhsHalf::<f32, 8>::zeros(h); m.data.fill(0.5); m }).collect();
        let mut y: Vec<_> = (0..nb).map(|_| MrhsHalf::<f32, 8>::zeros(h)).collect();
        let mut t: Vec<_> = (0..nb).map(|_| MrhsHalf::<f32, 8>::zeros(h)).collect();
        op.apply_schur_batch_f32(&x, &mut y, &mut t);
        let t0 = Instant::now();
        for _ in 0..iters_cpu { op.apply_schur_batch_f32(&x, &mut y, &mut t); }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters_cpu as f64;
        let ms_per_rhs = ms / r_cnt as f64;
        let gf = (flops_per_rhs * r_cnt as f64) / (ms * 1e6);
        println!("  CPU 24c f32 mRHS R={:<2} : {:7.3} ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s ({:.2}x vs R=1)", r_cnt, ms, ms_per_rhs, gf, cpu_r1_ms / ms_per_rhs);
    }

    // GPU RTX 5080 benchmarks
    if let Some(gpu) = gpu {
        let fwd_i: Vec<c_int> = lat.fwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
        let bwd_i: Vec<c_int> = lat.bwd.iter().flat_map(|a| a.iter().map(|&v| v as c_int)).collect();
        let links_flat: Vec<f32> = op.links12_f32.iter().flat_map(|a| a.iter().copied()).collect();
        let ctx = unsafe { (gpu.create)(dims[0] as c_int, dims[1] as c_int, dims[2] as c_int, dims[3] as c_int, links_flat.as_ptr(), op.clover_f32.as_ptr(), op.clover_inv_f32.as_ptr(), fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr()) };
        assert!(!ctx.is_null());

        let hx1 = vec![0.5f32; h * 24];
        let mut gpu_r1_ms = 0.0;
        assert_eq!(unsafe { (gpu.bench)(ctx, 1, 2, iters_gpu as c_int, hx1.as_ptr(), std::ptr::null_mut(), &mut gpu_r1_ms) }, 0);
        let gpu_r1_gf = flops_per_rhs / (gpu_r1_ms * 1e6);
        // Ideal minimum bytes for R=1 fused Schur (48 gauge + 72 clover + 48 spinor per full site = 168 floats * 4 B * V)
        let bw_r1 = (lat.vol as f64 * (48.0 + 72.0 + 48.0) * 4.0) / (gpu_r1_ms * 1e6);
        println!("  GPU 5080 f32 Fair R=1 : {:7.3} ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s (~{:.0} GB/s ideal, 1.00x)", gpu_r1_ms, gpu_r1_ms, gpu_r1_gf, bw_r1);

        for &(mode, label, bytes_sp) in &[(0, "f32 ", 4.0), (1, "fp16", 2.0)] {
            for &r_cnt in &[8usize, 16, 32] {
                let hx = vec![0.5f32; h * 24 * r_cnt];
                let mut ms = 0.0;
                assert_eq!(unsafe { (gpu.bench)(ctx, r_cnt as c_int, mode, iters_gpu as c_int, hx.as_ptr(), std::ptr::null_mut(), &mut ms) }, 0);
                let ms_per_rhs = ms / r_cnt as f64;
                let gf = (flops_per_rhs * r_cnt as f64) / (ms * 1e6);
                let bytes_min = lat.vol as f64 * ((48.0 * bytes_sp) + (72.0 * 4.0) + (48.0 * r_cnt as f64 * bytes_sp) + if mode == 1 { 2.0 * r_cnt as f64 * 4.0 } else { 0.0 });
                let bw = bytes_min / (ms * 1e6);
                println!("  GPU 5080 {label} mRHS R={:<2}: {:7.3} ms/op | {:7.3} ms/RHS | {:7.1} GFLOP/s (~{:.0} GB/s min, {:.2}x vs R=1)", r_cnt, ms, ms_per_rhs, gf, bw, gpu_r1_ms / ms_per_rhs);
            }
        }
        unsafe { (gpu.destroy)(ctx) };
    }
}

fn main() {
    let gpu = GpuLib::load();
    if let Some(ref g) = gpu { verify_gpu_vs_cpu(g); } else { println!("[WARN] libdirac_gpu.so not found"); }
    bench_lattice([16, 8, 8, 8], 10, 40, gpu.as_ref());
    bench_lattice([32, 16, 16, 16], 4, 20, gpu.as_ref());
    bench_lattice([48, 24, 24, 24], 2, 10, gpu.as_ref());
}
