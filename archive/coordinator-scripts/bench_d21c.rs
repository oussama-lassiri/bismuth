extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::DiracOp, gauge::Rng};
use std::ffi::c_void;
extern "C" {
    fn dlopen(name: *const i8, flags: i32) -> *mut c_void;
    fn dlsym(h: *mut c_void, sym: *const i8) -> *mut c_void;
}
fn load<T>(h: *mut c_void, name: &[u8]) -> T {
    let p = unsafe { dlsym(h, name.as_ptr() as *const i8) };
    assert!(!p.is_null()); unsafe { std::mem::transmute_copy(&p) }
}
fn test_lat(dims: [usize; 4], m0: f64, h: *mut c_void) {
    type Create = extern "C" fn(i32,i32,i32,i32, *const f32, *const c_void, *const c_void, *const f64, *const c_void, *const c_void, *const i32, *const i32, *const u8) -> *mut c_void;
    type Destroy = extern "C" fn(*mut c_void);
    type Solve = extern "C" fn(*mut c_void, i32, i32, f64, i32, *const f64, *mut f64, *mut i32, *mut i32, *mut f64, *mut f64) -> i32;
    type MgSetup = extern "C" fn(*mut c_void, i32, u64, *mut f64) -> *mut c_void;
    type MgDestroy = extern "C" fn(*mut c_void);
    type MgSolve = extern "C" fn(*mut c_void, i32, i32, i32, f64, i32, *const f64, *mut f64, *mut i32, *mut i32, *mut f64, *mut f64) -> i32;

    let create: Create = load(h, b"dirac_gpu_create\0");
    let destroy: Destroy = load(h, b"dirac_gpu_destroy\0");
    let solve: Solve = load(h, b"dirac_gpu_solve_schur_f64\0");
    let mg_setup: MgSetup = load(h, b"dirac_gpu_mg_setup\0");
    let mg_destroy: MgDestroy = load(h, b"dirac_gpu_mg_destroy\0");
    let mg_solve: MgSolve = load(h, b"dirac_gpu_mg_solve_schur_f64\0");

    let gf = GaugeField::thermalized(Lattice::new(dims), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, m0, 1.769);
    let hv = op.lat.half;
    let fwd_i: Vec<i32> = op.lat.fwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let bwd_i: Vec<i32> = op.lat.bwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let ctx = create(dims[0] as i32, dims[1] as i32, dims[2] as i32, dims[3] as i32,
                     op.links12_f32.as_ptr() as *const f32, op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
                     op.links12_f64.as_ptr() as *const f64, op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
                     fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
    let mut rng = Rng(0x9999);
    let r = 16usize;
    let mut bt = vec![0.0f64; hv * 24 * r];
    let mut xe = vec![0.0f64; hv * 24 * r];
    for x in &mut bt { *x = rng.sym(); }

    let mut setup_ms = 0.0;
    let mg = mg_setup(ctx, 24, 42, &mut setup_ms);
    assert!(!mg.is_null());
    println!("\n=== LIGHT {:?} m0={} <P>={:.3} R={} | MG setup={:.1}ms ({:.2}ms/RHS /800) ===",
             dims, m0, gf.avg_plaquette(), r, setup_ms, setup_ms / 800.0);

    for &tol in &[1e-10, 1e-12] {
        let (mut mv, mut rst, mut ms, mut mres) = (0, 0, 0.0, 0.0);
        // Warmup + timed Poly8
        solve(ctx, r as i32, 4, tol, 1500, bt.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut ms, &mut mres);
        let rc_p = solve(ctx, r as i32, 4, tol, 1500, bt.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut ms, &mut mres);
        let poly8_ms = ms / r as f64;
        println!("  tol={:.0e} Poly8     : {:7.2} ms/RHS | mv={:<4} rst={:<2} res={:.2e} rc={}", tol, poly8_ms, mv, rst, mres, rc_p);

        for &(ci, sd) in &[(8, 4), (12, 4), (8, 2), (6, 4)] {
            // Warmup once on first
            let rc_m = mg_solve(mg, r as i32, ci, sd, tol, 200, bt.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut ms, &mut mres);
            let mg_ms = ms / r as f64;
            let eff_ms = mg_ms + setup_ms / 800.0;
            // Independent CPU FP64 residual check on RHS 0
            let mut x0 = vec![[[[0.0;2];3];4]; hv];
            let mut b0 = vec![[[[0.0;2];3];4]; hv];
            let mut sx0 = vec![[[[0.0;2];3];4]; hv];
            let mut t1 = vec![[[[0.0;2];3];4]; hv];
            let mut t2 = vec![[[[0.0;2];3];4]; hv];
            for s in 0..hv { for sp in 0..4 { for c in 0..3 {
                let q = (sp*3+c)*2;
                x0[s][sp][c] = [xe[(s*24+q)*r], xe[(s*24+q+1)*r]];
                b0[s][sp][c] = [bt[(s*24+q)*r], bt[(s*24+q+1)*r]];
            }}}
            op.apply_schur_ee(&x0, &mut sx0, &mut t1, &mut t2);
            let (mut num, mut den) = (0.0, 0.0);
            for s in 0..hv { for sp in 0..4 { for c in 0..3 {
                num += (b0[s][sp][c][0]-sx0[s][sp][c][0]).powi(2) + (b0[s][sp][c][1]-sx0[s][sp][c][1]).powi(2);
                den += b0[s][sp][c][0].powi(2) + b0[s][sp][c][1].powi(2);
            }}}
            println!("  tol={:.0e} MG({:2},{}) : {:7.2} ms/RHS (+setup/800={:6.2}ms, {:.2}x vs Poly8) | it={:<3} rst={:<2} res={:.2e} cpu_chk={:.2e} rc={}",
                     tol, ci, sd, mg_ms, eff_ms, poly8_ms / eff_ms, mv, rst, mres, (num/den).sqrt(), rc_m);
        }
    }
    mg_destroy(mg); destroy(ctx);
}
fn main() {
    let h = unsafe { dlopen(b"./target/release/libdirac_gpu.so\0".as_ptr() as *const i8, 2) };
    test_lat([16, 8, 8, 8], -0.33, h);
    test_lat([32, 16, 16, 16], -0.33, h);
    test_lat([48, 24, 24, 24], -0.33, h);
}
