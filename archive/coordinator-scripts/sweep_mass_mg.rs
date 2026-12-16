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
fn main() {
    type Create = extern "C" fn(i32,i32,i32,i32, *const f32, *const c_void, *const c_void, *const f64, *const c_void, *const c_void, *const i32, *const i32, *const u8) -> *mut c_void;
    type Destroy = extern "C" fn(*mut c_void);
    type Solve = extern "C" fn(*mut c_void, i32, i32, f64, i32, *const f64, *mut f64, *mut i32, *mut i32, *mut f64, *mut f64) -> i32;
    type MgSetup = extern "C" fn(*mut c_void, i32, u64, *mut f64) -> *mut c_void;
    type MgDestroy = extern "C" fn(*mut c_void);
    type MgSolve = extern "C" fn(*mut c_void, i32, i32, i32, f64, i32, *const f64, *mut f64, *mut i32, *mut i32, *mut f64, *mut f64) -> i32;
    let h = unsafe { dlopen(b"./target/release/libdirac_gpu.so\0".as_ptr() as *const i8, 2) };
    let create: Create = load(h, b"dirac_gpu_create\0");
    let destroy: Destroy = load(h, b"dirac_gpu_destroy\0");
    let solve: Solve = load(h, b"dirac_gpu_solve_schur_f64\0");
    let mg_setup: MgSetup = load(h, b"dirac_gpu_mg_setup\0");
    let mg_destroy: MgDestroy = load(h, b"dirac_gpu_mg_destroy\0");
    let mg_solve: MgSolve = load(h, b"dirac_gpu_mg_solve_schur_f64\0");

    let dims = [32, 16, 16, 16];
    let gf = GaugeField::thermalized(Lattice::new(dims), 5.8, 12, 0x5017);
    let hv = gf.lat.half;
    let fwd_i: Vec<i32> = gf.lat.fwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let bwd_i: Vec<i32> = gf.lat.bwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let mut rng = Rng(0x9999);
    let r = 16usize;
    let bt: Vec<f64> = (0..hv*24*r).map(|_| rng.sym()).collect();
    let mut xe = vec![0.0f64; hv*24*r];

    for &m0 in &[-0.33, -0.37, -0.40, -0.42] {
        let op = DiracOp::new(&gf, m0, 1.769);
        let ctx = create(dims[0] as i32, dims[1] as i32, dims[2] as i32, dims[3] as i32,
                         op.links12_f32.as_ptr() as *const f32, op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
                         op.links12_f64.as_ptr() as *const f64, op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
                         fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
        let (mut mv, mut rst, mut ms, mut mres) = (0, 0, 0.0, 0.0);
        let rc_r1 = solve(ctx, 1, 2, 1e-10, 2000, bt.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut ms, &mut mres);
        let r1_ms = ms; let r1_mv = mv;
        let rc_p8 = solve(ctx, r as i32, 4, 1e-10, 2000, bt.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut ms, &mut mres);
        let p8_ms = ms / r as f64; let p8_mv = mv;
        let mut setup_ms = 0.0;
        let mg = mg_setup(ctx, 32, 42, &mut setup_ms);
        let rc_mg = mg_solve(mg, r as i32, 8, 4, 1e-10, 300, bt.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut ms, &mut mres);
        let mg_ms = ms / r as f64; let mg_it = mv;
        println!("32x16^3 m0={:+.2} | GPU R=1: {:7.1}ms (mv={:4},rc={}) | Poly8: {:6.2}ms/RHS (mv={:3},rc={}) | MG(8,4): {:6.2}ms/RHS (+setup/800={:.2}, it={:3},rc={}) | MG vs Poly8={:.2}x, vs R=1={:.2}x",
                 m0, r1_ms, r1_mv, rc_r1, p8_ms, p8_mv, rc_p8, mg_ms, mg_ms+setup_ms/800.0, mg_it, rc_mg, p8_ms/(mg_ms+setup_ms/800.0), r1_ms/(mg_ms+setup_ms/800.0));
        mg_destroy(mg); destroy(ctx);
    }
}
