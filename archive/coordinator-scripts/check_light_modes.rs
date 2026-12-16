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
fn test_modes(dims: [usize; 4], h: *mut c_void) {
    type Create = extern "C" fn(i32,i32,i32,i32, *const f32, *const c_void, *const c_void, *const f64, *const c_void, *const c_void, *const i32, *const i32, *const u8) -> *mut c_void;
    type Destroy = extern "C" fn(*mut c_void);
    type Solve = extern "C" fn(*mut c_void, i32, i32, f64, i32, *const f64, *mut f64, *mut i32, *mut i32, *mut f64, *mut f64) -> i32;
    let create: Create = load(h, b"dirac_gpu_create\0");
    let destroy: Destroy = load(h, b"dirac_gpu_destroy\0");
    let solve: Solve = load(h, b"dirac_gpu_solve_schur_f64\0");

    let gf = GaugeField::thermalized(Lattice::new(dims), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, -0.33, 1.769);
    let hv = op.lat.half;
    let fwd_i: Vec<i32> = op.lat.fwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let bwd_i: Vec<i32> = op.lat.bwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let ctx = create(dims[0] as i32, dims[1] as i32, dims[2] as i32, dims[3] as i32,
                     op.links12_f32.as_ptr() as *const f32, op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
                     op.links12_f64.as_ptr() as *const f64, op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
                     fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
    let mut rng = Rng(0x9999);
    let nrhs = 16usize;
    let mut be = vec![0.0f64; hv * 24 * nrhs];
    let mut xe = vec![0.0f64; hv * 24 * nrhs];
    for x in &mut be { *x = rng.sym(); }
    println!("=== LIGHT {:?} m0=-0.33 c_sw=1.769 <P>={:.3} tol=1e-10 ===", dims, gf.avg_plaquette());
    // Warmup
    let (mut mv, mut rst, mut mres, mut gms) = (0i32, 0i32, 0.0f64, 0.0f64);
    solve(ctx, nrhs as i32, 4, 1e-10, 1500, be.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut mres, &mut gms);
    for &(mode, lbl) in &[(0, "FP32  "), (1, "FP16  "), (3, "Poly2 "), (4, "Poly8 ")] {
        let rc = solve(ctx, nrhs as i32, mode, 1e-10, 1500, be.as_ptr(), xe.as_mut_ptr(), &mut mv, &mut rst, &mut mres, &mut gms);
        println!("  mode {} ({lbl}): {:7.2} ms/RHS (tot={:7.1} ms) | mv={:<4} rst={:<2} res={:.2e} rc={}",
                 mode, gms / nrhs as f64, gms, mv, rst, mres, rc);
    }
    destroy(ctx);
}
fn main() {
    let h = unsafe { dlopen(b"./target/release/libdirac_gpu.so\0".as_ptr() as *const i8, 2) };
    test_modes([32, 16, 16, 16], h);
    test_modes([48, 24, 24, 24], h);
}
