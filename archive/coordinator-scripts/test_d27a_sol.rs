extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, BoundaryCond, op::DiracOp};
use std::ffi::{c_double, c_int, c_void, CString};

extern "C" {
    fn dlopen(p: *const i8, f: c_int) -> *mut c_void;
    fn dlsym(h: *mut c_void, s: *const i8) -> *mut c_void;
}

fn main() {
    let h = unsafe { dlopen(CString::new("target/release/libdirac_gpu.so").unwrap().as_ptr(), 2) };
    assert!(!h.is_null());
    let sym = |n: &str| unsafe { dlsym(h, CString::new(n).unwrap().as_ptr()) };
    let create: unsafe extern "C" fn(c_int,c_int,c_int,c_int,*const f32,*const f32,*const f32,*const f64,*const f64,*const f64,*const c_int,*const c_int,*const u8)->*mut c_void = unsafe { std::mem::transmute(sym("dirac_gpu_create")) };
    let destroy: unsafe extern "C" fn(*mut c_void) = unsafe { std::mem::transmute(sym("dirac_gpu_destroy")) };
    let solve_full: unsafe extern "C" fn(*mut c_void,c_int,c_int,c_double,c_int,*const f64,*const f64,*mut f64,*mut f64,*mut f64,*mut c_int,*mut c_int,*mut f64)->c_int = unsafe { std::mem::transmute(sym("dirac_gpu_solve_full_f64")) };
    let mg_setup: unsafe extern "C" fn(*mut c_void,c_int,u64,*mut f64)->*mut c_void = unsafe { std::mem::transmute(sym("dirac_gpu_mg_setup")) };
    let mg_destroy: unsafe extern "C" fn(*mut c_void) = unsafe { std::mem::transmute(sym("dirac_gpu_mg_destroy")) };
    let mg_g5: unsafe extern "C" fn(*mut c_void)->f64 = unsafe { std::mem::transmute(sym("dirac_gpu_mg_check_g5")) };
    let mg_vcycle: unsafe extern "C" fn(*mut c_void,c_int,c_int,c_int,*const f32,*mut f32,*mut f64)->c_int = unsafe { std::mem::transmute(sym("dirac_gpu_mg_apply_vcycle_test")) };
    let mg_solve: unsafe extern "C" fn(*mut c_void,c_int,c_int,c_int,c_double,c_int,*const f64,*mut f64,*mut c_int,*mut c_int,*mut f64,*mut f64)->c_int = unsafe { std::mem::transmute(sym("dirac_gpu_mg_solve_schur_f64")) };

    for bc in [BoundaryCond::AntiPeriodic, BoundaryCond::Open] {
        let lat = Lattice::new([8, 4, 4, 4]);
        let gf = GaugeField::thermalized(lat.clone(), 5.8, 4, 0x1234);
        let op = DiracOp::new_with_bc(&gf, 0.15, 1.769, bc);
        let fwd: Vec<c_int> = lat.fwd.iter().flat_map(|a| a.iter().map(|&x| x as c_int)).collect();
        let bwd: Vec<c_int> = lat.bwd.iter().flat_map(|a| a.iter().map(|&x| x as c_int)).collect();
        let l32: Vec<f32> = op.links12_f32.iter().flat_map(|a| a.iter().copied()).collect();
        let l64: Vec<f64> = op.links12_f64.iter().flat_map(|a| a.iter().copied()).collect();
        let ctx = unsafe { create(8, 4, 4, 4, l32.as_ptr(), op.clover_f32.as_ptr() as *const f32, op.clover_inv_f32.as_ptr() as *const f32,
            l64.as_ptr(), op.clover_f64.as_ptr() as *const f64, op.clover_inv_f64.as_ptr() as *const f64,
            fwd.as_ptr(), bwd.as_ptr(), op.t_wrap.as_ptr()) };
        assert!(!ctx.is_null());
        let hv = lat.half;
        // Put 1e-200 on an interior site (t=2 -> even site index hv/4) so it is active under both AntiPeriodic and Open BC!
        let s_idx = hv / 4;
        let mut be = vec![0.0f64; hv * 24]; let bo = vec![0.0f64; hv * 24];
        be[s_idx * 24] = 1e-200;
        let (mut xe, mut xo) = (vec![0.0f64; hv * 24], vec![0.0f64; hv * 24]);
        let mut mres = -1.0f64;
        let rc0 = unsafe { solve_full(ctx, 1, 0, 1e-10, 0, be.as_ptr(), bo.as_ptr(), xe.as_mut_ptr(), xo.as_mut_ptr(), &mut mres, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()) };
        assert!(rc0 == 1 && (mres - 1.0).abs() < 1e-12, "1e-200 max_iters=0 failed: rc={rc0} res={mres:e}");
        let rc1 = unsafe { solve_full(ctx, 1, 0, 1e-10, 200, be.as_ptr(), bo.as_ptr(), xe.as_mut_ptr(), xo.as_mut_ptr(), &mut mres, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()) };
        assert!(rc1 == 0 && mres <= 1e-10 && xe[s_idx * 24].abs() > 1e-205, "1e-200 solve failed: rc={rc1} res={mres:e} x={:e}", xe[s_idx * 24]);
        let mg = unsafe { mg_setup(ctx, 40, 0x99, std::ptr::null_mut()) };
        assert!(!mg.is_null());
        let g5 = unsafe { mg_g5(mg) };
        assert!(g5.is_finite() && g5 < 1e-2, "{bc:?} mg g5={g5:e}");
        let r1: Vec<f32> = (0..hv * 24).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut z1 = vec![0.0f32; hv * 24];
        let mut r16 = vec![0.0f32; hv * 24 * 16]; let mut z16 = vec![0.0f32; hv * 24 * 16];
        for i in 0..hv * 24 { r16[i * 16] = r1[i]; }
        assert_eq!(unsafe { mg_vcycle(mg, 1, 8, 2, r1.as_ptr(), z1.as_mut_ptr(), std::ptr::null_mut()) }, 0);
        assert_eq!(unsafe { mg_vcycle(mg, 16, 8, 2, r16.as_ptr(), z16.as_mut_ptr(), std::ptr::null_mut()) }, 0);
        let mut diff = 0.0f32;
        for i in 0..hv * 24 { diff = diff.max((z1[i] - z16[i * 16]).abs()); }
        assert!(diff < 1e-5, "{bc:?} MG R=1 vs R=16 diff={diff:e}");
        let rc_mg = unsafe { mg_solve(mg, 1, 8, 2, 1e-10, 100, be.as_ptr(), xe.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut mres) };
        assert!(rc_mg == 0 && mres <= 1e-10 && xe[s_idx * 24].abs() > 1e-205, "{bc:?} 1e-200 MG solve: rc={rc_mg} res={mres:e}");
        println!("SOL_CUDA_REPRO_PASS {bc:?}: g5={g5:.2e} R1_vs_R16={diff:.2e} 1e-200_full={rc0}/{rc1} 1e-200_mg={rc_mg}");
        unsafe { mg_destroy(mg); destroy(ctx); }
    }
}
