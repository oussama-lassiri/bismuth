extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::DiracOp, gauge::Rng, solver::solve_single_bicgstab};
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
    type MgSetup = extern "C" fn(*mut c_void, i32, u64, *mut f64) -> *mut c_void;
    type MgVc = extern "C" fn(*mut c_void, i32, i32, i32, *const f32, *mut f32, *mut f64) -> i32;
    let h = unsafe { dlopen(b"./target/release/libdirac_gpu.so\0".as_ptr() as *const i8, 2) };
    let create: Create = load(h, b"dirac_gpu_create\0");
    let mg_setup: MgSetup = load(h, b"dirac_gpu_mg_setup\0");
    let mg_vc: MgVc = load(h, b"dirac_gpu_mg_apply_vcycle_test\0");

    let dims = [16, 8, 8, 8];
    let gf = GaugeField::thermalized(Lattice::new(dims), 5.7, 8, 0xCAFE_BABEu64);
    for &m0 in &[-0.33, -0.52, -0.57] {
        let op = DiracOp::new(&gf, m0, 1.2);
        let hv = op.lat.half;
        let fwd_i: Vec<i32> = op.lat.fwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
        let bwd_i: Vec<i32> = op.lat.bwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
        let ctx = create(dims[0] as i32, dims[1] as i32, dims[2] as i32, dims[3] as i32,
                         op.links12_f32.as_ptr() as *const f32, op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
                         op.links12_f64.as_ptr() as *const f64, op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
                         fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
        let mut setup_ms = 0.0;
        let mg = mg_setup(ctx, 80, 42, &mut setup_ms);

        let mut rng = Rng(777);
        let mut b = vec![[[[0.0;2];3];4]; hv * 2];
        for s in 0..hv*2 { for sp in 0..4 { for c in 0..3 { b[s][sp][c] = [rng.sym(), rng.sym()]; }}}
        let (x1, st) = solve_single_bicgstab(&op, &b, 1e-8, 800);
        let (x2, _) = solve_single_bicgstab(&op, &x1, 1e-8, 800);
        let mut r_low = vec![[[[0.0;2];3];4]; hv];
        let mut t1 = vec![[[[0.0;2];3];4]; hv];
        let mut t2 = vec![[[[0.0;2];3];4]; hv];
        op.apply_schur_ee(&x2[..hv], &mut r_low, &mut t1, &mut t2);
        let rnorm = r_low.iter().flat_map(|s| s.iter().flat_map(|sp| sp.iter().map(|c| c[0]*c[0]+c[1]*c[1]))).sum::<f64>().sqrt();
        let enorm = x2[..hv].iter().flat_map(|s| s.iter().flat_map(|sp| sp.iter().map(|c| c[0]*c[0]+c[1]*c[1]))).sum::<f64>().sqrt();
        let mut re = vec![0.0f32; hv * 24];
        let mut ze = vec![0.0f32; hv * 24];
        for s in 0..hv { for sp in 0..4 { for c in 0..3 { let q=(sp*3+c)*2; re[s*24+q]=(r_low[s][sp][c][0]/rnorm) as f32; re[s*24+q+1]=(r_low[s][sp][c][1]/rnorm) as f32; }}}
        println!("=== m0={} (BiCG iters={}, ||e||/||r||={:.2}) ===", m0, st.inner_matvecs, enorm/rnorm);
        for &(ci, sd) in &[(48, 0), (0, 4), (48, 4), (24, 4)] {
            let mut ms = 0.0;
            mg_vc(mg, 1, ci, sd, re.as_ptr(), ze.as_mut_ptr(), &mut ms);
            let mut z = vec![[[[0.0;2];3];4]; hv];
            let mut sz = vec![[[[0.0;2];3];4]; hv];
            let mut zn2 = 0.0; let mut err_x = 0.0;
            for s in 0..hv { for sp in 0..4 { for c in 0..3 {
                let q=(sp*3+c)*2; z[s][sp][c]=[ze[s*24+q] as f64, ze[s*24+q+1] as f64];
                zn2 += z[s][sp][c][0]*z[s][sp][c][0] + z[s][sp][c][1]*z[s][sp][c][1];
                let exr = x2[s][sp][c][0]/rnorm - z[s][sp][c][0];
                let exi = x2[s][sp][c][1]/rnorm - z[s][sp][c][1];
                err_x += exr*exr + exi*exi;
            }}}
            op.apply_schur_ee(&z, &mut sz, &mut t1, &mut t2);
            let mut r2 = 0.0;
            for s in 0..hv { for sp in 0..4 { for c in 0..3 {
                let dr = r_low[s][sp][c][0]/rnorm - sz[s][sp][c][0];
                let di = r_low[s][sp][c][1]/rnorm - sz[s][sp][c][1];
                r2 += dr*dr + di*di;
            }}}
            println!("  ci={:2} sd={} | ||z||={:.3} (true={:.3}) | ||e-z||/||e||={:.4} | ||r-Sz||/||r||={:.4}",
                     ci, sd, zn2.sqrt(), enorm/rnorm, err_x.sqrt()/(enorm/rnorm), r2.sqrt());
        }
    }
}
