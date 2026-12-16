extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::DiracOp, gauge::Rng};
use std::ffi::{c_void, CStr};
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
    let op = DiracOp::new(&gf, -0.52, 1.2);
    let hv = op.lat.half;
    let fwd_i: Vec<i32> = op.lat.fwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let bwd_i: Vec<i32> = op.lat.bwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let ctx = create(dims[0] as i32, dims[1] as i32, dims[2] as i32, dims[3] as i32,
                     op.links12_f32.as_ptr() as *const f32, op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
                     op.links12_f64.as_ptr() as *const f64, op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
                     fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
    let mut setup_ms = 0.0;
    let mg = mg_setup(ctx, 40, 42, &mut setup_ms);

    // Create a SMOOTH residual by running 20 Poly4 smoother steps on random b
    let mut rng = Rng(999);
    let mut r = vec![[[[0.0;2];3];4]; hv];
    for s in 0..hv { for sp in 0..4 { for c in 0..3 { r[s][sp][c] = [rng.sym(), rng.sym()]; }}}
    let mut sz = vec![[[[0.0;2];3];4]; hv];
    let mut t1 = vec![[[[0.0;2];3];4]; hv];
    let mut t2 = vec![[[[0.0;2];3];4]; hv];
    let mut re = vec![0.0f32; hv * 24];
    let mut ze = vec![0.0f32; hv * 24];
    let mut ms = 0.0;
    for _ in 0..15 {
        for s in 0..hv { for sp in 0..4 { for c in 0..3 { let q=(sp*3+c)*2; re[s*24+q]=r[s][sp][c][0] as f32; re[s*24+q+1]=r[s][sp][c][1] as f32; }}}
        mg_vc(mg, 1, 0, 4, re.as_ptr(), ze.as_mut_ptr(), &mut ms);
        let mut z = vec![[[[0.0;2];3];4]; hv];
        for s in 0..hv { for sp in 0..4 { for c in 0..3 { let q=(sp*3+c)*2; z[s][sp][c]=[ze[s*24+q] as f64, ze[s*24+q+1] as f64]; }}}
        op.apply_schur_ee(&z, &mut sz, &mut t1, &mut t2);
        for s in 0..hv { for sp in 0..4 { for c in 0..3 { r[s][sp][c][0] -= sz[s][sp][c][0]; r[s][sp][c][1] -= sz[s][sp][c][1]; }}}
    }
    let rnorm = r.iter().flat_map(|s| s.iter().flat_map(|sp| sp.iter().map(|c| c[0]*c[0]+c[1]*c[1]))).sum::<f64>().sqrt();
    for s in 0..hv { for sp in 0..4 { for c in 0..3 { let q=(sp*3+c)*2; re[s*24+q]=(r[s][sp][c][0]/rnorm) as f32; re[s*24+q+1]=(r[s][sp][c][1]/rnorm) as f32; }}}
    // Now test coarse-only (ci=48, sd=0), smoother-only (ci=0, sd=4), and V-cycle (ci=48, sd=4) on this SMOOTH residual!
    for &(ci, sd) in &[(48, 0), (0, 4), (48, 4), (48, 2)] {
        mg_vc(mg, 1, ci, sd, re.as_ptr(), ze.as_mut_ptr(), &mut ms);
        let mut z = vec![[[[0.0;2];3];4]; hv];
        let mut zn2 = 0.0;
        for s in 0..hv { for sp in 0..4 { for c in 0..3 {
            let q=(sp*3+c)*2; z[s][sp][c]=[ze[s*24+q] as f64, ze[s*24+q+1] as f64];
            zn2 += z[s][sp][c][0]*z[s][sp][c][0] + z[s][sp][c][1]*z[s][sp][c][1];
        }}}
        op.apply_schur_ee(&z, &mut sz, &mut t1, &mut t2);
        let mut n2 = 0.0; let mut n2_plus = 0.0;
        for s in 0..hv { for sp in 0..4 { for c in 0..3 {
            let rr = r[s][sp][c][0]/rnorm; let ri = r[s][sp][c][1]/rnorm;
            let dr = rr - sz[s][sp][c][0]; let di = ri - sz[s][sp][c][1];
            let pr = rr + sz[s][sp][c][0]; let pi = ri + sz[s][sp][c][1];
            n2 += dr*dr + di*di; n2_plus += pr*pr + pi*pi;
        }}}
        println!("SMOOTH r: ci={:2} sd={} | ||z||={:.4} | ||r-Sz||={:.4} | ||r+Sz||={:.4}", ci, sd, zn2.sqrt(), n2.sqrt(), n2_plus.sqrt());
    }
}
