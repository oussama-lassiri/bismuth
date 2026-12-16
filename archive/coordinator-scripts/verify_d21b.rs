extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::DiracOp, gauge::Rng};
use std::ffi::{c_void, CStr};

extern "C" {
    fn dlopen(name: *const i8, flags: i32) -> *mut c_void;
    fn dlsym(h: *mut c_void, sym: *const i8) -> *mut c_void;
}

fn load<T>(h: *mut c_void, name: &[u8]) -> T {
    let p = unsafe { dlsym(h, name.as_ptr() as *const i8) };
    assert!(!p.is_null(), "missing {:?}", CStr::from_bytes_with_nul(name));
    unsafe { std::mem::transmute_copy(&p) }
}

fn test_lat(dims: [usize; 4], sweeps: usize, m0: f64, r_batch: usize, h: *mut c_void) {
    type Create = extern "C" fn(i32,i32,i32,i32, *const f32, *const c_void, *const c_void, *const f64, *const c_void, *const c_void, *const i32, *const i32, *const u8) -> *mut c_void;
    type Destroy = extern "C" fn(*mut c_void);
    type MgSetup = extern "C" fn(*mut c_void, i32, u64, *mut f64) -> *mut c_void;
    type MgDestroy = extern "C" fn(*mut c_void);
    type MgG5 = extern "C" fn(*mut c_void) -> f64;
    type MgVc = extern "C" fn(*mut c_void, i32, i32, i32, *const f32, *mut f32, *mut f64) -> i32;

    let create: Create = load(h, b"dirac_gpu_create\0");
    let destroy: Destroy = load(h, b"dirac_gpu_destroy\0");
    let mg_setup: MgSetup = load(h, b"dirac_gpu_mg_setup\0");
    let mg_destroy: MgDestroy = load(h, b"dirac_gpu_mg_destroy\0");
    let mg_g5: MgG5 = load(h, b"dirac_gpu_mg_check_g5\0");
    let mg_vc: MgVc = load(h, b"dirac_gpu_mg_apply_vcycle_test\0");

    let lat = Lattice::new(dims);
    let gf = GaugeField::thermalized(lat, 5.7, sweeps, 0xCAFE_BABEu64);
    let op = DiracOp::new(&gf, m0, 1.2);
    let hv = op.lat.half;
    let fwd_i: Vec<i32> = op.lat.fwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let bwd_i: Vec<i32> = op.lat.bwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let ctx = create(dims[0] as i32, dims[1] as i32, dims[2] as i32, dims[3] as i32,
                     op.links12_f32.as_ptr() as *const f32, op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
                     op.links12_f64.as_ptr() as *const f64, op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
                     fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
    assert!(!ctx.is_null());

    let mut setup_ms = 0.0;
    let mg = mg_setup(ctx, 24, 42, &mut setup_ms);
    assert!(!mg.is_null());
    let g5 = mg_g5(mg);

    let mut rng = Rng(12345);
    let mut re = vec![0.0f32; hv * 24 * r_batch];
    let mut ze = vec![0.0f32; hv * 24 * r_batch];
    for x in &mut re { *x = rng.sym() as f32; }

    for &(ci, sd) in &[(0, 4), (24, 0), (24, 4), (16, 4), (12, 4), (8, 4)] {
        let mut vc_ms = 0.0;
        let rc = mg_vc(mg, r_batch as i32, ci, sd, re.as_ptr(), ze.as_mut_ptr(), &mut vc_ms);
        assert_eq!(rc, 0, "vcycle failed rc={}", rc);
        let mut r0 = vec![[[[0.0;2];3];4]; hv];
        let mut z0 = vec![[[[0.0;2];3];4]; hv];
        let mut sz0 = vec![[[[0.0;2];3];4]; hv];
        let mut t1 = vec![[[[0.0;2];3];4]; hv];
        let mut t2 = vec![[[[0.0;2];3];4]; hv];
        for s in 0..hv { for sp in 0..4 { for c in 0..3 {
            let q = (sp * 3 + c) * 2;
            r0[s][sp][c] = [re[(s*24 + q)*r_batch] as f64, re[(s*24 + q + 1)*r_batch] as f64];
            z0[s][sp][c] = [ze[(s*24 + q)*r_batch] as f64, ze[(s*24 + q + 1)*r_batch] as f64];
        }}}
        op.apply_schur_ee(&z0, &mut sz0, &mut t1, &mut t2);
        let (mut num, mut den) = (0.0, 0.0);
        let mut re2 = vec![0.0f32; hv * 24 * r_batch];
        for s in 0..hv { for sp in 0..4 { for c in 0..3 {
            let dr = r0[s][sp][c][0] - sz0[s][sp][c][0];
            let di = r0[s][sp][c][1] - sz0[s][sp][c][1];
            num += dr*dr + di*di;
            den += r0[s][sp][c][0]*r0[s][sp][c][0] + r0[s][sp][c][1]*r0[s][sp][c][1];
            let q = (sp * 3 + c) * 2;
            re2[(s*24 + q)*r_batch] = dr as f32;
            re2[(s*24 + q + 1)*r_batch] = di as f32;
        }}}
        let mut vc_ms2 = 0.0;
        assert_eq!(mg_vc(mg, r_batch as i32, ci, sd, re2.as_ptr(), ze.as_mut_ptr(), &mut vc_ms2), 0);
        for s in 0..hv { for sp in 0..4 { for c in 0..3 {
            let q = (sp * 3 + c) * 2;
            z0[s][sp][c] = [ze[(s*24 + q)*r_batch] as f64, ze[(s*24 + q + 1)*r_batch] as f64];
        }}}
        op.apply_schur_ee(&z0, &mut sz0, &mut t1, &mut t2);
        let mut num2 = 0.0;
        for s in 0..hv { for sp in 0..4 { for c in 0..3 {
            let q = (sp * 3 + c) * 2;
            let dr = re2[(s*24 + q)*r_batch] as f64 - sz0[s][sp][c][0];
            let di = re2[(s*24 + q + 1)*r_batch] as f64 - sz0[s][sp][c][1];
            num2 += dr*dr + di*di;
        }}}
        println!("{:?} R={} setup={:.1}ms g5={:.2e} ci={:2} sd={} | vc={:.2}ms ({:.3}ms/RHS) | c1={:.4} c2={:.4}",
                 dims, r_batch, setup_ms, g5, ci, sd, vc_ms, vc_ms / r_batch as f64, (num/den).sqrt(), (num2/num).sqrt());
    }
    mg_destroy(mg);
    destroy(ctx);
}

fn main() {
    let h = unsafe { dlopen(b"./target/release/libdirac_gpu.so\0".as_ptr() as *const i8, 2) };
    assert!(!h.is_null(), "dlopen failed");
    test_lat([16, 8, 8, 8], 8, -0.33, 16, h);
    test_lat([32, 16, 16, 16], 4, -0.33, 16, h);
    test_lat([48, 24, 24, 24], 2, -0.33, 16, h);
}
