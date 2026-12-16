extern crate bismuth;
use bismuth::dirac::{GaugeField, Lattice, op::DiracOp, solver::solve_single_bicgstab};
use std::ffi::c_void;
extern "C" {
    fn dlopen(name: *const i8, flags: i32) -> *mut c_void;
    fn dlsym(h: *mut c_void, sym: *const i8) -> *mut c_void;
}
fn load<T>(h: *mut c_void, name: &[u8]) -> T {
    let p = unsafe { dlsym(h, name.as_ptr() as *const i8) };
    assert!(!p.is_null()); unsafe { std::mem::transmute_copy(&p) }
}
fn splitmix(seed: u64, i: u64) -> f64 {
    let mut z = seed.wrapping_add((i + 1).wrapping_mul(0x9E3779B97F4A7C15u64));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EBu64);
    z ^= z >> 31;
    (z >> 11) as f64 * 2.220446049250313e-16 - 1.0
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
    let mg = mg_setup(ctx, 80, 42, &mut setup_ms);

    // Reconstruct EXACT test vector 0's RHS b (seed=42, R=8, r=0)!
    let n = (hv * 24 * 8) as u64;
    let mut b = vec![[[[0.0;2];3];4]; hv * 2];
    for s in 0..hv { for sp in 0..4 { for c in 0..3 {
        let q = (sp*3 + c)*2;
        let ie0 = ((s*24 + q)*8 + 0) as u64;
        let ie1 = ((s*24 + q + 1)*8 + 0) as u64;
        b[s][sp][c] = [splitmix(42, ie0), splitmix(42, ie1)];
        b[hv + s][sp][c] = [splitmix(42, n + ie0), splitmix(42, n + ie1)];
    }}}
    // x_tv0 = D^{-1} b is EXACTLY in span(P)!
    let (x_tv0, _) = solve_single_bicgstab(&op, &b, 1e-10, 800);
    // Compute r_e = S (x_tv0)_e! Note: D (x_tv0) = b = (b_e, b_o) != (r_e, 0),
    // wait: if x = (x_e, -A_oo^{-1} D_oe x_e) then D x = (S x_e, 0)!
    // Wait: x_tv0 has (x_tv0)_o = A_oo^{-1}(b_o - D_oe x_e) != -A_oo^{-1} D_oe x_e!
    // So let's ALSO test with b_e = r_e, b_o = 0? No, first test r_e = S (x_tv0)_e directly!
    let mut r_e = vec![[[[0.0;2];3];4]; hv];
    let mut t1 = vec![[[[0.0;2];3];4]; hv];
    let mut t2 = vec![[[[0.0;2];3];4]; hv];
    op.apply_schur_ee(&x_tv0[..hv], &mut r_e, &mut t1, &mut t2);
    let mut re = vec![0.0f32; hv * 24];
    let mut ze = vec![0.0f32; hv * 24];
    for s in 0..hv { for sp in 0..4 { for c in 0..3 { let q=(sp*3+c)*2; re[s*24+q]=r_e[s][sp][c][0] as f32; re[s*24+q+1]=r_e[s][sp][c][1] as f32; }}}
    let mut ms = 0.0;
    mg_vc(mg, 1, 64, 0, re.as_ptr(), ze.as_mut_ptr(), &mut ms);
    let (mut en, mut err, mut zn) = (0.0, 0.0, 0.0);
    for s in 0..hv { for sp in 0..4 { for c in 0..3 {
        let q=(sp*3+c)*2;
        let xr = x_tv0[s][sp][c][0]; let xi = x_tv0[s][sp][c][1];
        let zr = ze[s*24+q] as f64; let zi = ze[s*24+q+1] as f64;
        en += xr*xr + xi*xi; zn += zr*zr + zi*zi;
        err += (xr-zr)*(xr-zr) + (xi-zi)*(xi-zi);
    }}}
    println!("LITMUS tv0 (ci=64, sd=0): ||x_tv0_e||={:.4} ||z||={:.4} ||x_e - z||/||x_e||={:.4}", en.sqrt(), zn.sqrt(), (err/en).sqrt());
}
