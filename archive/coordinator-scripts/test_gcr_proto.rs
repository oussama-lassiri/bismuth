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
fn cdot(a: &[f64], b: &[f64]) -> [f64; 2] {
    let (mut r, mut i) = (0.0, 0.0);
    for k in (0..a.len()).step_by(2) {
        r += a[k]*b[k] + a[k+1]*b[k+1];
        i += a[k]*b[k+1] - a[k+1]*b[k];
    }
    [r, i]
}
fn run_gcr(dims: [usize; 4], sweeps: usize, m0: f64, h: *mut c_void) {
    type Create = extern "C" fn(i32,i32,i32,i32, *const f32, *const c_void, *const c_void, *const f64, *const c_void, *const c_void, *const i32, *const i32, *const u8) -> *mut c_void;
    type Destroy = extern "C" fn(*mut c_void);
    type MgSetup = extern "C" fn(*mut c_void, i32, u64, *mut f64) -> *mut c_void;
    type MgDestroy = extern "C" fn(*mut c_void);
    type MgVc = extern "C" fn(*mut c_void, i32, i32, i32, *const f32, *mut f32, *mut f64) -> i32;
    let create: Create = load(h, b"dirac_gpu_create\0");
    let destroy: Destroy = load(h, b"dirac_gpu_destroy\0");
    let mg_setup: MgSetup = load(h, b"dirac_gpu_mg_setup\0");
    let mg_destroy: MgDestroy = load(h, b"dirac_gpu_mg_destroy\0");
    let mg_vc: MgVc = load(h, b"dirac_gpu_mg_apply_vcycle_test\0");

    let gf = GaugeField::thermalized(Lattice::new(dims), 5.8, 12, 0x5017);
    let op = DiracOp::new(&gf, m0, 1.769);
    let hv = op.lat.half;
    let nf = hv * 24;
    let fwd_i: Vec<i32> = op.lat.fwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let bwd_i: Vec<i32> = op.lat.bwd.iter().flat_map(|x| x.iter().map(|&v| v as i32)).collect();
    let ctx = create(dims[0] as i32, dims[1] as i32, dims[2] as i32, dims[3] as i32,
                     op.links12_f32.as_ptr() as *const f32, op.clover_f32.as_ptr() as *const c_void, op.clover_inv_f32.as_ptr() as *const c_void,
                     op.links12_f64.as_ptr() as *const f64, op.clover_f64.as_ptr() as *const c_void, op.clover_inv_f64.as_ptr() as *const c_void,
                     fwd_i.as_ptr(), bwd_i.as_ptr(), op.t_wrap.as_ptr());
    let mut setup_ms = 0.0;
    let mg = mg_setup(ctx, 60, 42, &mut setup_ms);
    let mut rng = Rng(1337);
    let b: Vec<f64> = (0..nf).map(|_| rng.sym()).collect();
    let bnorm = cdot(&b, &b)[0].sqrt();

    let apply_s = |x: &[f64], y: &mut [f64]| {
        let mut xs = vec![[[[0.0;2];3];4]; hv];
        let mut ys = vec![[[[0.0;2];3];4]; hv];
        let mut t1 = vec![[[[0.0;2];3];4]; hv];
        let mut t2 = vec![[[[0.0;2];3];4]; hv];
        for s in 0..hv { for sp in 0..4 { for c in 0..3 { let q=(sp*3+c)*2; xs[s][sp][c]=[x[s*24+q], x[s*24+q+1]]; }}}
        op.apply_schur_ee(&xs, &mut ys, &mut t1, &mut t2);
        for s in 0..hv { for sp in 0..4 { for c in 0..3 { let q=(sp*3+c)*2; y[s*24+q]=ys[s][sp][c][0]; y[s*24+q+1]=ys[s][sp][c][1]; }}}
    };

    for &(ci, sd, m_gcr) in &[(0, 4, 3), (24, 4, 3), (24, 2, 3), (24, 4, 6)] {
        let mut x = vec![0.0f64; nf];
        let mut r = b.clone();
        let mut p_hist: Vec<Vec<f64>> = Vec::new();
        let mut c_hist: Vec<Vec<f64>> = Vec::new();
        let mut re = vec![0.0f32; nf];
        let mut ze = vec![0.0f32; nf];
        let mut iters = 0;
        let mut rel = 1.0;
        for it in 1..=60 {
            let rn = cdot(&r, &r)[0].sqrt();
            rel = rn / bnorm;
            if rel <= 1e-10 { break; }
            iters = it;
            for k in 0..nf { re[k] = (r[k] / rn) as f32; }
            let mut ms = 0.0;
            mg_vc(mg, 1, ci, sd, re.as_ptr(), ze.as_mut_ptr(), &mut ms);
            let mut p: Vec<f64> = ze.iter().map(|&v| v as f64).collect();
            let mut c = vec![0.0f64; nf];
            apply_s(&p, &mut c);
            // Orthogonalize c against c_hist
            for j in 0..c_hist.len() {
                let h = cdot(&c_hist[j], &c);
                for k in (0..nf).step_by(2) {
                    c[k]   -= h[0]*c_hist[j][k]   - h[1]*c_hist[j][k+1];
                    c[k+1] -= h[0]*c_hist[j][k+1] + h[1]*c_hist[j][k];
                    p[k]   -= h[0]*p_hist[j][k]   - h[1]*p_hist[j][k+1];
                    p[k+1] -= h[0]*p_hist[j][k+1] + h[1]*p_hist[j][k];
                }
            }
            let cn = cdot(&c, &c)[0].sqrt();
            if cn > 1e-30 {
                for k in 0..nf { c[k] /= cn; p[k] /= cn; }
                let al = cdot(&c, &r);
                for k in (0..nf).step_by(2) {
                    x[k]   += al[0]*p[k]   - al[1]*p[k+1];
                    x[k+1] += al[0]*p[k+1] + al[1]*p[k];
                    r[k]   -= al[0]*c[k]   - al[1]*c[k+1];
                    r[k+1] -= al[0]*c[k+1] + al[1]*c[k];
                }
                if c_hist.len() == m_gcr { c_hist.remove(0); p_hist.remove(0); }
                c_hist.push(c); p_hist.push(p);
            }
        }
        println!("{:?} m0={} ci={:2} sd={} GCR({}) -> iters={:2} rel={:.2e}", dims, m0, ci, sd, m_gcr, iters, rel);
    }
    mg_destroy(mg); destroy(ctx);
}
fn main() {
    let h = unsafe { dlopen(b"./target/release/libdirac_gpu.so\0".as_ptr() as *const i8, 2) };
    run_gcr([16, 8, 8, 8], 12, -0.33, h);
    run_gcr([32, 16, 16, 16], 4, -0.33, h);
}
