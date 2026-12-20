use bismuth::dirac::{
    gauge::Rng,
    op::{DiracOp, Spinor},
    solver::true_rel_residual,
    GaugeField,
};
use std::ffi::{c_char, CStr};
use std::slice;

#[no_mangle]
pub unsafe extern "C" fn cpu_new(path: *const c_char, n: usize, mass: f64) -> *mut DiracOp {
    // SAFETY: caller keeps a terminated path alive through this function.
    let path = unsafe { CStr::from_ptr(path) }.to_str().unwrap();
    let gf = GaugeField::from_openqcd_file(std::path::Path::new(path), false).unwrap();
    let csw: f64 = std::env::var("CSW").expect("CSW not set").parse().unwrap();
    let op = DiracOp::new(&gf, mass, csw);
    assert_eq!(op.lat.dims, [2 * n, n, n, n]);
    Box::into_raw(Box::new(op))
}

#[no_mangle]
pub unsafe extern "C" fn cpu_free(op: *mut DiracOp) {
    // SAFETY: sole owner returned by cpu_new after all readers join.
    drop(unsafe { Box::from_raw(op) });
}

#[no_mangle]
pub unsafe extern "C" fn cpu_source(op: &DiracOp, out: *mut Spinor, t: usize, seeds: &[u64; 4]) {
    let v = op.lat.vol;
    // SAFETY: caller supplies exclusive, zero-initialized 16-lane canonical storage.
    let dst = unsafe { slice::from_raw_parts_mut(out, 16 * v) };
    let n = op.lat.dims[1];
    let a = 1.0 / ((6 * n * n * n) as f64).sqrt();
    for (j, &seed) in seeds.iter().enumerate() {
        let mut rng = Rng(seed);
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    let site =
                        (((t * n + z) * n + y) * n + x) / 2 + ((t + x + y + z) & 1) * op.lat.half;
                    for c in 0..3 {
                        for i in 0..2 {
                            let val = if rng.next_u64() >> 63 == 1 { a } else { -a };
                            for s in 0..4 {
                                dst[(4 * j + s) * v + site][s][c][i] = val;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn cpu_apply(op: &DiracOp, x: *const Spinor, y: *mut Spinor) {
    // SAFETY: separate initialized full-volume input and exclusive output.
    unsafe {
        op.apply_full(
            slice::from_raw_parts(x, op.lat.vol),
            slice::from_raw_parts_mut(y, op.lat.vol),
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn cpu_check(op: &DiracOp, x: *const Spinor, b: *const Spinor) -> f64 {
    // SAFETY: caller holds full immutable initialized spinors for each lane.
    let (x, b) = unsafe {
        (
            slice::from_raw_parts(x, op.lat.vol),
            slice::from_raw_parts(b, op.lat.vol),
        )
    };
    if !x
        .iter()
        .chain(b)
        .flatten()
        .flatten()
        .flatten()
        .all(|v| v.is_finite())
        || !b.iter().flatten().flatten().flatten().any(|&v| v != 0.)
    {
        return f64::NAN;
    }
    true_rel_residual(op, x, b)
}

#[cfg(bi)]
mod gpu {
    use super::*;
    use bismuth::dirac::clover::{CloverF32, CloverF64};
    use std::ffi::c_void;
    extern "C" {
        fn dirac_gpu_create(
            t: i32,
            x: i32,
            y: i32,
            z: i32,
            l32: *const [f32; 12],
            c32: *const CloverF32,
            i32_: *const CloverF32,
            l64: *const [f64; 12],
            c64: *const CloverF64,
            i64_: *const CloverF64,
            f: *const i32,
            b: *const i32,
            wrap: *const u8,
        ) -> *mut c_void;
    }
    #[no_mangle]
    pub extern "C" fn upload(op: &DiracOp) -> *mut c_void {
        let [t, x, y, z] = op.lat.dims.map(|d| d as i32);
        let indices =
            |map: &Vec<[usize; 4]>| map.iter().flatten().map(|&i| i as i32).collect::<Vec<_>>();
        let f = indices(&op.lat.fwd);
        let b = indices(&op.lat.bwd);
        // SAFETY: all arrays use the layouts in dirac_gpu.cu and remain live through synchronous setup.
        let ctx = unsafe {
            dirac_gpu_create(
                t,
                x,
                y,
                z,
                op.links12_f32.as_ptr(),
                op.clover_f32.as_ptr(),
                op.clover_inv_f32.as_ptr(),
                op.links12_f64.as_ptr(),
                op.clover_f64.as_ptr(),
                op.clover_inv_f64.as_ptr(),
                f.as_ptr(),
                b.as_ptr(),
                op.t_wrap.as_ptr(),
            )
        };
        assert!(!ctx.is_null());
        ctx
    }
}
