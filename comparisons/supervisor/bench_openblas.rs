//! Real CPU and optional CUDA workers, including validation on every read.
extern crate bismuth_campaign as bismuth;
mod campaign;
mod manager;
mod resume;
use bismuth::dirac::{distill::DistillationBasis, op::DiracOp, GaugeField, Lattice};
use bismuth::supervisor::{
    distill::{Cuda, Series, Stats},
    Job, Mode, Route, Supervisor,
};
use std::ffi::c_void;
use std::time::Instant;

extern "C" {
    fn dirac_gpu_create(
        t: i32,
        x: i32,
        y: i32,
        z: i32,
        l: *const f32,
        c: *const c_void,
        ci: *const c_void,
        ld: *const f64,
        cd: *const c_void,
        cid: *const c_void,
        f: *const i32,
        b: *const i32,
        w: *const u8,
    ) -> *mut c_void;
    fn dirac_gpu_destroy(ctx: *mut c_void);
    fn dirac_gpu_distill_slice(
        ctx: *mut c_void,
        t: i32,
        n: i32,
        r: i32,
        pm: i32,
        tol: f64,
        it: i32,
        v: *const f64,
        out: *mut f64,
        res: *mut f64,
        ms: *mut f64,
    ) -> i32;
    fn dirac_gpu_distill_series(
        ctx: *mut c_void,
        k: i32,
        t: *const i32,
        n: i32,
        r: i32,
        pm: i32,
        tol: f64,
        it: i32,
        v: *const f64,
        out: *const *mut f64,
        policy: i32,
        budget: u64,
        stats: *mut Stats,
    ) -> i32;
}

struct Context(*mut c_void);
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: sole owner, all calls synchronous.
        unsafe { dirac_gpu_destroy(self.0) }
    }
}

fn context(op: &DiracOp) -> Context {
    let [t, x, y, z] = op.lat.dims.map(|n| n as i32);
    let f: Vec<_> = op.lat.fwd.iter().flatten().map(|&v| v as i32).collect();
    let b: Vec<_> = op.lat.bwd.iter().flatten().map(|&v| v as i32).collect();
    // SAFETY: generated or volume-checked lattice fits i32; contiguous links, repr(C) clovers,
    // neighbours and wrap flags cover the same volume and outlive the upload.
    let ctx = unsafe {
        dirac_gpu_create(
            t,
            x,
            y,
            z,
            op.links12_f32.as_ptr().cast(),
            op.clover_f32.as_ptr().cast(),
            op.clover_inv_f32.as_ptr().cast(),
            op.links12_f64.as_ptr().cast(),
            op.clover_f64.as_ptr().cast(),
            op.clover_inv_f64.as_ptr().cast(),
            f.as_ptr(),
            b.as_ptr(),
            op.t_wrap.as_ptr(),
        )
    };
    assert!(!ctx.is_null());
    Context(ctx)
}

const TOL: f64 = 1e-10;
const STARTS: [i32; 2] = [0, 3];

fn job(preferred: Route) -> Job {
    // One immutable fixture per supervisor; never persisted. Real applications
    // use an input manifest digest instead of this private fixture identifier.
    Job {
        id: [42; 32],
        rows: 0,
        cols: 0,
        tolerance: TOL,
        class: 1,
        preferred,
        flexible: false,
    }
}

fn raw(ctx: &Context, s: &Series) -> Vec<[f64; 2]> {
    let len = s.op.lat.dims[0] * (4 * s.vectors).pow(2);
    let mut out = vec![[f64::NAN; 2]; len * s.starts.len()];
    for (&t, col) in s.starts.iter().zip(out.chunks_exact_mut(len)) {
        let mut res = f64::NAN;
        // SAFETY: context and correctly sized basis belong to this fixture;
        // col holds one entire output. No calls overlap.
        let rc = unsafe {
            dirac_gpu_distill_slice(
                ctx.0,
                t,
                s.vectors as i32,
                s.batch as i32,
                4,
                TOL,
                s.iterations,
                s.basis.as_ptr().cast(),
                col.as_mut_ptr().cast(),
                &mut res,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0);
        assert!(res.is_finite() && res <= TOL);
    }
    out
}

fn agrees(x: &[[f64; 2]], y: &[[f64; 2]]) -> bool {
    x.len() == y.len()
        && x.iter()
            .flatten()
            .zip(y.iter().flatten())
            .all(|(a, b)| (a - b).abs() < 1e-9)
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--checkpoint") {
        return resume::run();
    }
    if std::env::args().nth(1).as_deref() == Some("--staff") {
        return manager::staffing();
    }
    if std::env::args().nth(1).as_deref() == Some("--peer") {
        return manager::peer(
            std::env::args().nth(2).unwrap().into(),
            std::env::args().nth(3).unwrap().parse().unwrap(),
        );
    }
    let medium = std::env::args().any(|arg| arg == "--medium");
    let wide = std::env::args().any(|arg| arg == "--campaign-wide");
    let (dims, vectors) = if wide {
        ([16, 8, 8, 8], 12usize)
    } else if medium {
        ([16, 8, 8, 8], 7usize)
    } else {
        ([8, 4, 4, 4], 3usize)
    };
    let times = dims[0] as u64;
    let groups = 2 * (4 * vectors).div_ceil(8) as u64;
    let campaign = wide || std::env::args().any(|arg| arg == "--campaign");
    let sources: &[i32] = if campaign { &[0, 3, 5] } else { &STARTS };
    println!("GENERATED dims={dims:?} vectors={vectors} sources={sources:?} tolerance={TOL:e}");
    let op = DiracOp::new(
        &GaugeField::thermalized(Lattice::new(dims), 5.8, 2, 77),
        0.15,
        1.769,
    );
    let mut v: Vec<_> = DistillationBasis::random_orthonormal(&op.lat, vectors, 111)
        .vecs
        .into_iter()
        .flatten()
        .collect();
    let s = Series {
        op: &op,
        starts: &STARTS,
        basis: &v,
        vectors,
        batch: 8,
        iterations: 600,
    };
    if wide {
        return campaign::run(&Series { batch: 16, ..s });
    }
    if campaign {
        return campaign::run(&s);
    }
    if std::env::args().any(|arg| arg == "--manager") {
        return manager::replay(&s);
    }
    let now = Instant::now();
    let cpu = s
        .submit(
            &Supervisor::new(0, None),
            Mode::Observe,
            job(Route::Cpu),
            None,
            |_| true,
        )
        .unwrap();
    let reference = cpu.view().2;
    println!("CPU {:.3}ms", now.elapsed().as_secs_f64() * 1000.);
    let ctx = context(&op);
    let baseline = raw(&ctx, &s);
    assert!(agrees(&baseline, reference));
    let bytes = std::mem::size_of_val(s.basis) as u64;
    let payload = std::mem::size_of_val(reference);
    let check = |x: &[[f64; 2]]| agrees(x, reference);
    let mut results = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let names = ["legacy", "observe", "share", "group", "twice", "reuse"];
    for round in 0..6 {
        for step in 0..names.len() {
            let i = if round % 2 == 0 {
                step
            } else {
                names.len() - step - 1
            };
            let now = Instant::now();
            let cold = context(&op);
            // SAFETY: this worker never outlives cold and uses its operator.
            let mut worker = unsafe { Cuda::new(&op, cold.0, dirac_gpu_distill_series) };
            worker.group_returns = i == 3;
            let manager = Supervisor::new(payload, None);
            let mut stats = None;
            if i == 0 || i == 4 {
                for _ in 0..if i == 4 { 2 } else { 1 } {
                    let output = raw(&cold, &s);
                    assert!(check(&output));
                }
            } else {
                let mode = if i == 1 { Mode::Observe } else { Mode::Active };
                let out = s
                    .submit(&manager, mode, job(Route::Gpu), Some(&mut worker), check)
                    .unwrap();
                stats = worker.stats;
                if i == 5 {
                    let second = s
                        .submit(&manager, mode, job(Route::Gpu), Some(&mut worker), check)
                        .unwrap();
                    assert!(worker.stats.is_none() && std::sync::Arc::ptr_eq(&out, &second));
                }
            }
            drop(cold);
            let ms = now.elapsed().as_secs_f64() * 1000.;
            results[i].push(ms);
            println!("RUN {round} {} {ms:.4} {stats:?}", names[i]);
            if let Some(st) = stats {
                assert_eq!(st.basis_bytes, if i == 1 { 2 * bytes } else { bytes });
                assert_eq!(
                    st.delivery_waits,
                    if i == 3 { groups } else { groups * times }
                );
                assert_eq!(st.result_bytes, payload as u64);
            }
        }
    }
    for (name, mut times) in names.into_iter().zip(results) {
        times.sort_by(f64::total_cmp);
        println!(
            "MEDIAN {name} {:.4}ms range {:.4}..{:.4}",
            (times[2] + times[3]) / 2.,
            times[0],
            times[5]
        );
    }
    // SAFETY: ctx is live and initialized from op above.
    let mut worker = unsafe { Cuda::new(&op, ctx.0, dirac_gpu_distill_series) };
    worker.basis_budget = 0;
    worker.group_returns = true;
    let manager = Supervisor::new(0, None);
    s.submit(
        &manager,
        Mode::Active,
        job(Route::Gpu),
        Some(&mut worker),
        check,
    )
    .unwrap();
    let stats = worker.stats.unwrap();
    assert_eq!(stats.streamed_sources, 2);
    assert_eq!(stats.basis_bytes, groups * (times + 1) * bytes / times);
    let short = Series { starts: &[3], ..s };
    short
        .submit(
            &manager,
            Mode::Observe,
            job(Route::Gpu),
            Some(&mut worker),
            |x| agrees(x, &reference[reference.len() / 2..]),
        )
        .unwrap();
    let failed = Series { iterations: 0, ..s };
    assert!(failed
        .submit(
            &manager,
            Mode::Active,
            job(Route::Gpu),
            Some(&mut worker),
            |_| true
        )
        .is_err());
    if !medium {
        worker.basis_budget = u64::MAX;
        let trainer = Supervisor::new(payload, None);
        for route in [Route::Cpu, Route::Gpu] {
            for _ in 0..3 {
                s.submit(
                    &trainer,
                    Mode::Observe,
                    job(route),
                    Some(&mut worker),
                    check,
                )
                .unwrap();
            }
        }
        let flexible = Job {
            flexible: true,
            ..job(Route::Cpu)
        };
        s.submit(&trainer, Mode::Auto, flexible, Some(&mut worker), check)
            .unwrap();
        let event = trainer.events().pop().unwrap();
        assert_eq!(event.mode, Mode::Active);
        println!("LEARNED default=Cpu selected={:?}", event.route);
    }
    let old = v.as_ptr();
    let slice = v.len() / dims[0];
    for x in &mut v[..slice] {
        *x = [-x[0], -x[1]];
    }
    assert_eq!(old, v.as_ptr());
    let changed = Series {
        op: &op,
        starts: &STARTS,
        basis: &v,
        vectors,
        batch: 8,
        iterations: 600,
    };
    let expected = raw(&ctx, &changed);
    assert!(!check(&expected));
    worker.basis_budget = u64::MAX;
    let changed_job = Job {
        id: [43; 32],
        ..job(Route::Gpu)
    };
    changed
        .submit(
            &manager,
            Mode::Active,
            changed_job,
            Some(&mut worker),
            |x| agrees(x, &expected),
        )
        .unwrap();
    println!("SUPERVISOR PASS");
}
