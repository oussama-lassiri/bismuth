use super::*;
use bismuth::complex::{meson_correlators, MesonOp};
use bismuth::supervisor::manager::{
    campaign::{Campaign, Gpu, Request},
    Device, Manager,
};

extern "C" {
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaGetDeviceCount(n: *mut i32) -> i32;
    fn dirac_gpu_distill_strip(
        ctx: *mut c_void,
        resident: *mut *mut f64,
        start: i32,
        n: i32,
        first: i32,
        columns: i32,
        width: i32,
        tol: f64,
        iters: i32,
        basis: *const f64,
        out: *mut f64,
        limit: u64,
        stats: *mut Stats,
    ) -> i32;
}

pub(super) fn worker(
    op: &DiracOp,
    id: usize,
    budget: u64,
) -> Result<Gpu<'_, Context>, &'static str> {
    // SAFETY: local device ordinal from cudaGetDeviceCount.
    if unsafe { cudaSetDevice(id as i32) } != 0 {
        return Err("no device");
    }
    let ctx = context(op);
    // SAFETY: context owns this operator's upload and stays on the device thread.
    let mut gpu = unsafe { Gpu::new(op, ctx.0, dirac_gpu_distill_strip, ctx) };
    gpu.basis_budget = budget;
    Ok(gpu)
}

pub fn run(s: &Series) {
    let series = Series {
        starts: &[0, 3, 5],
        ..*s
    };
    let n = 4 * s.vectors;
    let matrix = n * n;
    let slice = s.op.lat.dims[0] * matrix;
    let reference = series
        .submit(
            &Supervisor::new(0, None),
            Mode::Observe,
            job(Route::Cpu),
            None,
            |_| true,
        )
        .unwrap();
    let data = reference.view().2;
    let forward = &data[3 * matrix..4 * matrix];
    let reverse = &data[slice..slice + matrix];
    let diag = vec![1.; n];
    let bank = [MesonOp::Diagonal(&diag)];
    let mut expected = [[0.; 2]];
    meson_correlators(
        n,
        &bank,
        &bank,
        forward,
        reverse,
        &mut vec![],
        &mut expected,
    );
    let requests = [
        Request::Slice { team: 1, start: 0 },
        Request::Sink {
            team: 2,
            start: 0,
            end: 3,
        },
        Request::Connected {
            team: 3,
            start: 0,
            end: 3,
            sink: &bank,
            source: &bank,
        },
        Request::Slice { team: 4, start: 5 },
    ];
    let check = |i: usize, t: &bismuth::complex::MesonTable| {
        agrees(
            t.view().2,
            [&data[..slice], forward, &expected[..], &data[2 * slice..]][i],
        )
    };
    let now = Instant::now();
    let c = Campaign::new(s).unwrap();
    println!(
        "CAMPAIGN_IMPORT_MS {:.3}",
        now.elapsed().as_secs_f64() * 1000.
    );
    let mut count = 0;
    // SAFETY: output pointer is writable, scope covers this synchronous call.
    assert_eq!(unsafe { cudaGetDeviceCount(&mut count) }, 0);
    assert!(count >= 1);
    let mut devices = vec![Device::cpu(0)];
    devices.extend((0..count).map(|i| Device::gpu(i as usize)));
    let shared = std::env::args().skip_while(|a| a != "--cluster").nth(1);
    let mut manager = if let Some(dir) = &shared {
        Manager::slurm(
            std::env::var("SLURM_PROCID").unwrap().parse().unwrap(),
            0,
            dir.into(),
        )
        .unwrap()
    } else {
        Manager::new(1, 0, None)
    };
    // A reference run submits all five source requests independently.
    if shared.is_none() {
        let control = c
            .run(
                &mut manager,
                Mode::Observe,
                &requests,
                job(Route::Gpu),
                &devices,
                |id| worker(s.op, id, u64::MAX),
                check,
            )
            .unwrap();
        assert_eq!(control.stats.gpu, 5 * n.div_ceil(s.batch));
        println!(
            "CONTROL gpu={} bytes={}",
            control.stats.gpu, control.stats.transferred
        );
    }
    let trace = std::env::var_os("BISMUTH_STRIP_TRACE");
    manager.capture_demand = trace.is_some();
    let d = c
        .run(
            &mut manager,
            Mode::Auto,
            &requests,
            job(Route::Gpu),
            &devices,
            |id| worker(s.op, id, u64::MAX),
            check,
        )
        .unwrap();
    assert_eq!(d.reports.len(), requests.len());
    let stats = d.stats;
    if let Some(path) = trace {
        let file = std::fs::File::create_new(path).unwrap();
        let mut writer = std::io::BufWriter::new(file);
        stats.write_demand(&mut writer, |d| d.leaf).unwrap();
        std::io::Write::flush(&mut writer).unwrap();
    }
    manager.capture_demand = false;
    println!(
        "CAMPAIGN gpu={} cpu={} shared={} read={} bytes={} operations={:?}",
        stats.gpu,
        stats.cpu,
        stats.shared_between_teams,
        stats.disk_hits,
        stats.transferred,
        stats.operations
    );
    if shared.is_none() {
        let strips = n.div_ceil(s.batch);
        assert_eq!(stats.gpu, 3 * strips);
        assert_eq!(stats.shared_between_teams, strips + 1);
        let basis = std::mem::size_of_val(s.basis) as u64;
        if count == 1 {
            assert_eq!(stats.transferred, basis + 3 * slice as u64 * 16);
            if s.batch > 8 && n / s.batch >= 3 {
                assert!(stats.operations.contains_key("gpu.strip.half"));
            }
        }
        if count == 1 && std::env::args().any(|a| a == "--compare") {
            // One existing grouped upload, with and without manually sharing whole starts.
            // Include context creation, assembly, contraction and final checks in all arms.
            let series_control = |manual: bool| {
                let starts: &[i32] = if manual { &[0, 3, 5] } else { &[0, 0, 0, 3, 5] };
                let project = Series { starts, ..*s };
                let ctx = context(s.op);
                // SAFETY: ctx belongs to this operator and outlives this call.
                let mut gpu = unsafe { Cuda::new(s.op, ctx.0, dirac_gpu_distill_series) };
                gpu.group_returns = true;
                let output = project
                    .submit(
                        &Supervisor::new(0, None),
                        Mode::Active,
                        job(Route::Gpu),
                        Some(&mut gpu),
                        |_| true,
                    )
                    .unwrap();
                let x = output.view().2;
                let grab =
                    |i: usize, t: usize| &x[i * slice + t * matrix..i * slice + (t + 1) * matrix];
                let mut table = [[0.; 2]];
                meson_correlators(
                    n,
                    &bank,
                    &bank,
                    grab(starts.len() - 3, 3),
                    grab(starts.len() - 2, 0),
                    &mut vec![],
                    &mut table,
                );
                assert!(agrees(&x[..slice], &data[..slice]));
                assert!(agrees(grab(usize::from(!manual), 3), forward));
                assert!(agrees(&table, &expected));
                assert!(agrees(&x[x.len() - slice..], &data[2 * slice..]));
            };
            let mut times = [vec![], vec![], vec![]];
            for round in 0..=6 {
                for offset in 0..3 {
                    let which = (round + offset) % 3;
                    let begin = Instant::now();
                    if which == 2 {
                        let d = c
                            .run(
                                &mut manager,
                                Mode::Auto,
                                &requests,
                                job(Route::Gpu),
                                &devices,
                                |id| worker(s.op, id, u64::MAX),
                                check,
                            )
                            .unwrap();
                        assert_eq!(d.stats.gpu, 3 * strips);
                    } else {
                        series_control(which == 1);
                    }
                    if round > 0 {
                        times[which].push(begin.elapsed().as_secs_f64() * 1000.);
                    }
                }
            }
            for (name, mut trials) in ["independent", "hand-shared", "managed"]
                .into_iter()
                .zip(times)
            {
                println!("TRIAL_MS {name} {trials:?}");
                trials.sort_by(f64::total_cmp);
                println!("WARM_MEDIAN_MS {name} {:.3}", (trials[2] + trials[3]) / 2.);
            }
        }
        let mut delivered = 0;
        let streamed = c
            .stream(
                &mut manager,
                Mode::Auto,
                &requests[..1],
                job(Route::Gpu),
                &devices,
                |id| worker(s.op, id, 0),
                check,
                |i, t| {
                    assert!(check(i, t));
                    delivered += 1;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(delivered, 1);
        assert_eq!(
            streamed.transferred,
            strips as u64 * (basis + basis / s.op.lat.dims[0] as u64) + slice as u64 * 16
        );
    }
    println!("CAMPAIGN PASS");
}
