use super::*;
use bismuth::supervisor::manager::{digest, Device, Manager, Manifest, Task, Work};
use bismuth::supervisor::Output;
use std::path::PathBuf;

#[link(name = "cudart")]
extern "C" {
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaGetDeviceCount(count: *mut i32) -> i32;
}

fn open(op: &DiracOp, id: usize) -> Result<(Cuda<'_>, Context), &'static str> {
    // SAFETY: the device index comes from the current allocation's device list.
    if unsafe { cudaSetDevice(id as i32) } != 0 {
        return Err("cannot select CUDA device");
    }
    let ctx = context(op);
    // SAFETY: ctx is owned by this thread, built from op, and returned as the guard.
    let mut gpu = unsafe { Cuda::new(op, ctx.0, dirac_gpu_distill_series) };
    gpu.group_returns = true;
    Ok((gpu, ctx))
}

pub fn replay(series: &Series) {
    let mut count = 0;
    // SAFETY: count is a live writable integer.
    assert_eq!(unsafe { cudaGetDeviceCount(&mut count) }, 0);
    assert!(count >= 1);
    let mut devices: Vec<_> = (0..count).map(|d| Device::gpu(d as usize)).collect();
    devices.push(Device::cpu(0));
    let mut manifest = Manifest::default();
    manifest.update(b"manager-replay/v1/gauge-5.8-2-77-m0.15-csw1.769");
    for x in series.basis.iter().flatten() {
        manifest.update(&x.to_le_bytes());
    }
    let job = Job {
        id: manifest.finish(),
        flexible: true,
        ..job(Route::Gpu)
    };
    let distinct = Series {
        starts: &[0, 1, 2, 3, 4, 5],
        ..*series
    };
    let checked = distinct
        .submit(
            &Supervisor::new(0, None),
            Mode::Observe,
            Job {
                preferred: Route::Cpu,
                ..job
            },
            None,
            |_| true,
        )
        .unwrap();
    let rows = checked.view().0;
    let project = Series {
        starts: &[0, 1, 2, 3, 2, 3, 4, 5, 0, 1, 2, 3],
        ..*series
    };
    let teams = [10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30];
    let validate = |i: usize, x: &[[f64; 2]]| {
        let start = project.starts[i] as usize * rows;
        agrees(x, &checked.view().2[start..start + rows])
    };
    let run = |m: &mut Manager, mode, workers: &[Device]| {
        let d = m
            .run_series(
                mode,
                &project,
                Job {
                    preferred: workers[0].route,
                    ..job
                },
                &teams,
                workers,
                |id| open(series.op, id),
                validate,
            )
            .unwrap();
        assert_eq!(d.reports.len(), teams.len());
        for (i, t) in d.reports.iter().enumerate() {
            assert!(validate(i, t.view().2));
        }
        assert_eq!(d.stats.failed_attempts, 0);
        println!("TEAM {mode:?} {:?}", d.stats);
        d.stats
    };
    // Report the cold cost, including an opportunity to make a bad split.
    let cold = run(&mut Manager::new(1, 0, None), Mode::Active, &devices);
    assert_eq!(cold.avoided, 6);
    assert_eq!(cold.merged_teams, 1);
    assert!(cold.gpu > 0 && (cold.cpu > 0 || count >= 6));
    let mut trained = Manager::new(1, 0, None);
    // Measured control samples for both routes. No answer cache or hidden work.
    run(&mut trained, Mode::Observe, &[Device::cpu(0)]);
    run(&mut trained, Mode::Observe, &devices[..devices.len() - 1]);
    let mut legacy = vec![];
    let mut control = vec![];
    let mut managed = vec![];
    for round in 0..6 {
        for offset in 0..3 {
            match (round + offset) % 3 {
                0 => {
                    let start = Instant::now();
                    let ctx = context(series.op);
                    let out = raw(&ctx, &project);
                    for (i, col) in out.chunks_exact(rows).enumerate() {
                        assert!(validate(i, col));
                    }
                    drop(out);
                    drop(ctx);
                    legacy.push(start.elapsed().as_secs_f64() * 1000.);
                }
                1 => {
                    let s = run(&mut trained, Mode::Observe, &devices);
                    assert_eq!(s.gpu, 12);
                    control.push(s.elapsed.as_secs_f64() * 1000.);
                }
                _ => {
                    let s = run(&mut trained, Mode::Auto, &devices);
                    assert_eq!(s.cpu + s.gpu, 6);
                    managed.push(s.elapsed.as_secs_f64() * 1000.);
                }
            }
        }
    }
    for (name, mut times) in [
        ("legacy-single-gpu", legacy),
        ("observe", control),
        ("managed", managed),
    ] {
        times.sort_by(f64::total_cmp);
        println!(
            "TEAM MEDIAN {name} {:.4}ms range {:.4}..{:.4}",
            (times[2] + times[3]) / 2.,
            times[0],
            times[5]
        );
    }
    println!("MANAGER PASS");
}

// Two independent processes use one shared private directory. Each must
// receive the full set; the sum of performed work must equal one set.
pub fn peer(path: PathBuf, rank: u64) {
    let mut m = Manager::new(100 + rank, 0, Some(path));
    let tasks: Vec<_> = (0..20u64)
        .map(|i| {
            Task::new(
                Job {
                    id: digest(&i.to_le_bytes()),
                    rows: 1,
                    cols: 1,
                    ..job(Route::Cpu)
                },
                rank,
            )
        })
        .collect();
    let result = m
        .run(
            Mode::Active,
            &tasks,
            &[Device::cpu(0)],
            |_| {
                Ok(|batch: &[Work]| {
                    // Make contention reproducible even on a laptop. Not a timing test.
                    std::thread::sleep(std::time::Duration::from_millis(6));
                    Ok(batch
                        .iter()
                        .map(|w| Output {
                            values: vec![[(w.index * w.index) as f64, 0.]],
                            transferred: 0,
                        })
                        .collect())
                })
            },
            |i, t| t.view().2 == [[(i * i) as f64, 0.]],
        )
        .unwrap();
    assert_eq!(result.reports.len(), 20);
    println!(
        "PEER {rank} {} {}",
        result.stats.cpu, result.stats.disk_hits
    );
}

// Same compute worker, tasks and independent scalar inspection, different
// staffing. Input entries are small integers so every component is exact.
pub fn staffing() {
    use bismuth::{zgemm, CTranspose::NoTrans, Layout::ColMajor};
    const N: usize = 48;
    const COUNT: usize = 64;
    let matrix = |k: usize| {
        (0..N * N)
            .map(|p| {
                [
                    ((p * 17 + p / N * 13 + k * 23) % 101) as f64 - 50.,
                    ((p * 7 + p / N * 31 + k * 11) % 89) as f64 - 44.,
                ]
            })
            .collect::<Vec<_>>()
    };
    let a: Vec<_> = (0..COUNT).map(matrix).collect();
    let b = matrix(COUNT);
    let tasks: Vec<_> = (0..2 * COUNT)
        .map(|i| {
            let index = i % COUNT;
            let mut t = Task::new(
                Job {
                    id: digest(&(index as u64).to_le_bytes()),
                    rows: N,
                    cols: N,
                    tolerance: 0.,
                    ..job(Route::Cpu)
                },
                (i / COUNT) as u64,
            );
            t.group = Some(0);
            t
        })
        .collect();
    let worker = |batch: &[Work]| {
        Ok(batch
            .iter()
            .map(|w| {
                let mut values = vec![[0.; 2]; N * N];
                zgemm(
                    ColMajor,
                    NoTrans,
                    NoTrans,
                    N,
                    N,
                    N,
                    [1., 0.],
                    &a[w.index % COUNT],
                    N,
                    &b,
                    N,
                    [0., 0.],
                    &mut values,
                    N,
                );
                Output {
                    values,
                    transferred: 0,
                }
            })
            .collect())
    };
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..6 {
        for offset in 0..2 {
            let which = (round + offset) % 2;
            let mut m = Manager::new(1, 0, None);
            m.max_supervisors = [1, 4][which];
            let run = m
                .run(
                    Mode::Auto,
                    &tasks,
                    &[Device::cpu(0)],
                    |_| Ok(worker),
                    |index, report| {
                        let z = report.view().2;
                        let x = &a[index % COUNT];
                        for j in 0..N {
                            for i in 0..N {
                                let mut reference = [0., 0.];
                                for k in 0..N {
                                    let [r, s] = x[i + k * N];
                                    let [u, v] = b[k + j * N];
                                    reference[0] += r * u - s * v;
                                    reference[1] += r * v + s * u;
                                }
                                if z[i + j * N] != reference {
                                    return false;
                                }
                            }
                        }
                        true
                    },
                )
                .unwrap();
            let s = run.stats;
            assert_eq!(s.operations["zgemm"].calls, COUNT);
            assert_eq!((s.merged_teams, s.avoided, s.cpu), (1, COUNT, COUNT));
            assert_eq!(s.helpers_added, s.helpers_released);
            assert_eq!(run.reports.len(), 2 * COUNT);
            let ms = s.elapsed.as_secs_f64() * 1000.;
            times[which].push(ms);
            println!(
                "STAFF round={round} cap={} peak={} assists={} ms={ms:.4}",
                m.max_supervisors, s.peak_supervisors, s.helpers_added
            );
        }
    }
    for (cap, mut t) in [1, 4].into_iter().zip(times) {
        t.sort_by(f64::total_cmp);
        let ms = (t[2] + t[3]) / 2.;
        let rate = (8 * COUNT * N * N * N) as f64 / ms / 1e6;
        println!(
            "STAFF MEDIAN cap={cap} {ms:.4}ms range {:.4}..{:.4} unique_product_GFLOPs={rate:.4}",
            t[0], t[5]
        );
    }
    println!("STAFF PASS");
}
