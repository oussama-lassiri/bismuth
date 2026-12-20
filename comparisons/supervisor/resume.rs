//! One independent GPU producer or a read-only verifier.
use super::*;
use bismuth::supervisor::{
    manager::{
        campaign::{Assignment, Campaign},
        digest,
    },
    monitor,
};
use std::io::Read;
use std::path::PathBuf;
use std::time::Duration;

fn number(key: &str, default: usize) -> usize {
    std::env::var(key)
        .map(|s| s.parse().expect(key))
        .unwrap_or(default)
}

fn inputs(args: &[String]) -> (DiracOp, usize, Vec<[f64; 2]>, Vec<usize>) {
    if args.is_empty() {
        let field = GaugeField::thermalized(Lattice::new([16, 8, 8, 8]), 5.8, 2, 77);
        let b = DistillationBasis::random_orthonormal(&field.lat, 12, 111);
        return (
            DiracOp::new(&field, 0.15, 1.769),
            12,
            b.vecs.concat(),
            vec![0, 3, 5],
        );
    }
    let [gauge, basis, count, mass, csw] = args else {
        panic!("expected GAUGE BASIS N M0 CSW")
    };
    let field = GaugeField::from_openqcd_file(gauge.as_ref(), false).unwrap();
    let (lt, vol) = (field.lat.dims[0], field.lat.vol);
    assert!(vol <= i32::MAX as usize / 24);
    let n: usize = count.parse().unwrap();
    assert!(n > 0 && n <= 3 * vol / lt);
    let size = (3 * vol).checked_mul(n).unwrap();
    let mut input = std::fs::File::open(basis).unwrap();
    assert_eq!(
        input.metadata().unwrap().len(),
        size.checked_mul(16).unwrap() as u64
    );
    let mut values = Vec::with_capacity(size);
    let mut block = vec![0; 1 << 20];
    while values.len() < size {
        let len = ((size - values.len()) * 16).min(block.len());
        input.read_exact(&mut block[..len]).unwrap();
        for pair in block[..len].chunks_exact(16) {
            let (r, i) = pair.split_at(8);
            values.push([
                f64::from_le_bytes(r.try_into().unwrap()),
                f64::from_le_bytes(i.try_into().unwrap()),
            ]);
        }
    }
    let (m, c) = (mass.parse::<f64>().unwrap(), csw.parse::<f64>().unwrap());
    assert!(m.is_finite() && c.is_finite());
    let op = DiracOp::new(&field, m, c);
    (op, n, values, (0..lt).collect())
}

pub fn run() {
    let args: Vec<_> = std::env::args().skip(2).collect();
    let [action, root, files @ ..] = args.as_slice() else {
        panic!("expected produce|verify DIRECTORY [GAUGE BASIS N M0 CSW]")
    };
    let root = PathBuf::from(root);
    let begun = Instant::now();
    let (op, vectors, basis, starts) = inputs(files);
    let s = Series {
        op: &op,
        starts: &[],
        basis: &basis,
        vectors,
        batch: 16,
        iterations: 600,
    };
    let c = Campaign::new(&s).unwrap();
    let j = Job {
        id: digest(b"bismuth/anti-periodic/poly8/project/v1"),
        ..job(Route::Gpu)
    };
    let set = c.checkpoints(root.clone(), &starts, j).unwrap();
    println!(
        "INPUT dims={:?} n={vectors} starts={} fixture={}",
        op.lat.dims,
        starts.len(),
        files.is_empty()
    );
    if action == "verify" {
        let fixture = Series {
            starts: &[0, 3, 5],
            ..s
        };
        let reference = files.is_empty().then(|| {
            fixture
                .submit(
                    &Supervisor::new(0, None),
                    Mode::Observe,
                    job(Route::Cpu),
                    None,
                    |_| true,
                )
                .unwrap()
        });
        let count = set
            .verify(|p, t| {
                if let Some(full) = &reference {
                    let k = starts.iter().position(|&i| i == p.start).unwrap();
                    let dim = 4 * vectors;
                    for (sink, row) in t.view().2.chunks_exact(dim * p.count).enumerate() {
                        let first = ((k * op.lat.dims[0] + sink) * dim + p.first) * dim;
                        assert!(agrees(row, &full.view().2[first..first + row.len()]));
                    }
                }
                Ok(())
            })
            .unwrap_or_else(|why| {
                eprintln!("INCOMPLETE: {why}");
                std::process::exit(3);
            });
        assert_eq!(count, starts.len() * (4 * vectors).div_ceil(16));
        for (p, path) in set.records() {
            println!(
                "RECORD start={} first={} count={} file={}",
                p.start,
                p.first,
                p.count,
                path.file_name().unwrap().to_string_lossy()
            );
        }
        println!(
            "COMPLETE verified={count} cpu_reference={}",
            reference.is_some()
        );
        return;
    }
    assert_eq!(action, "produce");
    let assignment = Assignment {
        rank: number("SLURM_ARRAY_TASK_ID", 0),
        workers: number("SLURM_ARRAY_TASK_COUNT", 1),
        deadline: Some(begun + Duration::from_secs(number("CAMPAIGN_SECONDS", 3000) as u64)),
    };
    let (result, trace) = monitor::watch(|| {
        set.produce(
            assignment,
            || {
                let gpu = campaign::worker(&op, 0, u64::MAX)?;
                let platform =
                    std::env::var("BISMUTH_PLATFORM").map_err(|_| "missing GPU/build identity")?;
                if platform.is_empty() {
                    return Err("empty GPU/build identity");
                }
                Ok(gpu.remember_width(root.join("tuning"), digest(platform.as_bytes())))
            },
            |_, _| true,
        )
    });
    let progress = result.unwrap();
    println!("PRODUCED {assignment:?} {progress:?} {trace:?}");
}
