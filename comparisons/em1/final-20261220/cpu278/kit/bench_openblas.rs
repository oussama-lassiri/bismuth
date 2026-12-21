mod sources;
use bismuth::dirac::{
    mrhs::duet::{Policy, Solver, WIDTH},
    op::{DiracOp, Spinor},
    solver::true_rel_residual,
    GaugeField, Lattice,
};
use std::time::Instant;

fn read_field(lat: &Lattice, file: &str) -> Vec<Spinor> {
    let buf = std::fs::read(file).unwrap();
    assert_eq!(buf.len(), 28 + lat.vol * 192);
    for (d, &n) in lat.dims.iter().enumerate() {
        assert_eq!(
            i32::from_le_bytes(buf[d * 4..d * 4 + 4].try_into().unwrap()),
            n as i32
        );
    }
    assert_eq!(&buf[16..20], &[0; 4]);
    let norm = f64::from_le_bytes(buf[20..28].try_into().unwrap());
    let mut x = vec![[[[0.0; 2]; 3]; 4]; lat.vol];
    for (&id, block) in lat.eo_of_lex.iter().zip(buf[28..].chunks_exact(192)) {
        for (z, bytes) in x[id]
            .iter_mut()
            .flatten()
            .flatten()
            .zip(block.chunks_exact(8))
        {
            *z = f64::from_le_bytes(bytes.try_into().unwrap());
        }
    }
    assert!((bismuth::dirac::solver::spinor_norm2(&x) / norm - 1.).abs() < 1e-10);
    x
}
fn write_answer(lat: &Lattice, j: usize, x: &[Spinor]) {
    use std::io::Write;
    let file = std::fs::File::create_new(format!("prop/Em1Per_n1.s{j}")).unwrap();
    let mut out = std::io::BufWriter::new(file);
    for dim in lat.dims {
        out.write_all(&(dim as i32).to_le_bytes()).unwrap();
    }
    out.write_all(&[0; 4]).unwrap();
    // openQCD compares this header to a high-precision sum on import.
    // Accumulating millions of sites in order can exceed its 64-epsilon check.
    let mut norm = 0.0;
    let mut lost = 0.0;
    for z in x.iter().flatten().flatten() {
        let term = z[0] * z[0] + z[1] * z[1] - lost;
        let next = norm + term;
        lost = (next - norm) - term;
        norm = next;
    }
    assert!(norm.is_finite() && norm > 0.0);
    out.write_all(&norm.to_le_bytes()).unwrap();
    for &id in &lat.eo_of_lex {
        for a in x[id].iter().flatten().flatten() {
            out.write_all(&a.to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
}

/// Cores this process may use. Cores that share a socket, a memory region and a cache come
/// together, because the solver gives neighbouring boxes to neighbouring entries.
fn cpus() -> Vec<usize> {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("Cpus_allowed_list:")).unwrap();
    let list = line.split_whitespace().nth(1).unwrap();
    let ranges = list.split(',').map(|r| {
        let (a, b) = r.split_once('-').unwrap_or((r, r));
        a.parse::<usize>().unwrap()..=b.parse().unwrap()
    });
    let mut cpus: Vec<usize> = ranges.flatten().collect();
    cpus.sort_by_key(|&cpu| {
        let folder = format!("/sys/devices/system/cpu/cpu{cpu}");
        let number = |file: &str| {
            let text = std::fs::read_to_string(format!("{folder}/{file}"));
            text.ok().and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0)
        };
        let names = std::fs::read_dir(&folder).into_iter().flatten().flatten();
        let node = names.filter_map(|f| f.file_name().to_str()?.strip_prefix("node")?.parse::<usize>().ok()).min();
        (number("topology/physical_package_id"), node, number("cache/index3/id"), cpu)
    });
    cpus
}

/// Read inputs side by side, so that they spread over the machine's memory.
fn read_all(lat: &Lattice, files: std::ops::Range<usize>) -> Vec<Vec<Spinor>> {
    std::thread::scope(|s| {
        let jobs: Vec<_> = files.map(|j| s.spawn(move || read_field(lat, &format!("prop/Em1Per_n1.s{j}")))).collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    })
}

// ACTION MASS INPUTS [FIRST COUNT [DEPTH]] in a folder with cnfg/ and prop/.
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let action = args[1].as_str();
    let mass = args[2].parse::<f64>().unwrap();
    let n = args[3].parse::<usize>().unwrap();
    let number = |i: usize, or: usize| args.get(i).map_or(or, |s| s.parse().unwrap());
    let begin = number(4, 0);
    let gf = GaugeField::from_openqcd_file(std::path::Path::new("cnfg/Em1Per_n1"), false).unwrap();
    if action == "generate" {
        sources::generate(&gf, begin, n);
        return;
    }
    if action == "vectors" {
        sources::from_vectors(&gf, &args[5], begin, n);
        return;
    }
    let count = number(5, n);
    assert!(count > 0 && begin + count <= n && count % WIDTH == 0);
    let csw = std::env::var("BI_CSW").map_or(1.769, |s| s.parse().unwrap());
    let clock = Instant::now();
    let op = DiracOp::new(&gf, mass, csw);
    let common = clock.elapsed().as_secs_f64();
    if action == "verify" {
        let mut worst = 0f64;
        for start in (begin..begin + count).step_by(WIDTH) {
            let x = read_all(&op.lat, start..start + WIDTH);
            let b = read_all(&op.lat, start + n..start + n + WIDTH);
            for (i, (x, b)) in x.iter().zip(&b).enumerate() {
                let error = true_rel_residual(&op, x, b);
                assert!(error.is_finite() && error <= 1e-10, "input {}: {error}", start + i);
                worst = worst.max(error);
            }
        }
        println!("VERIFIED n={n} worst={worst:.6e}");
        return;
    }
    assert_eq!(action, "duet");
    let mut policy = Policy::for_mass(mass);
    policy.depth = number(6, policy.depth);
    let cpus = cpus();
    if let Ok(sync) = std::env::var("BI_SYNC") {
        let path = std::path::Path::new(&sync);
        std::fs::write(path.join(begin.to_string()), b"").unwrap();
        let limit = Instant::now();
        while !path.join("go").exists() {
            assert!(limit.elapsed().as_secs() < 300, "start timeout");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    let clock = Instant::now();
    let mut solver = Solver::new(&op, &cpus, policy).expect("unsupported processor or lattice split");
    let build = clock.elapsed().as_secs_f64();
    let (mut solve, mut steps, mut corrections, mut worst) = (0.0, 0, 0, 0f64);
    let (mut steps_s, mut defect_s, mut copy_s) = (0.0, 0.0, 0.0);
    let mut tiles = Vec::new();
    for start in (begin..begin + count).step_by(WIDTH) {
        let b = read_all(&op.lat, start + n..start + n + WIDTH);
        let clock = Instant::now();
        let (x, info) = solver.solve(&b, 1e-10);
        let seconds = clock.elapsed().as_secs_f64();
        assert!(info.converged && info.worst <= 1e-10, "{info:?}");
        solve += seconds;
        tiles.push(format!("{seconds:.6}:{}", info.steps));
        steps += info.steps;
        corrections += info.corrections;
        worst = worst.max(info.worst);
        steps_s += info.steps_s;
        defect_s += info.defect_s;
        copy_s += info.copy_s;
        if std::env::var("BI_DELIVER").as_deref() == Ok("1") {
            std::thread::scope(|s| {
                for (j, u) in x.iter().enumerate() {
                    let lat = &op.lat;
                    s.spawn(move || write_answer(lat, start + j, u));
                }
            });
        }
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let peak = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    let peak = peak.split_whitespace().nth(1).unwrap();
    println!(
        "RESULT action=duet cpus={} start={begin} n={count} mass={mass} csw={csw} depth={} policy={},{},{},{} common_s={common:.6} build_s={build:.6} solve_s={:.6} steps={steps} corrections={corrections} steps_s={steps_s:.6} defect_s={defect_s:.6} copy_s={copy_s:.6} tiles={} peak_kib={peak} worst={worst:.6e}",
        cpus.len(), policy.depth, policy.a, policy.rate[0], policy.rate[1], policy.reach, build + solve, tiles.join(",")
    );
}
