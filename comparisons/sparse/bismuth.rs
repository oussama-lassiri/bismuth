//! Times `Csr::solve` on MatrixMarket files, or converts them for the C++ programs: `bismuth convert a.mtx ...`.
//! The converted file `a.csr` holds n and the number of entries (u64), row starts and columns (i32), values (f64).
use bismuth::{iterative::Settings, sparse::Csr};
use std::{fs, time::Instant};

fn read(path: &str) -> Csr<f64> {
    let text = fs::read_to_string(path).unwrap();
    let head = text.lines().next().unwrap().to_lowercase();
    assert!(head.contains("coordinate real"), "{path}: {head}");
    let mut lines = text.lines().filter(|l| !l.starts_with('%') && !l.trim().is_empty());
    let n: usize = lines.next().unwrap().split_whitespace().next().unwrap().parse().unwrap();
    let mut entries = Vec::new();
    for line in lines {
        let mut part = line.split_whitespace();
        let (i, j): (usize, usize) = (part.next().unwrap().parse().unwrap(), part.next().unwrap().parse().unwrap());
        let v: f64 = part.next().unwrap().parse().unwrap();
        entries.push((i - 1, j - 1, v));
        if head.contains("symmetric") && i != j { entries.push((j - 1, i - 1, v)) }
    }
    Csr::from_entries(n, n, &entries).unwrap()
}

fn main() {
    let files: Vec<String> = std::env::args().skip(1).collect();
    if files[0] == "convert" {
        for path in &files[1..] {
            let a = read(path);
            let n = a.shape().0;
            let mut out: Vec<u8> = [n as u64, a.stored() as u64].iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut at = 0i32;
            out.extend(at.to_le_bytes());
            for i in 0..n { at += a.row(i).count() as i32; out.extend(at.to_le_bytes()) }
            for i in 0..n { for (j, _) in a.row(i) { out.extend((j as i32).to_le_bytes()) } }
            for i in 0..n { for (_, v) in a.row(i) { out.extend(v.to_le_bytes()) } }
            fs::write(path.replace(".mtx", ".csr"), out).unwrap();
        }
        return;
    }
    for path in &files {
        let a = read(path);
        let n = a.shape().0;
        let b: Vec<f64> = (0..n as u64).map(|i| (i * 2654435761 % 1000003) as f64 / 500001.5 - 1.0).collect();
        let mut best = f64::INFINITY;
        let mut last = None;
        for _ in 0..5 {
            let t = Instant::now();
            last = Some(a.solve(1, &b, &Settings::default()));
            best = best.min(t.elapsed().as_secs_f64());
            if best > 4.0 { break }
        }
        let (_, report, method) = last.unwrap();
        println!("{path} bismuth {best:.3} s, {} steps, residual {:.1e}, converged {}, {method:?}", report.steps, report.residuals[0], report.converged);
    }
}
