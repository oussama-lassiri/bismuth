//! Six independent sink times sharing the first table's source bank.
use bismuth::complex::MesonOp::{self, Cross, Diagonal, Paired};
use std::io::{BufReader, Read, Write};
use std::time::Instant;

type Z = [f64; 2];
struct Input {
    f: Vec<Z>,
    r: Vec<Z>,
    blocks: Vec<Vec<Z>>,
    weights: Vec<Vec<f64>>,
}

impl Input {
    fn read(path: &str, n: usize) -> Self {
        let mut file = BufReader::new(std::fs::File::open(path).unwrap());
        let mut value = || {
            let mut buf = [0; 8];
            file.read_exact(&mut buf).unwrap();
            let x = f64::from_le_bytes(buf);
            assert!(x.is_finite());
            x
        };
        let mut matrix = |m| (0..m).map(|_| [value(), value()]).collect();
        let (f, r) = (matrix(n*n), matrix(n*n));
        let blocks = (0..28).map(|_| matrix(n*n/4)).collect();
        let weights = (0..14).map(|_| (0..n).map(|_| value()).collect()).collect();
        assert_eq!(file.read(&mut [0]).unwrap(), 0);
        Self { f, r, blocks, weights }
    }

    fn bank(&self, side: usize) -> Vec<MesonOp<'_>> {
        let (b, d) = (side*14, side*7);
        self.weights[d..d+7].iter().map(|x| Diagonal(x))
            .chain(self.blocks[b..b+7].iter().map(|x| Paired(x)))
            .chain(self.blocks[b+7..b+14].iter().map(|x| Cross(x))).collect()
    }
}

#[cfg(not(vendor))]
pub(super) fn run(args: &[String]) {
    #[cfg(interim)]
    run_with(args, bismuth::complex::meson_correlators);
    #[cfg(not(interim))]
    run_with(args, bismuth::complex::meson_correlators_low_memory);
}

pub(super) fn run_with(args: &[String], mut compute: impl FnMut(
    usize, &[MesonOp<'_>], &[MesonOp<'_>], &[Z], &[Z], &mut Vec<Z>, &mut [Z],
)) {
    let n: usize = args[0].parse().unwrap();
    assert!(n > 0 && n % 2 == 0 && n.checked_mul(n).is_some());
    let reps: usize = args[1].parse().unwrap();
    let data: Vec<_> = (0..6).map(|i| Input::read(&format!("{}.{i}", args[3]), n)).collect();
    let source = data[0].bank(1);
    let sinks: Vec<_> = data.iter().map(|d| d.bank(0)).collect();
    let mut result = std::fs::File::create_new(&args[2]).unwrap();
    let (mut work, mut out) = (Vec::new(), vec![[0.; 2]; 441*6]);
    println!("side,iteration,ms,scratch_bytes,peak_kib");
    let mut first = Vec::new();
    for iter in 0..=reps {
        out.fill([f64::NAN; 2]);
        let start = Instant::now();
        for ((d, sink), table) in data.iter().zip(&sinks).zip(out.chunks_exact_mut(441)) {
            compute(n, sink, &source, &d.f, &d.r, &mut work, table);
        }
        let ms = start.elapsed().as_secs_f64()*1000.;
        assert!(out.as_flattened().iter().all(|v| v.is_finite()));
        if iter == 0 { first.clone_from(&out); } else { assert_eq!(out, first); }
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let peak = status.lines().find(|line| line.starts_with("VmHWM:"))
            .and_then(|line| line.split_whitespace().nth(1)).unwrap_or("");
        println!("{n},{iter},{ms:.3},{},{peak}", work.capacity()*16);
    }
    for v in out.as_flattened() { result.write_all(&v.to_le_bytes()).unwrap(); }
}
