//! Repeat a 21 x 21 table with reproducible data or an exported configuration.
use bismuth::complex::{meson_correlators_low_memory, MesonOp};
use std::io::{BufReader, Read, Write};
use std::time::Instant;

pub(super) fn run(args: &[String]) {
    run_with(args, meson_correlators_low_memory)
}

type Z = [f64; 2];
pub(super) fn run_with(
    args: &[String],
    mut compute: impl FnMut(usize, &[MesonOp<'_>], &[MesonOp<'_>], &[Z], &[Z], &mut Vec<Z>, &mut [Z]),
) {
    assert!(
        (3..=4).contains(&args.len()),
        "--meson N REPEATS RESULT [INPUT]"
    );
    let n: usize = args[0].parse().unwrap();
    let reps: usize = args[1].parse().unwrap();
    assert!(n > 0 && n % 2 == 0 && reps > 0);
    let nn = n.checked_mul(n).unwrap();
    let mut file = args
        .get(3)
        .map(|p| BufReader::new(std::fs::File::open(p).unwrap()));
    let mut seed = 0x1265ab97u64;
    let mut value = || {
        if let Some(f) = file.as_mut() {
            let mut bytes = [0; 8];
            f.read_exact(&mut bytes).unwrap();
            let x = f64::from_le_bytes(bytes);
            assert!(x.is_finite());
            x
        } else {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64) * 2f64.powi(-52) - 1.
        }
    };
    let mut matrix = |m| (0..m).map(|_| [value(), value()]).collect::<Vec<_>>();
    let (forward, reverse) = (matrix(nn), matrix(nn));
    let dense: Vec<_> = (0..28).map(|_| matrix(nn / 4)).collect();
    let diag: Vec<_> = (0..14)
        .map(|_| (0..n).map(|_| value()).collect::<Vec<_>>())
        .collect();
    if let Some(mut f) = file {
        assert_eq!(f.read(&mut [0]).unwrap(), 0, "unexpected trailing input");
    }
    let ops = |side: usize| {
        let start = side * 14;
        diag[7 * side..7 * side + 7]
            .iter()
            .map(|d| MesonOp::Diagonal(d))
            .chain(dense[start..start + 7].iter().map(|m| MesonOp::Paired(m)))
            .chain(
                dense[start + 7..start + 14]
                    .iter()
                    .map(|m| MesonOp::Cross(m)),
            )
            .collect::<Vec<_>>()
    };
    let (sink, source) = (ops(0), ops(1));
    let mut out = [[0.; 2]; 441];
    let mut work = Vec::new();
    let mut result = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])
        .unwrap();
    println!("side,iteration,ms,scratch_bytes,peak_kib");
    let mut first = out;
    for i in 0..=reps {
        out.fill([f64::NAN; 2]);
        let start = Instant::now();
        compute(n, &sink, &source, &forward, &reverse, &mut work, &mut out);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        assert!(out.as_flattened().iter().all(|v| v.is_finite()));
        if i == 0 {
            first = out;
        } else {
            assert_eq!(out, first, "unstable table");
        }
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let peak = status
            .lines()
            .find(|line| line.starts_with("VmHWM:"))
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or("");
        println!("{n},{i},{ms:.3},{},{peak}", work.capacity() * 16);
    }
    for v in out.as_flattened() {
        result.write_all(&v.to_le_bytes()).unwrap();
    }
}
