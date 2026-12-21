//! coherence GAUGE mass csw a n1 n2 bt bx by bz ntrain ntest   (BASIS, T0)
//! Local coherence test. For each input, delta = x(after n2 rounds) - x(after n1 rounds) of Duet2's exact recurrence:
//! a stand-in for the slow error left after n1 rounds. Block-local, chirality-split bases are built from the deltas
//! of `ntrain` inputs; we then ask how much of the delta of other inputs those bases capture.
use bismuth::dirac::{op::{DiracOp, Spinor}, GaugeField, Lattice};
use std::os::unix::fs::FileExt;
fn flat(v: &[Spinor]) -> &[f64] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f64, v.len() * 24) } }
fn flat_mut(v: &mut [Spinor]) -> &mut [f64] { unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut f64, v.len() * 24) } }
fn axpy(c: f64, x: &[Spinor], y: &mut [Spinor]) { for (y, x) in flat_mut(y).iter_mut().zip(flat(x)) { *y += c * x; } }
fn delta(op: &DiracOp, basis: &std::fs::File, t0: usize, k: usize, spin: usize, wa: f64, n1: usize, n2: usize) -> Vec<Spinor> {
    let (h, d) = (op.lat.half, op.lat.dims);
    let v3 = d[1] * d[2] * d[3];
    let col = v3 * 3 * 16;
    let mut buf = vec![0u8; col];
    basis.read_exact_at(&mut buf, (t0 * 200 * col + k * col) as u64).unwrap();
    let zero = || vec![[[[0.0f64; 2]; 3]; 4]; h];
    let mut full = vec![[[[0.0f64; 2]; 3]; 4]; op.lat.vol];
    for (i, s) in buf.chunks_exact(48).enumerate() {
        let site = &mut full[op.lat.eo_of_lex[t0 * v3 + i]][spin];
        for (c, z) in site.iter_mut().zip(s.chunks_exact(16)) {
            *c = [f64::from_le_bytes(z[..8].try_into().unwrap()), f64::from_le_bytes(z[8..].try_into().unwrap())];
        }
    }
    let (mut be, mut tmp, mut b) = (zero(), zero(), zero());
    op.eo_prepare_rhs(&full, &mut be, &mut tmp);
    op.apply_clover(0, true, &be, &mut b);
    drop(full);
    let (mut t1, mut t2, mut t3) = (zero(), zero(), zero());
    let mut kk = |x: &[Spinor], y: &mut [Spinor]| {
        op.apply_schur_ee(x, &mut t3, &mut t1, &mut t2);
        op.apply_clover(0, true, &t3, y);
        for (o, i) in flat_mut(y).iter_mut().zip(flat(x)) { *o = i - *o; }
    };
    let mut s = b.clone();
    let (mut u, mut w) = (zero(), zero());
    let mut first = zero();
    for it in 0..=n2 {
        kk(&s, &mut u);
        if it == n1 || it == n2 {
            let mut x = s.clone();
            axpy(wa, &u, &mut x);
            if it == n1 { first = x; } else {
                axpy(-1.0, &first, &mut x);
                let n = flat(&x).iter().map(|v| v * v).sum::<f64>().sqrt();
                for v in flat_mut(&mut x) { *v /= n; }
                return x;
            }
        }
        let mut m = s.clone();
        for v in flat_mut(&mut m) { *v *= 1.0 - wa; }
        axpy(wa, &u, &mut m);
        kk(&m, &mut w);
        s = b.clone();
        axpy(1.0, &w, &mut s);
    }
    unreachable!()
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mass, csw, wa) = (a[1].parse::<f64>().unwrap(), a[2].parse::<f64>().unwrap(), a[3].parse::<f64>().unwrap());
    let (n1, n2): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let bd: [usize; 4] = std::array::from_fn(|i| a[6 + i].parse().unwrap());
    let (ntrain, ntest): (usize, usize) = (a[10].parse().unwrap(), a[11].parse().unwrap());
    let gf = GaugeField::from_openqcd_file(std::path::Path::new(&a[0]), false).unwrap();
    let op = DiracOp::new(&gf, mass, csw);
    let (h, d) = (op.lat.half, op.lat.dims);
    let t0: usize = std::env::var("T0").map_or(24, |v| v.parse().unwrap());
    let basis = std::fs::File::open(std::env::var("BASIS").unwrap()).unwrap();
    // training inputs spread over vectors and spins; test inputs disjoint from them
    let mut jobs: Vec<(usize, usize)> = (0..ntrain).map(|i| ((i * 12) % 200, i % 4)).collect();
    jobs.extend((0..ntest).map(|i| ((7 + i * 53) % 200, (i + 1) % 4)));
    let threads: usize = std::env::var("THREADS").map_or(8, |v| v.parse().unwrap());
    let mut out: Vec<Option<Vec<Spinor>>> = (0..jobs.len()).map(|_| None).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let res = std::sync::Mutex::new(&mut out);
    std::thread::scope(|sc| { for _ in 0..threads { sc.spawn(|| loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i >= jobs.len() { break; }
        let v = delta(&op, &basis, t0, jobs[i].0, jobs[i].1, wa, n1, n2);
        res.lock().unwrap()[i] = Some(v);
    }); } });
    let vecs: Vec<Vec<Spinor>> = out.into_iter().map(|v| v.unwrap()).collect();
    // block of each even site
    let cd: [usize; 4] = std::array::from_fn(|m| d[m] / bd[m]);
    let nb = cd[0] * cd[1] * cd[2] * cd[3];
    let mut sites: Vec<Vec<usize>> = vec![vec![]; nb];
    for s in 0..h {
        let x = Lattice::coords_of(d, op.lat.lex_of_eo[s]);
        let c: [usize; 4] = std::array::from_fn(|m| x[m] / bd[m]);
        sites[((c[0] * cd[1] + c[1]) * cd[2] + c[2]) * cd[3] + c[3]].push(s);
    }
    // captured[test][n] = squared norm captured by the first n+1 training vectors
    let mut captured = vec![vec![0.0f64; ntrain]; ntest];
    for blk in &sites { for ch in 0..2 {
        let len = blk.len() * 12; // complex numbers as (re, im) pairs: 2 spins x 3 colours per site
        let get = |v: &Vec<Spinor>| -> Vec<f64> {
            let mut o = Vec::with_capacity(len);
            for &s in blk { for sp in 2 * ch..2 * ch + 2 { for c in 0..3 { o.push(v[s][sp][c][0]); o.push(v[s][sp][c][1]); } } }
            o
        };
        let cdot = |x: &[f64], y: &[f64]| -> [f64; 2] {
            let (mut re, mut im) = (0.0, 0.0);
            for (p, q) in x.chunks_exact(2).zip(y.chunks_exact(2)) { re += p[0] * q[0] + p[1] * q[1]; im += p[0] * q[1] - p[1] * q[0]; }
            [re, im]
        };
        let mut q: Vec<Vec<f64>> = vec![];
        let tests: Vec<Vec<f64>> = vecs[ntrain..].iter().map(get).collect();
        for j in 0..ntrain {
            let mut v = get(&vecs[j]);
            for _ in 0..2 { for p in &q {
                let c = cdot(p, &v);
                for (v, p) in v.chunks_exact_mut(2).zip(p.chunks_exact(2)) { v[0] -= c[0] * p[0] - c[1] * p[1]; v[1] -= c[0] * p[1] + c[1] * p[0]; }
            } }
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 1e-14 { for x in &mut v { *x /= n; } } else { for x in &mut v { *x = 0.0; } }
            for (ti, t) in tests.iter().enumerate() { let c = cdot(&v, t); captured[ti][j] += c[0] * c[0] + c[1] * c[1]; }
            q.push(v);
        }
    } }
    let per_block = h * 6 / nb / 1; // complex numbers per chirality per block
    println!("COHERENCE blocks {bd:?} ({nb} blocks, {per_block} numbers per block and chirality) deltas between {} and {} K", 2 * n1 + 1, 2 * n2 + 1);
    for ti in 0..ntest {
        let mut run = 0.0;
        let shares: Vec<String> = (0..ntrain).map(|j| { run += captured[ti][j]; if [1, 2, 4, 8, 12, 16, 20, 24, 32].contains(&(j + 1)) { format!("{}:{:.4}", j + 1, run) } else { String::new() } }).filter(|s| !s.is_empty()).collect();
        println!("  test input k={} spin={}: share captured by first n training vectors  {}", jobs[ntrain + ti].0, jobs[ntrain + ti].1, shares.join("  "));
    }
}
