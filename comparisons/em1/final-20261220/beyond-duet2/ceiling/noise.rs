//! noise GAUGE mass csw a cap rate margin eps mode
//! How much rounding can Duet2's correction loop absorb? Exact FP64 defect correction on (1 - K) x = b with Duet2's
//! recurrence, where every application of K is followed by a relative perturbation of each real component,
//! uniform in (-eps, eps). eps = 2.4e-4 is rounding to 16-bit floats once per K. Prints each correction and the
//! number of K applications until the residual is at or below 9e-11.
//! mode: rand | laph:K:SPIN (needs BASIS, optional T0)
use bismuth::dirac::{gauge::Rng, op::{DiracOp, Spinor}, GaugeField};

fn flat(v: &[Spinor]) -> &[f64] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f64, v.len() * 24) } }
fn flat_mut(v: &mut [Spinor]) -> &mut [f64] { unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut f64, v.len() * 24) } }
fn norm(a: &[Spinor]) -> f64 { flat(a).iter().map(|v| v * v).sum::<f64>().sqrt() }
fn axpy(c: f64, x: &[Spinor], y: &mut [Spinor]) { for (y, x) in flat_mut(y).iter_mut().zip(flat(x)) { *y += c * x; } }

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let f = |i: usize| a[i].parse::<f64>().unwrap();
    let (mass, csw, wa, cap, rate, margin, eps) = (f(1), f(2), f(3), f(4) as i64, f(5), f(6), f(7));
    let mode = a[8].clone();
    let gf = GaugeField::from_openqcd_file(std::path::Path::new(&a[0]), false).unwrap();
    let op = DiracOp::new(&gf, mass, csw);
    let h = op.lat.half;
    let zero = || vec![[[[0.0f64; 2]; 3]; 4]; h];
    let (mut t1, mut t2, mut t3) = (zero(), zero(), zero());
    let mut apply = |x: &[Spinor], y: &mut [Spinor]| {
        op.apply_schur_ee(x, &mut t3, &mut t1, &mut t2);
        op.apply_clover(0, true, &t3, y);
    };
    let mut b = zero();
    if mode == "rand" {
        let mut rng = Rng(4711);
        for v in flat_mut(&mut b) { *v = rng.sym(); }
    } else {
        use std::os::unix::fs::FileExt;
        let p: Vec<usize> = mode.split(':').skip(1).map(|v| v.parse().unwrap()).collect();
        let (k, spin) = (p[0], p[1]);
        let d = op.lat.dims;
        let v3 = d[1] * d[2] * d[3];
        let t0: usize = std::env::var("T0").map_or(24, |v| v.parse().unwrap());
        let file = std::fs::File::open(std::env::var("BASIS").unwrap()).unwrap();
        let col = v3 * 3 * 16;
        let mut buf = vec![0u8; col];
        file.read_exact_at(&mut buf, (t0 * 200 * col + k * col) as u64).unwrap();
        let mut full = vec![[[[0.0f64; 2]; 3]; 4]; op.lat.vol];
        for (i, s) in buf.chunks_exact(48).enumerate() {
            let site = &mut full[op.lat.eo_of_lex[t0 * v3 + i]][spin];
            for (c, z) in site.iter_mut().zip(s.chunks_exact(16)) {
                *c = [f64::from_le_bytes(z[..8].try_into().unwrap()), f64::from_le_bytes(z[8..].try_into().unwrap())];
            }
        }
        let mut be = zero();
        let mut tmp = zero();
        op.eo_prepare_rhs(&full, &mut be, &mut tmp);
        op.apply_clover(0, true, &be, &mut b);
    }
    let bn = norm(&b);
    let mut rng = Rng(99);
    // y = K x, then the perturbation
    let mut kk = |x: &[Spinor], y: &mut [Spinor], eps: f64, rng: &mut Rng| {
        apply(x, y);
        if eps == 0.0 { for (o, i) in flat_mut(y).iter_mut().zip(flat(x)) { *o = i - *o; } }
        else { for (o, i) in flat_mut(y).iter_mut().zip(flat(x)) { *o = (i - *o) * (1.0 + eps * rng.sym()); } }
    };
    let stop = 0.9e-10;
    let mut x = zero();
    let mut r = b.clone();
    let (mut total, mut cycle) = (0i64, 0);
    let mut rel = 1.0f64;
    let (mut u, mut w) = (zero(), zero());
    loop {
        cycle += 1;
        if rel <= stop && cycle > 1 { break; }
        if cycle > 20 { println!("STALLED"); break; }
        let pairs = 1.max(cap.min(((rel / stop).ln() / rate + margin).ceil() as i64));
        // S = r; S <- r + K(aKS + (1-a)S), pairs-1 times; x += (1 + aK)S
        let mut s = r.clone();
        for _ in 0..pairs - 1 {
            kk(&s, &mut u, eps, &mut rng);
            let mut m = s.clone();
            for v in flat_mut(&mut m) { *v *= 1.0 - wa; }
            axpy(wa, &u, &mut m);
            kk(&m, &mut w, eps, &mut rng);
            s = r.clone();
            axpy(1.0, &w, &mut s);
        }
        kk(&s, &mut u, eps, &mut rng);
        axpy(1.0, &s, &mut x);
        axpy(wa, &u, &mut x);
        total += 2 * pairs - 1;
        // exact defect r = b - (1 - K) x
        kk(&x, &mut w, 0.0, &mut rng);
        r = b.clone();
        axpy(-1.0, &x, &mut r);
        axpy(1.0, &w, &mut r);
        let now = norm(&r) / bn;
        println!("cycle {cycle} pairs {pairs} K {total} residual {now:.4e} gain {:.1}", rel / now);
        if now >= rel { println!("STALLED"); break; }
        rel = now;
    }
    println!("NOISE eps {eps:e} cap {cap} K {total} corrections {} residual {rel:.3e}", cycle - 1);
}
