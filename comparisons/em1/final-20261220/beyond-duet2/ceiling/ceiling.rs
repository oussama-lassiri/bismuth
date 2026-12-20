//! ceiling GAUGE mass csw steps mode power hfile
//! Best-possible polynomial convergence for (1 - K) x = b on the even sites, K = A_ee^-1 D_eo A_oo^-1 D_oe.
//! Full GMRES (no restart) gives the smallest residual any polynomial of that degree can reach for this start vector.
//! mode: rand | laph:K:SPIN (needs BASIS, optional T0). power p: start from (1-K)^p b, which removes the slow
//! components (those with 1-K near zero) from the start vector, so the early convergence shows what a perfect
//! removal of slow components could reach.
use bismuth::dirac::{gauge::Rng, op::{DiracOp, Spinor}, GaugeField};
use std::io::Write;

const THREADS: usize = 8;
fn flat(v: &[Spinor]) -> &[f64] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f64, v.len() * 24) } }
fn flat_mut(v: &mut [Spinor]) -> &mut [f64] { unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut f64, v.len() * 24) } }
/// conj(a) . b as (re, im)
fn dot(a: &[Spinor], b: &[Spinor]) -> [f64; 2] {
    let (a, b) = (flat(a), flat(b));
    let n = a.len() / THREADS / 2 * 2 + 2;
    std::thread::scope(|s| {
        let hs: Vec<_> = a.chunks(n).zip(b.chunks(n)).map(|(a, b)| s.spawn(move || {
            let (mut re, mut im) = (0.0, 0.0);
            for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) { re += x[0] * y[0] + x[1] * y[1]; im += x[0] * y[1] - x[1] * y[0]; }
            [re, im]
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).fold([0.0, 0.0], |s, v| [s[0] + v[0], s[1] + v[1]])
    })
}
/// y += c * x, complex c
fn axpy(c: [f64; 2], x: &[Spinor], y: &mut [Spinor]) {
    let (x, y) = (flat(x), flat_mut(y));
    let n = x.len() / THREADS / 2 * 2 + 2;
    std::thread::scope(|s| {
        for (x, y) in x.chunks(n).zip(y.chunks_mut(n)) { s.spawn(move || {
            for (x, y) in x.chunks_exact(2).zip(y.chunks_exact_mut(2)) { y[0] += c[0] * x[0] - c[1] * x[1]; y[1] += c[0] * x[1] + c[1] * x[0]; }
        }); }
    });
}
fn scale(c: f64, y: &mut [Spinor]) { for v in flat_mut(y) { *v *= c; } }

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mass, csw, steps) = (a[1].parse::<f64>().unwrap(), a[2].parse::<f64>().unwrap(), a[3].parse::<usize>().unwrap());
    let (mode, power) = (a[4].clone(), a[5].parse::<usize>().unwrap());
    let gf = GaugeField::from_openqcd_file(std::path::Path::new(&a[0]), false).unwrap();
    let op = DiracOp::new(&gf, mass, csw);
    let h = op.lat.half;
    let zero = || vec![[[[0.0f64; 2]; 3]; 4]; h];
    let (mut t1, mut t2, mut t3) = (zero(), zero(), zero());
    // y = (1 - K) x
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
        let f = std::fs::File::open(std::env::var("BASIS").unwrap()).unwrap();
        let col = v3 * 3 * 16;
        let mut buf = vec![0u8; col];
        f.read_exact_at(&mut buf, (t0 * 200 * col + k * col) as u64).unwrap();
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
    for _ in 0..power {
        let mut y = zero();
        apply(&b, &mut y);
        b = y;
    }
    let beta = dot(&b, &b)[0].sqrt();
    scale(1.0 / beta, &mut b);
    if let Ok(av) = std::env::var("DUET_A") {
        // Duet2's recurrence in exact arithmetic: S = b; S <- b + K(aKS + (1-a)S); x = (1 + aK)S. K y = y - (1-K) y.
        let a: f64 = av.parse().unwrap();
        let mut kk = |x: &[Spinor], y: &mut [Spinor]| { apply(x, y); for (o, i) in flat_mut(y).iter_mut().zip(flat(x)) { *o = i - *o; } };
        let mut s = b.clone();
        let (mut u, mut w) = (zero(), zero());
        for it in 0..=steps / 2 {
            // residual of x = (1 + aK) S: r = b - (1-K) x
            kk(&s, &mut u);
            let mut x = s.clone();
            axpy([a, 0.0], &u, &mut x);
            kk(&x, &mut w);
            let mut r = b.clone();
            axpy([-1.0, 0.0], &x, &mut r);
            axpy([1.0, 0.0], &w, &mut r);
            println!("duet pairs {:3} residual {:.6e}", 2 * it + 1, dot(&r, &r)[0].sqrt());
            // next S = b + K(a u + (1-a) S)
            let mut m = s.clone();
            scale(1.0 - a, &mut m);
            axpy([a, 0.0], &u, &mut m);
            kk(&m, &mut w);
            s = b.clone();
            axpy([1.0, 0.0], &w, &mut s);
        }
        return;
    }
    // Arnoldi with modified Gram-Schmidt, twice (the second pass keeps the basis orthogonal to rounding).
    let mut v: Vec<Vec<Spinor>> = vec![b];
    let mut hm = vec![vec![[0.0f64; 2]; steps]; steps + 1];
    // Givens for the least-squares residual
    let mut r = hm.clone();
    let (mut cs, mut sn) = (vec![0.0f64; steps], vec![[0.0f64; 2]; steps]);
    let mut g = vec![[0.0f64; 2]; steps + 1];
    g[0] = [1.0, 0.0];
    let cmul = |x: [f64; 2], y: [f64; 2]| [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]];
    let conj = |x: [f64; 2]| [x[0], -x[1]];
    let mut hist = vec![1.0f64];
    for j in 0..steps {
        let mut w = zero();
        apply(&v[j], &mut w);
        for _pass in 0..2 {
            for i in 0..=j {
                let c = dot(&v[i], &w);
                hm[i][j] = [hm[i][j][0] + c[0], hm[i][j][1] + c[1]];
                axpy([-c[0], -c[1]], &v[i], &mut w);
            }
        }
        let nw = dot(&w, &w)[0].sqrt();
        hm[j + 1][j] = [nw, 0.0];
        scale(1.0 / nw, &mut w);
        v.push(w);
        for i in 0..=j + 1 { r[i][j] = hm[i][j]; }
        for i in 0..j {
            let (x, y) = (r[i][j], r[i + 1][j]);
            let sx = cmul(sn[i], y);
            r[i][j] = [cs[i] * x[0] + sx[0], cs[i] * x[1] + sx[1]];
            let sy = cmul(conj(sn[i]), x);
            r[i + 1][j] = [cs[i] * y[0] - sy[0], cs[i] * y[1] - sy[1]];
        }
        let (x, y) = (r[j][j], r[j + 1][j]);
        let (ax, ay) = ((x[0] * x[0] + x[1] * x[1]).sqrt(), y[0]);
        let den = (ax * ax + ay * ay).sqrt();
        cs[j] = ax / den;
        // s = (x/|x|) * conj(y) / den, y real here
        sn[j] = if ax > 0.0 { [x[0] / ax * ay / den, x[1] / ax * ay / den] } else { [1.0, 0.0] };
        let sx = cmul(sn[j], y);
        r[j][j] = [cs[j] * x[0] + sx[0], cs[j] * x[1] + sx[1]];
        r[j + 1][j] = [0.0, 0.0];
        let gj = g[j];
        let sg = cmul(conj(sn[j]), gj);
        g[j + 1] = [-sg[0], -sg[1]];
        g[j] = [cs[j] * gj[0], cs[j] * gj[1]];
        let res = (g[j + 1][0] * g[j + 1][0] + g[j + 1][1] * g[j + 1][1]).sqrt();
        hist.push(res);
        println!("step {:3} residual {:.6e}", j + 1, res);
        if res < 1e-13 { break; }
    }
    let n = hist.len() - 1;
    let mut f = std::fs::File::create(&a[6]).unwrap();
    writeln!(f, "{n}").unwrap();
    for i in 0..=n { for j in 0..n { write!(f, "{:.17e} {:.17e} ", hm[i][j][0], hm[i][j][1]).unwrap(); } writeln!(f).unwrap(); }
    // Average decay per step between two residual levels.
    let rate = |hi: f64, lo: f64| {
        let i0 = hist.iter().position(|&x| x <= hi);
        let i1 = hist.iter().position(|&x| x <= lo);
        match (i0, i1) { (Some(i0), Some(i1)) if i1 > i0 => (hist[i0] / hist[i1]).ln() / (i1 - i0) as f64, _ => f64::NAN }
    };
    println!("RATE mode {mode} power {power} steps_to_1e-10 {:?} decay/step 1e-1..1e-4 {:.4} 1e-4..1e-8 {:.4} 1e-2..1e-10 {:.4}",
        hist.iter().position(|&x| x <= 1e-10), rate(1e-1, 1e-4), rate(1e-4, 1e-8), rate(1e-2, 1e-10));
}
