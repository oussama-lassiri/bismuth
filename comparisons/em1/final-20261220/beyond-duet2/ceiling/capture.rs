//! capture GAUGE mass csw a k spin pairs_list   (BASIS = LapH file, T0 = source slice)
//! How much of Duet2's remaining error lies in the space of the 200 smooth vectors per time slice (times spin)?
//! Exact arithmetic: run the recurrence to 1e-13 for the reference, stop early at the listed pair counts,
//! and project the full-lattice error on the first 25/50/100/200 vectors of every slice.
use bismuth::dirac::{op::{DiracOp, Spinor}, GaugeField};
use std::os::unix::fs::FileExt;
fn flat(v: &[Spinor]) -> &[f64] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f64, v.len() * 24) } }
fn flat_mut(v: &mut [Spinor]) -> &mut [f64] { unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut f64, v.len() * 24) } }
fn axpy(c: f64, x: &[Spinor], y: &mut [Spinor]) { for (y, x) in flat_mut(y).iter_mut().zip(flat(x)) { *y += c * x; } }
fn norm2(x: &[Spinor]) -> f64 { flat(x).iter().map(|v| v * v).sum() }
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mass, csw, wa) = (a[1].parse::<f64>().unwrap(), a[2].parse::<f64>().unwrap(), a[3].parse::<f64>().unwrap());
    let (k, spin): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let stops: Vec<usize> = a[6].split(',').map(|v| v.parse().unwrap()).collect();
    let gf = GaugeField::from_openqcd_file(std::path::Path::new(&a[0]), false).unwrap();
    let op = DiracOp::new(&gf, mass, csw);
    let (h, d) = (op.lat.half, op.lat.dims);
    let v3 = d[1] * d[2] * d[3];
    let t0: usize = std::env::var("T0").map_or(24, |v| v.parse().unwrap());
    let f = std::fs::File::open(std::env::var("BASIS").unwrap()).unwrap();
    let col = v3 * 3 * 16;
    let mut buf = vec![0u8; col];
    f.read_exact_at(&mut buf, (t0 * 200 * col + k * col) as u64).unwrap();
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
    let (mut t1, mut t2, mut t3) = (zero(), zero(), zero());
    let mut kk = |x: &[Spinor], y: &mut [Spinor]| {
        op.apply_schur_ee(x, &mut t3, &mut t1, &mut t2);
        op.apply_clover(0, true, &t3, y);
        for (o, i) in flat_mut(y).iter_mut().zip(flat(x)) { *o = i - *o; }
    };
    // S = b; S <- b + K(aKS + (1-a)S); x = (1 + aK) S, after `it` rounds = 2*it+1 applications of K.
    let last = 90usize;
    let mut s = b.clone();
    let (mut u, mut w) = (zero(), zero());
    let mut snaps: Vec<(usize, Vec<Spinor>)> = vec![];
    for it in 0..=last {
        kk(&s, &mut u);
        if stops.contains(&it) || it == last {
            let mut x = s.clone();
            axpy(wa, &u, &mut x);
            let mut xf = vec![[[[0.0f64; 2]; 3]; 4]; op.lat.vol];
            let mut tmp = zero();
            op.eo_reconstruct_x(&full[h..], &x, &mut xf, &mut tmp);
            snaps.push((it, xf));
        }
        let mut m = s.clone();
        for v in flat_mut(&mut m) { *v *= 1.0 - wa; }
        axpy(wa, &u, &mut m);
        kk(&m, &mut w);
        s = b.clone();
        axpy(1.0, &w, &mut s);
    }
    let (_, xref) = snaps.pop().unwrap();
    // vectors to analyse: the solution itself, then each early error
    let mut items: Vec<(String, Vec<Spinor>)> = vec![("solution".into(), xref.clone())];
    for (it, x) in snaps {
        let mut e = xref.clone();
        for (e, x) in flat_mut(&mut e).iter_mut().zip(flat(&x)) { *e -= x; }
        items.push((format!("error after {} K", 2 * it + 1), e));
    }
    let cuts = [25usize, 50, 100, 200];
    let mut got = vec![[0.0f64; 4]; items.len()];
    let mut vecs = vec![0u8; 200 * col];
    for t in 0..d[0] {
        f.read_exact_at(&mut vecs, (t * 200 * col) as u64).unwrap();
        let vf: Vec<f64> = vecs.chunks_exact(8).map(|z| f64::from_le_bytes(z.try_into().unwrap())).collect();
        for (n, (_, e)) in items.iter().enumerate() {
            for j in 0..200 {
                let v = &vf[j * v3 * 6..(j + 1) * v3 * 6];
                let mut acc = [[0.0f64; 2]; 4];
                for i in 0..v3 {
                    let site = &e[op.lat.eo_of_lex[t * v3 + i]];
                    for sp in 0..4 { for c in 0..3 {
                        let (vr, vi) = (v[(i * 3 + c) * 2], v[(i * 3 + c) * 2 + 1]);
                        acc[sp][0] += vr * site[sp][c][0] + vi * site[sp][c][1];
                        acc[sp][1] += vr * site[sp][c][1] - vi * site[sp][c][0];
                    }}
                }
                let p: f64 = acc.iter().map(|z| z[0] * z[0] + z[1] * z[1]).sum();
                for (q, &cut) in cuts.iter().enumerate() { if j < cut { got[n][q] += p; } }
            }
        }
    }
    for (n, (name, e)) in items.iter().enumerate() {
        let tot = norm2(e);
        println!("CAPTURE k {k} spin {spin} {name}: norm {:.3e} | share of squared norm inside the smooth space, first 25/50/100/200 vectors per slice: {:.4} {:.4} {:.4} {:.4}",
            tot.sqrt(), got[n][0] / tot, got[n][1] / tot, got[n][2] / tot, got[n][3] / tot);
    }
}
