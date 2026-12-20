//! Synthetic four-spin related sources on one timeslice. These are smoothed
//! random vectors, not eigenvectors and not a production input set.
use bismuth::dirac::{cadd, cconj, cmul, gauge::Rng, GaugeField, Lattice, C64};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};

pub fn generate(g: &GaugeField, t: usize, n: usize) {
    let lat = &g.lat;
    let v = lat.vol / lat.dims[0];
    assert!(t < lat.dims[0] && n % 4 == 0);
    let mut random = Rng(41832);
    let mut basis: Vec<Vec<[C64; 3]>> = Vec::new();
    for k in 0..n / 4 {
        let mut u: Vec<[C64; 3]> = (0..v)
            .map(|_| std::array::from_fn(|_| [random.sym(), random.sym()]))
            .collect();
        let mut y = u.clone();
        for _ in 0..16 {
            for j in 0..v {
                let id = lat.eo_of_lex[t * v + j];
                let off = if id < lat.half { lat.half } else { 0 };
                y[j] = u[j].map(|z| z.map(|a| 0.5 * a));
                for mu in 1..4 {
                    let f = off + lat.fwd[id][mu];
                    let b = off + lat.bwd[id][mu];
                    let a = g.link(id, mu);
                    let d = g.link(b, mu);
                    for i in 0..3 {
                        for l in 0..3 {
                            let forward = cmul(a[i][l], u[lat.lex_of_eo[f] % v][l]);
                            let back = cmul(cconj(d[l][i]), u[lat.lex_of_eo[b] % v][l]);
                            y[j][i] = cadd(y[j][i], cadd(forward, back).map(|x| x / 12.));
                        }
                    }
                }
            }
            std::mem::swap(&mut y, &mut u);
        }
        for _ in 0..2 {
            for prev in &basis {
                let projection = prev
                    .iter()
                    .flatten()
                    .zip(u.iter().flatten())
                    .fold([0.; 2], |acc, (&a, &b)| cadd(acc, cmul(cconj(a), b)));
                for (x, &a) in u.iter_mut().flatten().zip(prev.iter().flatten()) {
                    *x = bismuth::dirac::csub(*x, cmul(projection, a));
                }
            }
        }
        let norm = u
            .iter()
            .flatten()
            .flatten()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        assert!(norm.is_finite() && norm > 0.);
        for x in u.iter_mut().flatten().flatten() {
            *x /= norm;
        }
        put(lat, t, n, k, &u);
        basis.push(u);
    }
}

/// Inputs from vectors stored one after another as (site, colour, re/im), sites of one
/// slice counted as in openQCD: x slowest, z fastest.
pub fn from_vectors(g: &GaugeField, file: &str, t: usize, n: usize) {
    let v = g.lat.vol / g.lat.dims[0];
    let data = std::fs::read(file).unwrap();
    assert!(t < g.lat.dims[0] && n % 4 == 0 && data.len() == n / 4 * v * 48);
    for (k, one) in data.chunks_exact(v * 48).enumerate() {
        let real = |b: &[u8]| f64::from_le_bytes(b.try_into().unwrap());
        let site = |s: &[u8]| std::array::from_fn(|c| [real(&s[16 * c..][..8]), real(&s[16 * c + 8..][..8])]);
        let u: Vec<[C64; 3]> = one.chunks_exact(48).map(site).collect();
        let norm = u.iter().flatten().flatten().map(|x| x * x).sum::<f64>();
        assert!((norm - 1.0).abs() < 1e-10, "vector {k} is not normalised: {norm}");
        put(&g.lat, t, n, k, &u);
    }
}

/// Write one vector in each of the four spins as inputs `4 k` to `4 k + 3` of `n`.
fn put(lat: &Lattice, t: usize, n: usize, k: usize, u: &[[C64; 3]]) {
    let v = lat.vol / lat.dims[0];
    // Preserve the usual unit header where accurate. Avoid a rounding
    // mismatch on import for much larger slices.
    let mut squared = 0.0;
    let mut lost = 0.0;
    for &value in u.iter().flatten().flatten() {
        let term = value * value - lost;
        let next = squared + term;
        lost = (next - squared) - term;
        squared = next;
    }
    let header = if (squared - 1.0).abs() <= 32.0 * f64::EPSILON {
        1.0
    } else {
        squared
    };
    for spin in 0..4 {
        let path = format!("prop/Em1Per_n1.s{}", n + 4 * k + spin);
        let f = File::create_new(path).unwrap();
        f.set_len((28 + 192 * lat.vol) as u64).unwrap();
        let mut out = BufWriter::new(f);
        for size in lat.dims {
            out.write_all(&(size as i32).to_le_bytes()).unwrap();
        }
        out.write_all(&[0; 4]).unwrap();
        out.write_all(&header.to_le_bytes()).unwrap();
        out.seek(SeekFrom::Start((28 + 192 * t * v) as u64))
            .unwrap();
        for site in u {
            let mut row = [0u8; 192];
            for (dst, x) in row[48 * spin..]
                .chunks_exact_mut(8)
                .zip(site.iter().flatten())
            {
                dst.copy_from_slice(&x.to_le_bytes());
            }
            out.write_all(&row).unwrap();
        }
        out.flush().unwrap();
    }
}
