//! check_laph: independent verification of a LapH basis file written by laph.
//! Shares no code with laph and does not use bismuth: it has its own openQCD reader (with plaquette
//! checksum), its own APE smearing with a differently computed SU(3) projection (polar factor by a
//! 3x3 Hermitian Jacobi eigendecomposition, det phase removal, right-multiplied Cabibbo-Marinari sweeps),
//! its own coordinate-based Laplacian, and its own linear algebra.
//!
//!   check_laph <config> <n> <N_v> <basis> [threads] [deflated_slices]
//!       per slice: max ||(-Lap) v - lambda v||, max |lambda - .evals|, ordering, max |V^+V - 1|, and (on
//!       deflated_slices evenly spaced slices, default all) a deflated re-search: Lanczos (300 steps, full
//!       reorthogonalisation, random start) on P(-Lap)P with P = 1 - V V^+; its lowest Ritz value must not
//!       lie below lambda_{N_v}, otherwise an eigenvalue was missed.
//!   check_laph --dense <config> <n> <N_v> <basis> <t>
//!       dense Hermitian reference on one slice (n = 8): Householder tridiagonalisation and Sturm-sequence
//!       bisection for the lowest N_v + 10 eigenvalues, plus the Sturm count below (lam_Nv + lam_Nv+1)/2.
//! Env LAPH_APE_STEPS / LAPH_APE_ALPHA (default 20 / 0.5) must match the generator run.

use std::io::Read;
use std::os::unix::fs::FileExt;

type Z = (f64, f64);
type Mat = [[Z; 3]; 3];

#[inline(always)]
fn zm(a: Z, b: Z) -> Z { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
#[inline(always)]
fn za(a: Z, b: Z) -> Z { (a.0 + b.0, a.1 + b.1) }
#[inline(always)]
fn zs(a: Z, b: Z) -> Z { (a.0 - b.0, a.1 - b.1) }
#[inline(always)]
fn zc(a: Z) -> Z { (a.0, -a.1) }
#[inline(always)]
fn zn(a: Z) -> f64 { a.0 * a.0 + a.1 * a.1 }
const Z0: Z = (0.0, 0.0);
const MZ: Mat = [[Z0; 3]; 3];
fn eye() -> Mat { let mut m = MZ; for i in 0..3 { m[i][i] = (1.0, 0.0); } m }
fn mm(a: &Mat, b: &Mat) -> Mat {
    let mut c = MZ;
    for i in 0..3 { for j in 0..3 { for k in 0..3 { c[i][j] = za(c[i][j], zm(a[i][k], b[k][j])); } } }
    c
}
fn dg(a: &Mat) -> Mat { let mut c = MZ; for i in 0..3 { for j in 0..3 { c[i][j] = zc(a[j][i]); } } c }
fn det(a: &Mat) -> Z {
    let c0 = zs(zm(a[1][1], a[2][2]), zm(a[1][2], a[2][1]));
    let c1 = zs(zm(a[1][2], a[2][0]), zm(a[1][0], a[2][2]));
    let c2 = zs(zm(a[1][0], a[2][1]), zm(a[1][1], a[2][0]));
    za(za(zm(a[0][0], c0), zm(a[0][1], c1)), zm(a[0][2], c2))
}
fn fro(a: &Mat) -> f64 { a.iter().flatten().map(|z| zn(*z)).sum::<f64>().sqrt() }
fn msub(a: &Mat, b: &Mat) -> Mat { let mut c = MZ; for i in 0..3 { for j in 0..3 { c[i][j] = zs(a[i][j], b[i][j]); } } c }

/// Hermitian 3x3 Jacobi: returns (eigenvalues, V) with H = V diag(s) V^+.
fn jacobi3(h: &Mat) -> ([f64; 3], Mat) {
    let mut a = *h;
    let mut v = eye();
    for _ in 0..60 {
        let off = zn(a[0][1]) + zn(a[0][2]) + zn(a[1][2]);
        let sc = a[0][0].0.abs() + a[1][1].0.abs() + a[2][2].0.abs();
        if off <= 1e-34 * sc * sc { break; }
        for &(p, q) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let r = zn(a[p][q]).sqrt();
            if r == 0.0 { continue; }
            let e = (a[p][q].0 / r, a[p][q].1 / r);
            let th = 0.5 * (2.0 * r).atan2(a[q][q].0 - a[p][p].0);
            let (c, s) = (th.cos(), th.sin());
            // J = D R, D = diag(1, conj(e)) on (p, q), R = [[c, s], [-s, c]]
            let mut j = eye();
            j[p][p] = (c, 0.0);
            j[p][q] = (s, 0.0);
            j[q][p] = zm(zc(e), (-s, 0.0));
            j[q][q] = zm(zc(e), (c, 0.0));
            a = mm(&dg(&j), &mm(&a, &j));
            v = mm(&v, &j);
        }
    }
    ([a[0][0].0, a[1][1].0, a[2][2].0], v)
}

/// argmax_{X in SU(3)} Re tr(X^+ W).
fn project(w: &Mat) -> Mat {
    let (s, v) = jacobi3(&mm(&dg(w), w));
    let mut d = MZ;
    for i in 0..3 { d[i][i] = (1.0 / s[i].sqrt(), 0.0); }
    let mut x = mm(w, &mm(&v, &mm(&d, &dg(&v))));
    let dt = det(&x);
    let ph = -dt.1.atan2(dt.0) / 3.0;
    for r in x.iter_mut() { for z in r.iter_mut() { *z = zm(*z, (ph.cos(), ph.sin())); } }
    let mut b = mm(&dg(&x), w); // objective Re tr(G^+ B) for X <- X G, then B <- G^+ B
    for _ in 0..2000 {
        let mut dev = 0.0f64;
        for &(i, j) in &[(1usize, 2usize), (0, 2), (0, 1)] {
            let p = b[i][i].0 + b[j][j].0;
            let q = b[i][i].1 - b[j][j].1;
            let r = b[i][j].0 - b[j][i].0;
            let t = b[i][j].1 + b[j][i].1;
            let nr = (p * p + q * q + r * r + t * t).sqrt();
            if nr == 0.0 { continue; }
            let (p, q, r, t) = (p / nr, q / nr, r / nr, t / nr);
            dev = dev.max(q * q + r * r + t * t + if p < 0.0 { 1.0 } else { 0.0 });
            let mut g = eye();
            g[i][i] = (p, q);
            g[i][j] = (r, t);
            g[j][i] = (-r, t);
            g[j][j] = (p, -q);
            x = mm(&x, &g);
            b = mm(&dg(&g), &b);
        }
        if dev < 1e-30 { break; }
    }
    x
}

struct Field {
    dims: [usize; 4],
    u: Vec<Mat>, // u[lex * 4 + mu], lex = ((x0 N1 + x1) N2 + x2) N3 + x3
}
fn read_openqcd(path: &str) -> Field {
    let mut f = std::io::BufReader::new(std::fs::File::open(path).expect("open config"));
    let mut h = [0u8; 24];
    f.read_exact(&mut h).unwrap();
    let mut dims = [0usize; 4];
    for m in 0..4 { dims[m] = i32::from_le_bytes(h[4 * m..4 * m + 4].try_into().unwrap()) as usize; }
    let plaq = f64::from_le_bytes(h[16..24].try_into().unwrap());
    let vol: usize = dims.iter().product();
    let lex = |c: [usize; 4]| ((c[0] * dims[1] + c[1]) * dims[2] + c[2]) * dims[3] + c[3];
    let mut u = vec![MZ; vol * 4];
    let mut buf = vec![0u8; 8 * 144];
    for x0 in 0..dims[0] { for x1 in 0..dims[1] { for x2 in 0..dims[2] { for x3 in 0..dims[3] {
        if (x0 + x1 + x2 + x3) % 2 == 0 { continue; }
        f.read_exact(&mut buf).unwrap();
        let c = [x0, x1, x2, x3];
        for mu in 0..4 {
            let mut cb = c;
            cb[mu] = (c[mu] + dims[mu] - 1) % dims[mu];
            for (slot, site) in [(2 * mu, lex(c)), (2 * mu + 1, lex(cb))] {
                let mut m = MZ;
                for i in 0..3 { for j in 0..3 {
                    let o = slot * 144 + (i * 3 + j) * 16;
                    m[i][j] = (f64::from_le_bytes(buf[o..o + 8].try_into().unwrap()),
                               f64::from_le_bytes(buf[o + 8..o + 16].try_into().unwrap()));
                }}
                u[site * 4 + mu] = m;
            }
        }
    }}}}
    assert_eq!(f.read(&mut [0u8; 1]).unwrap(), 0, "trailing bytes");
    // plaquette checksum: openQCD sum Re tr P / (6 V), periodic
    let mut s = 0.0;
    for x0 in 0..dims[0] { for x1 in 0..dims[1] { for x2 in 0..dims[2] { for x3 in 0..dims[3] {
        let c = [x0, x1, x2, x3];
        for mu in 0..4 { for nu in mu + 1..4 {
            let (mut cm, mut cn) = (c, c);
            cm[mu] = (c[mu] + 1) % dims[mu];
            cn[nu] = (c[nu] + 1) % dims[nu];
            let p = mm(&mm(&u[lex(c) * 4 + mu], &u[lex(cm) * 4 + nu]), &mm(&dg(&u[lex(cn) * 4 + mu]), &dg(&u[lex(c) * 4 + nu])));
            s += p[0][0].0 + p[1][1].0 + p[2][2].0;
        }}
    }}}}
    let mine = s / (6.0 * vol as f64);
    assert!((mine - plaq).abs() < 1e-10, "plaquette checksum mismatch {mine} vs {plaq}");
    eprintln!("check: read {path} dims {dims:?} plaquette {mine:.12} (header {plaq:.12})");
    Field { dims, u }
}

/// Smeared spatial links of slice t: out[s][k], s = (x n + y) n + z, k = 0, 1, 2 <-> mu = 1, 2, 3.
/// Returns also the worst stationarity and unitarity defects of the projections.
fn smear_slice(fd: &Field, t: usize, steps: usize, alpha: f64) -> (Vec<[Mat; 3]>, f64, f64) {
    let n = fd.dims[1];
    let lex = |x: usize, y: usize, z: usize| ((t * n + x) * n + y) * n + z;
    let idx = |c: [usize; 3]| (c[0] * n + c[1]) * n + c[2];
    let mut u = vec![[MZ; 3]; n * n * n];
    for x in 0..n { for y in 0..n { for z in 0..n {
        for k in 0..3 { u[idx([x, y, z])][k] = fd.u[lex(x, y, z) * 4 + k + 1]; }
    }}}
    let (mut stat, mut unit) = (0.0f64, 0.0f64);
    for _ in 0..steps {
        let mut nu = u.clone();
        for x in 0..n { for y in 0..n { for z in 0..n {
            let c = [x, y, z];
            let sh = |c: [usize; 3], d: usize, s: isize| { let mut o = c; o[d] = ((c[d] as isize + s).rem_euclid(n as isize)) as usize; o };
            for k in 0..3 {
                let mut w = u[idx(c)][k];
                for j in 0..3 {
                    if j == k { continue; }
                    let up = mm(&mm(&u[idx(c)][j], &u[idx(sh(c, j, 1))][k]), &dg(&u[idx(sh(c, k, 1))][j]));
                    let cm = sh(c, j, -1);
                    let dn = mm(&mm(&dg(&u[idx(cm)][j]), &u[idx(cm)][k]), &u[idx(sh(cm, k, 1))][j]);
                    for a in 0..3 { for b in 0..3 {
                        w[a][b] = za(w[a][b], ((up[a][b].0 + dn[a][b].0) * alpha, (up[a][b].1 + dn[a][b].1) * alpha));
                    }}
                }
                let xp = project(&w);
                let m = mm(&dg(&xp), &w);
                let mut ah = msub(&m, &dg(&m));
                let tr = za(za(ah[0][0], ah[1][1]), ah[2][2]);
                for i in 0..3 { ah[i][i] = zs(ah[i][i], (tr.0 / 3.0, tr.1 / 3.0)); }
                stat = stat.max(fro(&ah) / fro(&w));
                let dd = det(&xp);
                unit = unit.max(fro(&msub(&mm(&dg(&xp), &xp), &eye())).max(zn(zs(dd, (1.0, 0.0))).sqrt()));
                nu[idx(c)][k] = xp;
            }
        }}}
        u = nu;
    }
    (u, stat, unit)
}

/// out = (-Lap) v, v[s * 3 + a].
fn lap(u: &[[Mat; 3]], n: usize, v: &[Z], out: &mut [Z]) {
    for x in 0..n { for y in 0..n { for z in 0..n {
        let c = [x, y, z];
        let s = (x * n + y) * n + z;
        let mut o = [Z0; 3];
        for a in 0..3 { o[a] = (6.0 * v[s * 3 + a].0, 6.0 * v[s * 3 + a].1); }
        for k in 0..3 {
            let mut f = c;
            f[k] = (c[k] + 1) % n;
            let mut b = c;
            b[k] = (c[k] + n - 1) % n;
            let sf = (f[0] * n + f[1]) * n + f[2];
            let sb = (b[0] * n + b[1]) * n + b[2];
            for a in 0..3 { for bb in 0..3 {
                o[a] = zs(o[a], zm(u[s][k][a][bb], v[sf * 3 + bb]));
                o[a] = zs(o[a], zm(zc(u[sb][k][bb][a]), v[sb * 3 + bb]));
            }}
        }
        out[s * 3..s * 3 + 3].copy_from_slice(&o);
    }}}
}

fn dotc(a: &[Z], b: &[Z]) -> Z {
    let (mut r, mut i) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b) { r += x.0 * y.0 + x.1 * y.1; i += x.0 * y.1 - x.1 * y.0; }
    (r, i)
}
fn axpy(a: Z, x: &[Z], y: &mut [Z]) { for (p, q) in x.iter().zip(y.iter_mut()) { *q = za(*q, zm(a, *p)); } }
fn norm(a: &[Z]) -> f64 { a.iter().map(|z| zn(*z)).sum::<f64>().sqrt() }

/// Sturm count: number of eigenvalues of the real symmetric tridiagonal (d, e) below sigma.
fn sturm(d: &[f64], e: &[f64], sigma: f64) -> usize {
    let mut cnt = 0;
    let mut q = 1.0;
    for i in 0..d.len() {
        let e2 = if i == 0 { 0.0 } else { e[i - 1] * e[i - 1] };
        q = d[i] - sigma - if i == 0 { 0.0 } else { e2 / q };
        if q == 0.0 { q = -1e-300; }
        if q < 0.0 { cnt += 1; }
    }
    cnt
}
/// The j-th smallest eigenvalue (0-based) of a tridiagonal by bisection.
fn bisect(d: &[f64], e: &[f64], j: usize) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..d.len() {
        let r = (if i > 0 { e[i - 1].abs() } else { 0.0 }) + (if i + 1 < d.len() { e[i].abs() } else { 0.0 });
        lo = lo.min(d[i] - r);
        hi = hi.max(d[i] + r);
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi { break; }
        if sturm(d, e, mid) > j { hi = mid; } else { lo = mid; }
    }
    0.5 * (lo + hi)
}

struct Rand(u64);
impl Rand {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

fn read_slice(path: &str, t: usize, nv: usize, nn: usize) -> Vec<Vec<Z>> {
    let f = std::fs::File::open(path).expect("open basis");
    let mut bytes = vec![0u8; nv * nn * 16];
    f.read_exact_at(&mut bytes, (t * nv * nn * 16) as u64).expect("basis file too short");
    (0..nv).map(|i| (0..nn).map(|e| {
        let o = (i * nn + e) * 16;
        (f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()), f64::from_le_bytes(bytes[o + 8..o + 16].try_into().unwrap()))
    }).collect()).collect()
}

fn env_or<T: std::str::FromStr>(name: &str, d: T) -> T {
    std::env::var(name).ok().map(|s| s.parse().ok().expect("bad env")).unwrap_or(d)
}

struct SliceReport {
    t: usize,
    maxres: f64,
    maxdev: f64,
    order_ok: bool,
    ortho: f64,
    lam_lo: f64,
    lam_hi: f64,
    defl: Option<(f64, f64)>,
    stat: f64,
    unit: f64,
}

fn check_slice(fd: &Field, n: usize, nv: usize, basis: &str, evals: &[f64], t: usize, deflate: bool, steps: usize, alpha: f64) -> SliceReport {
    let nn = 3 * n * n * n;
    let (u, stat, unit) = smear_slice(fd, t, steps, alpha);
    let v = read_slice(basis, t, nv, nn);
    let mut w = vec![Z0; nn];
    let (mut maxres, mut maxdev) = (0.0f64, 0.0f64);
    let mut lams = vec![0.0; nv];
    for i in 0..nv {
        lap(&u, n, &v[i], &mut w);
        let th = dotc(&v[i], &w).0 / dotc(&v[i], &v[i]).0;
        let r: f64 = v[i].iter().zip(&w).map(|(a, b)| zn(zs(*b, (th * a.0, th * a.1)))).sum::<f64>().sqrt();
        maxres = maxres.max(r);
        maxdev = maxdev.max((th - evals[i]).abs());
        lams[i] = th;
    }
    let order_ok = lams.windows(2).all(|p| p[0] <= p[1] + 1e-12);
    let mut ortho = 0.0f64;
    for i in 0..nv { for j in i..nv {
        let mut d = dotc(&v[i], &v[j]);
        if i == j { d.0 -= 1.0; }
        ortho = ortho.max(zn(d).sqrt());
    }}
    let defl = if deflate {
        // Lanczos on P(-Lap)P, P = 1 - V V^+, random start in range(P), full reorthogonalisation.
        let m = 300;
        let mut rng = Rand(0x9E3779B97F4A7C15 ^ (t as u64 + 1) * 0x2545F4914F6CDD1D);
        let proj = |x: &mut Vec<Z>| { for _ in 0..2 { for vi in &v { let c = dotc(vi, x); axpy((-c.0, -c.1), vi, x); } } };
        let mut q: Vec<Vec<Z>> = Vec::with_capacity(m + 1);
        let mut x: Vec<Z> = (0..nn).map(|_| (rng.next(), rng.next())).collect();
        proj(&mut x);
        let nx = norm(&x);
        x.iter_mut().for_each(|z| { z.0 /= nx; z.1 /= nx; });
        q.push(x);
        let (mut al, mut be) = (Vec::new(), Vec::new());
        for j in 0..m {
            let mut y = vec![Z0; nn];
            lap(&u, n, &q[j], &mut y);
            proj(&mut y);
            let a = dotc(&q[j], &y).0;
            al.push(a);
            for _ in 0..2 { for qi in &q { let c = dotc(qi, &y); axpy((-c.0, -c.1), qi, &mut y); } }
            proj(&mut y);
            let b = norm(&y);
            be.push(b);
            y.iter_mut().for_each(|z| { z.0 /= b; z.1 /= b; });
            q.push(y);
        }
        let mu = bisect(&al, &be[..m - 1], 0);
        // Ritz vector of the lowest value by inverse iteration on T, explicit residual of P(-Lap)P.
        let mut yv = vec![1.0; m];
        for _ in 0..3 {
            // solve (T - mu - eps) z = yv by Thomas algorithm
            let sh = mu - 1e-10;
            let mut c = vec![0.0; m];
            let mut dd = vec![0.0; m];
            let mut bb = yv.clone();
            dd[0] = al[0] - sh;
            for i in 1..m {
                let l = be[i - 1] / dd[i - 1];
                c[i] = l;
                dd[i] = al[i] - sh - l * be[i - 1];
                bb[i] -= l * bb[i - 1];
            }
            let mut z = vec![0.0; m];
            z[m - 1] = bb[m - 1] / dd[m - 1];
            for i in (0..m - 1).rev() { z[i] = (bb[i] - be[i] * z[i + 1]) / dd[i]; }
            let nz = z.iter().map(|a| a * a).sum::<f64>().sqrt();
            yv = z.iter().map(|a| a / nz).collect();
        }
        let mut rv = vec![Z0; nn];
        for i in 0..m { axpy((yv[i], 0.0), &q[i], &mut rv); }
        let nr = norm(&rv);
        rv.iter_mut().for_each(|z| { z.0 /= nr; z.1 /= nr; });
        let mut y = vec![Z0; nn];
        lap(&u, n, &rv, &mut y);
        proj(&mut y);
        let th = dotc(&rv, &y).0;
        let r = y.iter().zip(&rv).map(|(a, b)| zn(zs(*a, (th * b.0, th * b.1)))).sum::<f64>().sqrt();
        Some((th, r))
    } else { None };
    SliceReport { t, maxres, maxdev, order_ok, ortho, lam_lo: lams[0], lam_hi: lams[nv - 1], defl, stat, unit }
}

fn dense(fd: &Field, n: usize, nv: usize, basis: &str, t: usize, steps: usize, alpha: f64) {
    let nn = 3 * n * n * n;
    assert!(nn <= 3 * 12 * 12 * 12, "dense mode is meant for n <= 12");
    let (u, _, _) = smear_slice(fd, t, steps, alpha);
    // Build the dense matrix column by column from the sparse operator.
    let mut a = vec![Z0; nn * nn]; // a[r * nn + c]
    let mut e = vec![Z0; nn];
    let mut col = vec![Z0; nn];
    for c in 0..nn {
        e.iter_mut().for_each(|z| *z = Z0);
        e[c] = (1.0, 0.0);
        lap(&u, n, &e, &mut col);
        for r in 0..nn { a[r * nn + c] = col[r]; }
    }
    let mut herm = 0.0f64;
    for r in 0..nn { for c in 0..nn { herm = herm.max(zn(zs(a[r * nn + c], zc(a[c * nn + r]))).sqrt()); } }
    // Householder tridiagonalisation (unblocked), off-diagonal moduli kept.
    let mut d = vec![0.0; nn];
    let mut off = vec![0.0; nn];
    let mut p = vec![Z0; nn];
    for k in 0..nn - 1 {
        let m = nn - k - 1;
        let x: Vec<Z> = (0..m).map(|i| a[(k + 1 + i) * nn + k]).collect();
        let xn = x.iter().map(|z| zn(*z)).sum::<f64>().sqrt();
        if m == 1 || xn == 0.0 { off[k] = xn; continue; }
        let ax = zn(x[0]).sqrt();
        let ph = if ax > 0.0 { (x[0].0 / ax, x[0].1 / ax) } else { (1.0, 0.0) };
        let mut v = x.clone();
        v[0] = za(v[0], (ph.0 * xn, ph.1 * xn)); // v = x + e^{i arg x0} |x| e1
        let tau = 2.0 / v.iter().map(|z| zn(*z)).sum::<f64>();
        off[k] = xn;
        let o = k + 1;
        for i in 0..m {
            let mut s = Z0;
            for j in 0..m { s = za(s, zm(a[(o + i) * nn + o + j], v[j])); }
            p[i] = (tau * s.0, tau * s.1);
        }
        let vp: f64 = (0..m).map(|i| v[i].0 * p[i].0 + v[i].1 * p[i].1).sum();
        let kk = 0.5 * tau * vp;
        for i in 0..m { p[i] = zs(p[i], (kk * v[i].0, kk * v[i].1)); }
        for i in 0..m { for j in 0..m {
            let r = (o + i) * nn + o + j;
            a[r] = zs(a[r], za(zm(v[i], zc(p[j])), zm(p[i], zc(v[j]))));
        }}
    }
    for i in 0..nn { d[i] = a[i * nn + i].0; }
    let want = (nv + 10).min(nn);
    let ref_ev: Vec<f64> = (0..want).map(|j| bisect(&d, &off[..nn - 1], j)).collect();
    // compare with the basis file's .evals and with Rayleigh quotients of the stored vectors
    let txt = std::fs::read_to_string(format!("{basis}.evals")).expect("evals");
    let gen: Vec<f64> = txt.lines().filter_map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f[0].parse::<usize>().ok()? == t { f[2].parse().ok() } else { None }
    }).collect();
    assert_eq!(gen.len(), nv);
    let maxd = (0..nv).map(|i| (gen[i] - ref_ev[i]).abs()).fold(0.0, f64::max);
    let mid = 0.5 * (ref_ev[nv - 1] + ref_ev[nv]);
    let cnt = sturm(&d, &off[..nn - 1], mid);
    println!("dense t={t} dim={nn}: hermiticity {herm:.1e}; Sturm/bisection lowest {want}: lam0 {:.12} lam{} {:.12} lam{} {:.12}",
             ref_ev[0], nv - 1, ref_ev[nv - 1], nv, ref_ev[nv]);
    println!("dense t={t}: max |lam_gen - lam_dense| over {nv} = {maxd:.3e}; Sturm count below (lam{}+lam{})/2 = {cnt} (expect {nv})",
             nv - 1, nv);
    let ok = maxd < 1e-9 && cnt == nv;
    println!("{} dense check", if ok { "PASS" } else { "FAIL" });
    if !ok { std::process::exit(1); }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = env_or("LAPH_APE_STEPS", 20);
    let alpha: f64 = env_or("LAPH_APE_ALPHA", 0.5);
    if args.len() == 7 && args[1] == "--dense" {
        let n: usize = args[3].parse().unwrap();
        let fd = read_openqcd(&args[2]);
        assert_eq!(fd.dims, [2 * n, n, n, n]);
        dense(&fd, n, args[4].parse().unwrap(), &args[5], args[6].parse().unwrap(), steps, alpha);
        return;
    }
    if args.len() < 5 || args.len() > 7 {
        eprintln!("usage: check_laph <config> <n> <N_v> <basis> [threads] [deflated_slices]\n       check_laph --dense <config> <n> <N_v> <basis> <t>");
        std::process::exit(2);
    }
    let n: usize = args[2].parse().unwrap();
    let nv: usize = args[3].parse().unwrap();
    let basis = &args[4];
    let threads: usize = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(8).clamp(1, 16);
    let lt = 2 * n;
    let ndefl: usize = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(lt).min(lt);
    let fd = read_openqcd(&args[1]);
    assert_eq!(fd.dims, [lt, n, n, n]);
    let nn = 3 * n * n * n;
    assert_eq!(std::fs::metadata(basis).unwrap().len(), (lt * nv * nn * 16) as u64, "basis file size");
    let txt = std::fs::read_to_string(format!("{basis}.evals")).expect("evals file");
    let mut evals = vec![vec![f64::NAN; nv]; lt];
    for l in txt.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        let (t, i): (usize, usize) = (f[0].parse().unwrap(), f[1].parse().unwrap());
        evals[t][i] = f[2].parse().unwrap();
    }
    let defl: Vec<bool> = (0..lt).map(|t| ndefl > 0 && (0..ndefl).any(|j| j * lt / ndefl == t)).collect();
    eprintln!("check: N_v={nv} APE steps={steps} alpha={alpha} threads={threads} deflated re-search on {ndefl} slices");
    let next = std::sync::atomic::AtomicUsize::new(0);
    let reps = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let t = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if t >= lt { break; }
                let r = check_slice(&fd, n, nv, basis, &evals[t], t, defl[t], steps, alpha);
                let dtxt = match r.defl { Some((mu, res)) => format!(" deflated-min {mu:.10} (res {res:.1e}) gap-to-lam{} {:+.3e}", nv - 1, mu - r.lam_hi), None => String::new() };
                eprintln!("t {:2}: maxres {:.2e} |dlam| {:.1e} ordered {} ortho {:.2e} lam [{:.8}, {:.8}] proj stat {:.1e} unit {:.1e}{dtxt}",
                          r.t, r.maxres, r.maxdev, r.order_ok, r.ortho, r.lam_lo, r.lam_hi, r.stat, r.unit);
                reps.lock().unwrap().push(r);
            });
        }
    });
    let reps = reps.into_inner().unwrap();
    let maxres = reps.iter().map(|r| r.maxres).fold(0.0, f64::max);
    let maxdev = reps.iter().map(|r| r.maxdev).fold(0.0, f64::max);
    let ortho = reps.iter().map(|r| r.ortho).fold(0.0, f64::max);
    let ordered = reps.iter().all(|r| r.order_ok);
    let mingap = reps.iter().filter_map(|r| r.defl.map(|(mu, _)| mu - r.lam_hi)).fold(f64::INFINITY, f64::min);
    let maxdres = reps.iter().filter_map(|r| r.defl.map(|(_, x)| x)).fold(0.0, f64::max);
    let stat = reps.iter().map(|r| r.stat).fold(0.0, f64::max);
    let unit = reps.iter().map(|r| r.unit).fold(0.0, f64::max);
    let lo = reps.iter().map(|r| r.lam_lo).fold(f64::INFINITY, f64::min);
    let hi = reps.iter().map(|r| r.lam_hi).fold(0.0, f64::max);
    println!("SUMMARY slices {lt}: max residual {maxres:.3e}, max |lambda - evals| {maxdev:.1e}, ordered {ordered}, max ortho err {ortho:.3e}");
    println!("SUMMARY eigenvalue range [{lo:.10}, {hi:.10}]; projection stationarity {stat:.1e}, unitarity {unit:.1e}");
    if ndefl > 0 {
        println!("SUMMARY deflated re-search on {ndefl} slices: min (lowest eigenvalue of P(-Lap)P - lambda_{}) = {mingap:+.3e}, its residual <= {maxdres:.1e}", nv - 1);
    }
    let ok = maxres <= 1e-8 && maxdev <= 1e-9 && ordered && ortho <= 1e-12 && (ndefl == 0 || mingap >= -1e-9);
    println!("{}", if ok { "PASS" } else { "FAIL" });
    if !ok { std::process::exit(1); }
}
