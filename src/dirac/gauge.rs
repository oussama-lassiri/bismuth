//! Thermalized SU(3) gauge generation, local gauge transformations, and 12-float link packing.

use super::{cadd, cmul, su3_dag, su3_mul, su3_pack12, su3_project, C64, GaugeField, Lattice, Su3};

use std::convert::TryInto;

pub struct Rng(pub u64);

impl Rng {
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0.wrapping_add(0x9e3779b97f4a7c15);
        self.0 = x;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    #[inline(always)]
    pub fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) }
    #[inline(always)]
    pub fn sym(&mut self) -> f64 { 2.0 * self.f64() - 1.0 }
}

/// Random SU(3) matrix near identity (step size `eps`); `eps >= 2.0` gives rough SU(3).
pub fn su3_near_id(rng: &mut Rng, eps: f64) -> Su3 {
    let mut u = [[[0.0; 2]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            u[i][j] = [if i == j { 1.0 } else { 0.0 } + eps * rng.sym(), eps * rng.sym()];
        }
    }
    su3_project(u)
}

/// Generate a random local SU(3) gauge transformation field g(x) indexed by checkerboard id.
pub fn random_gauge_transform(vol: usize, seed: u64) -> Vec<Su3> {
    let mut rng = Rng(seed);
    (0..vol).map(|_| su3_near_id(&mut rng, 2.5)).collect()
}

impl GaugeField {
    /// Apply local gauge transformation: U'_mu(x) = g(x) U_mu(x) g^\dagger(x + mu).
    pub fn gauge_transform(&self, g: &[Su3]) -> Self {
        let _timer = crate::monitor::enter("gauge.gauge_transform");
        assert_eq!(g.len(), self.lat.vol);
        let mut links = Vec::with_capacity(self.links.len());
        for id in 0..self.lat.vol {
            for mu in 0..4 {
                let (fwd, link) = (self.step(id, mu, true), self.link(id, mu));
                // At an open boundary there is no link: its zeros stay, since no SU(3) matrix is next to them.
                if link.iter().flatten().flatten().all(|&v| v == 0.0) { links.push(*link); continue }
                let u = su3_mul(&su3_mul(&g[id], link), &su3_dag(&g[fwd]));
                links.push(su3_project(u));
            }
        }
        Self { lat: self.lat.clone(), links }
    }

    /// Wilson-action Metropolis thermalization producing realistic rough SU(3) fields (<P> ~ 0.55-0.65).
    pub fn thermalized(lat: Lattice, beta: f64, sweeps: usize, seed: u64) -> Self {
        let _timer = crate::monitor::enter("gauge.thermalized");
        let mut rng = Rng(seed);
        let mut gf = Self::unit(lat);
        // Warm start with moderate roughness, then equilibrate with Wilson Metropolis hits.
        for u in &mut gf.links { *u = su3_near_id(&mut rng, 0.55); }
        let eps = if beta > 5.0 { 0.28 } else { 0.45 };
        for _ in 0..sweeps {
            for id in 0..gf.lat.vol {
                for mu in 0..4 {
                    let mut st = [[[0.0; 2]; 3]; 3];
                    let x_mu = gf.step(id, mu, true);
                    for nu in 0..4 {
                        if nu == mu { continue; }
                        let x_nu = gf.step(id, nu, true);
                        let s1 = su3_mul(&su3_mul(gf.link(x_mu, nu), &su3_dag(gf.link(x_nu, mu))),
                                         &su3_dag(gf.link(id, nu)));
                        let x_mn = gf.step(id, nu, false);
                        let x_mu_mn = gf.step(x_mu, nu, false);
                        let s2 = su3_mul(&su3_mul(&su3_dag(gf.link(x_mu_mn, nu)), &su3_dag(gf.link(x_mn, mu))),
                                         gf.link(x_mn, nu));
                        for i in 0..3 { for j in 0..3 { st[i][j] = cadd(st[i][j], cadd(s1[i][j], s2[i][j])); } }
                    }
                    let mut u = *gf.link(id, mu);
                    let mut tr_old = re_tr_mul(&u, &st);
                    for _ in 0..4 {
                        let cand = su3_mul(&su3_near_id(&mut rng, eps), &u);
                        let tr_new = re_tr_mul(&cand, &st);
                        let ds = -(beta / 3.0) * (tr_new - tr_old);
                        if ds <= 0.0 || rng.f64() < (-ds).exp() {
                            u = cand;
                            tr_old = tr_new;
                        }
                    }
                    gf.links[id * 4 + mu] = su3_project(u);
                }
            }
        }
        gf
    }

    pub fn pack12_f64(&self) -> Vec<[f64; 12]> { self.links.iter().map(su3_pack12).collect() }
    pub fn pack12_f32(&self) -> Vec<[f32; 12]> {
        self.links.iter().map(|u| {
            let p = su3_pack12(u);
            core::array::from_fn(|i| p[i] as f32)
        }).collect()
    }

    /// Average plaquette in openQCD 2.4.3 `archive.c` convention: sum Re Tr(P) / (6*V).
    /// Under `open_bc` (bc=0), temporal plaquettes at t = Lt-1 are omitted (`3*(1 - 1/(2*Lt))` for unit gauge).
    pub fn openqcd_plaq(&self, open_bc: bool) -> f64 {
        let _timer = crate::monitor::enter("gauge.openqcd_plaq");
        let lt = self.lat.dims[0];
        let (mut sum, mut comp) = (0.0, 0.0);
        for id in 0..self.lat.vol {
            let t = self.lat.t_of(id);
            for mu in 0..4 {
                if open_bc && mu == 0 && t == lt - 1 { continue; }
                let xm = self.step(id, mu, true);
                for nu in (mu + 1)..4 {
                    let xn = self.step(id, nu, true);
                    let p = su3_mul(&su3_mul(self.link(id, mu), self.link(xm, nu)),
                                    &su3_mul(&su3_dag(self.link(xn, mu)), &su3_dag(self.link(id, nu))));
                    let y = (p[0][0][0] + p[1][1][0] + p[2][2][0]) - comp;
                    let s = sum + y; comp = (s - sum) - y; sum = s;
                }
            }
        }
        sum / (6.0 * self.lat.vol as f64)
    }

    /// Write gauge field in exact openQCD 2.4.3 Type-2 universal little-endian binary format (`export_cnfg`).
    pub fn to_openqcd_file(&self, path: &std::path::Path, open_bc: bool) -> std::io::Result<()> {
        let _timer = crate::monitor::enter("gauge.to_openqcd_file");
        use std::io::{BufWriter, Write};
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        let d = self.lat.dims;
        for &n in &d { w.write_all(&(n as i32).to_le_bytes())?; }
        w.write_all(&self.openqcd_plaq(open_bc).to_le_bytes())?;
        let zero: Su3 = [[[0.0; 2]; 3]; 3];
        let mut buf = [0u8; 18 * 8];
        for t in 0..d[0] { for x in 0..d[1] { for y in 0..d[2] { for z in 0..d[3] {
            if ((t + x + y + z) & 1) == 0 { continue; }
            let id = self.lat.eo_of_lex[Lattice::lex_of(d, [t, x, y, z])];
            for mu in 0..4 {
                let nb = self.step(id, mu, false);
                let u_fwd = if open_bc && mu == 0 && t == d[0] - 1 { &zero } else { self.link(id, mu) };
                let u_bwd = if open_bc && mu == 0 && t == 0 { &zero } else { self.link(nb, mu) };
                for u in [u_fwd, u_bwd] {
                    for i in 0..3 { for j in 0..3 {
                        let o = (i * 3 + j) * 16;
                        buf[o..o + 8].copy_from_slice(&u[i][j][0].to_le_bytes());
                        buf[o + 8..o + 16].copy_from_slice(&u[i][j][1].to_le_bytes());
                    }}
                    w.write_all(&buf)?;
                }
            }
        }}}}
        w.flush()
    }

    /// Read gauge field from exact openQCD 2.4.3 Type-2 universal little-endian binary format (`import_cnfg`).
    pub fn from_openqcd_file(path: &std::path::Path, open_bc: bool) -> std::io::Result<Self> {
        let _timer = crate::monitor::enter("gauge.from_openqcd_file");
        use std::io::{BufReader, Error, ErrorKind, Read};
        let file = std::fs::File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut r = BufReader::new(file);
        let mut hdr = [0u8; 24];
        r.read_exact(&mut hdr)?;
        let mut dims = [0usize; 4];
        for mu in 0..4 {
            let n = i32::from_le_bytes(hdr[mu * 4..mu * 4 + 4].try_into().unwrap());
            if n < 2 || (n & 1) != 0 { return Err(Error::new(ErrorKind::InvalidData, "invalid openQCD lattice dims")); }
            dims[mu] = n as usize;
        }
        let vol = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "openQCD lattice volume overflow"))?;
        let expect_bytes = (vol / 2).checked_mul(8 * 18 * 8).and_then(|b| (b as u64).checked_add(24))
            .ok_or_else(|| Error::new(ErrorKind::InvalidData, "openQCD file size overflow"))?;
        if file_len != expect_bytes { return Err(Error::new(ErrorKind::InvalidData, "openQCD file size mismatch")); }
        let file_plaq = f64::from_le_bytes(hdr[16..24].try_into().unwrap());
        if !file_plaq.is_finite() { return Err(Error::new(ErrorKind::InvalidData, "non-finite openQCD plaquette")); }
        let lat = Lattice::new(dims);
        let mut gf = Self::unit(lat);
        let mut buf = [0u8; 18 * 8];
        let mut read_su3 = |rd: &mut BufReader<std::fs::File>, expect_zero: bool| -> std::io::Result<Su3> {
            rd.read_exact(&mut buf)?;
            let mut u = [[[0.0; 2]; 3]; 3];
            for i in 0..3 { for j in 0..3 {
                let o = (i * 3 + j) * 16;
                u[i][j][0] = f64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
                u[i][j][1] = f64::from_le_bytes(buf[o + 8..o + 16].try_into().unwrap());
                if !u[i][j][0].is_finite() || !u[i][j][1].is_finite() { return Err(Error::new(ErrorKind::InvalidData, "non-finite link")); }
            }}
            if expect_zero {
                let n2: f64 = u.iter().flatten().map(|z| z[0]*z[0] + z[1]*z[1]).sum();
                if n2 > 1e-24 { return Err(Error::new(ErrorKind::InvalidData, "non-zero open-BC wrap link")); }
            } else {
                let p = su3_mul(&su3_dag(&u), &u);
                let mut err = 0.0f64;
                for i in 0..3 { for j in 0..3 {
                    let dr = p[i][j][0] - if i == j { 1.0 } else { 0.0 };
                    err = err.max(dr.hypot(p[i][j][1]));
                }}
                let r2 = super::su3_project(u)[2];
                for j in 0..3 { err = err.max((u[2][j][0] - r2[j][0]).hypot(u[2][j][1] - r2[j][1])); }
                if err > 1e-10 { return Err(Error::new(ErrorKind::InvalidData, "non-SU(3) link")); }
            }
            Ok(u)
        };
        for t in 0..dims[0] { for x in 0..dims[1] { for y in 0..dims[2] { for z in 0..dims[3] {
            if ((t + x + y + z) & 1) == 0 { continue; }
            let id = gf.lat.eo_of_lex[Lattice::lex_of(dims, [t, x, y, z])];
            for mu in 0..4 {
                let nb = gf.step(id, mu, false);
                gf.links[id * 4 + mu] = read_su3(&mut r, open_bc && mu == 0 && t == dims[0] - 1)?;
                gf.links[nb * 4 + mu] = read_su3(&mut r, open_bc && mu == 0 && t == 0)?;
            }
        }}}}
        if r.read(&mut [0u8; 1])? != 0 { return Err(Error::new(ErrorKind::InvalidData, "trailing bytes in openQCD file")); }
        let calc_plaq = gf.openqcd_plaq(open_bc);
        if (calc_plaq - file_plaq).abs() > 1e-10 { return Err(Error::new(ErrorKind::InvalidData, "openQCD plaquette checksum mismatch")); }
        Ok(gf)
    }
}

#[inline(always)]
fn re_tr_mul(u: &Su3, st: &Su3) -> f64 {
    let mut s = 0.0;
    for i in 0..3 { for k in 0..3 { let p: C64 = cmul(u[i][k], st[k][i]); s += p[0]; } }
    s
}
