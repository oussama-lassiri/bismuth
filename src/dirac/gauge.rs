//! Thermalized SU(3) gauge generation, local gauge transformations, and 12-float link packing.

use super::{cadd, cmul, su3_dag, su3_mul, su3_pack12, su3_project, C64, GaugeField, Lattice, Su3};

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
        assert_eq!(g.len(), self.lat.vol);
        let mut links = Vec::with_capacity(self.links.len());
        for id in 0..self.lat.vol {
            for mu in 0..4 {
                let fwd = self.step(id, mu, true);
                let u = su3_mul(&su3_mul(&g[id], self.link(id, mu)), &su3_dag(&g[fwd]));
                links.push(su3_project(u));
            }
        }
        Self { lat: self.lat.clone(), links }
    }

    /// Wilson-action Metropolis thermalization producing realistic rough SU(3) fields (<P> ~ 0.55-0.65).
    pub fn thermalized(lat: Lattice, beta: f64, sweeps: usize, seed: u64) -> Self {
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
}

#[inline(always)]
fn re_tr_mul(u: &Su3, st: &Su3) -> f64 {
    let mut s = 0.0;
    for i in 0..3 { for k in 0..3 { let p: C64 = cmul(u[i][k], st[k][i]); s += p[0]; } }
    s
}
