//! 4D Wilson-Clover Dirac operator, gauge fields, and multi-RHS solvers.
//! Conventions match openQCD 2.4.3 (chiral gamma basis, anti-periodic time BC).

pub mod gauge;
pub mod clover;
pub mod op;
pub mod mrhs;
pub mod solver;
mod fast;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod duet;
pub mod mg;
pub mod distill;

pub type C64 = [f64; 2];
pub type Su3 = [[C64; 3]; 3];

/// Temporal boundary condition matching openQCD 2.4.3 (`AntiPeriodic` = bc 3 w/ anti-periodic t; `Open` = bc 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryCond { AntiPeriodic, Open }

#[inline(always)]
pub fn cmul(a: C64, b: C64) -> C64 { [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]] }
#[inline(always)]
pub fn cconj(a: C64) -> C64 { [a[0], -a[1]] }
#[inline(always)]
pub fn cadd(a: C64, b: C64) -> C64 { [a[0] + b[0], a[1] + b[1]] }
#[inline(always)]
pub fn csub(a: C64, b: C64) -> C64 { [a[0] - b[0], a[1] - b[1]] }

pub fn su3_mul(a: &Su3, b: &Su3) -> Su3 {
    let mut c = [[[0.0; 2]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = [0.0; 2];
            for k in 0..3 { s = cadd(s, cmul(a[i][k], b[k][j])); }
            c[i][j] = s;
        }
    }
    c
}

pub fn su3_dag(a: &Su3) -> Su3 {
    let mut d = [[[0.0; 2]; 3]; 3];
    for i in 0..3 { for j in 0..3 { d[i][j] = cconj(a[j][i]); } }
    d
}

/// Compress SU(3) matrix (det = +1) to first two rows (12 f64s).
#[inline(always)]
pub fn su3_pack12(u: &Su3) -> [f64; 12] {
    [u[0][0][0], u[0][0][1], u[0][1][0], u[0][1][1], u[0][2][0], u[0][2][1],
     u[1][0][0], u[1][0][1], u[1][1][0], u[1][1][1], u[1][2][0], u[1][2][1]]
}

/// Reconstruct full SU(3) matrix from 12-float (2-row) form via row2 = (row0 x row1)*.
#[inline(always)]
pub fn su3_unpack12(p: &[f64; 12]) -> Su3 {
    let r0 = [[p[0], p[1]], [p[2], p[3]], [p[4], p[5]]];
    let r1 = [[p[6], p[7]], [p[8], p[9]], [p[10], p[11]]];
    let r2 = [
        cconj(csub(cmul(r0[1], r1[2]), cmul(r0[2], r1[1]))),
        cconj(csub(cmul(r0[2], r1[0]), cmul(r0[0], r1[2]))),
        cconj(csub(cmul(r0[0], r1[1]), cmul(r0[1], r1[0]))),
    ];
    [r0, r1, r2]
}

/// Project near-SU(3) 3x3 matrix back to exact SU(3) (Gram-Schmidt + cross product).
pub fn su3_project(mut u: Su3) -> Su3 {
    let n0 = u[0].iter().map(|c| c[0]*c[0] + c[1]*c[1]).sum::<f64>().sqrt();
    for c in &mut u[0] { c[0] /= n0; c[1] /= n0; }
    let mut dot = [0.0; 2];
    for j in 0..3 { dot = cadd(dot, cmul(cconj(u[0][j]), u[1][j])); }
    for j in 0..3 { u[1][j] = csub(u[1][j], cmul(dot, u[0][j])); }
    let n1 = u[1].iter().map(|c| c[0]*c[0] + c[1]*c[1]).sum::<f64>().sqrt();
    for c in &mut u[1] { c[0] /= n1; c[1] /= n1; }
    su3_unpack12(&su3_pack12(&u))
}

#[derive(Clone, Debug)]
pub struct Lattice {
    pub dims: [usize; 4], // [Lt, Lx, Ly, Lz], all even >= 2
    pub vol: usize,
    pub half: usize,
    pub fwd: Vec<[usize; 4]>, // [eo_idx][mu] -> opposite-parity eo_idx
    pub bwd: Vec<[usize; 4]>,
    pub eo_of_lex: Vec<usize>, // lex -> parity * half + eo_idx
    pub lex_of_eo: Vec<usize>, // parity * half + eo_idx -> lex
}

impl Lattice {
    pub fn new(dims: [usize; 4]) -> Self {
        for &d in &dims { assert!(d >= 2 && d % 2 == 0, "lattice dims must be even >= 2"); }
        let vol = dims[0] * dims[1] * dims[2] * dims[3];
        let half = vol / 2;
        let (mut eo_of_lex, mut lex_of_eo) = (vec![0; vol], vec![0; vol]);
        let mut cnt = [0usize; 2];
        for t in 0..dims[0] { for z in 0..dims[3] { for y in 0..dims[2] { for x in 0..dims[1] {
            let lex = ((t * dims[1] + x) * dims[2] + y) * dims[3] + z;
            let p = (t + x + y + z) & 1;
            let id = p * half + cnt[p];
            eo_of_lex[lex] = id;
            lex_of_eo[id] = lex;
            cnt[p] += 1;
        }}}}
        let (mut fwd, mut bwd) = (vec![[0; 4]; vol], vec![[0; 4]; vol]);
        for id in 0..vol {
            let c = Self::coords_of(dims, lex_of_eo[id]);
            for mu in 0..4 {
                let (mut cf, mut cb) = (c, c);
                cf[mu] = (c[mu] + 1) % dims[mu];
                cb[mu] = (c[mu] + dims[mu] - 1) % dims[mu];
                fwd[id][mu] = eo_of_lex[Self::lex_of(dims, cf)] % half;
                bwd[id][mu] = eo_of_lex[Self::lex_of(dims, cb)] % half;
            }
        }
        Self { dims, vol, half, fwd, bwd, eo_of_lex, lex_of_eo }
    }
    #[inline(always)]
    pub fn lex_of(d: [usize; 4], c: [usize; 4]) -> usize { ((c[0]*d[1] + c[1])*d[2] + c[2])*d[3] + c[3] }
    #[inline(always)]
    pub fn coords_of(d: [usize; 4], lex: usize) -> [usize; 4] {
        let z = lex % d[3]; let r = lex / d[3];
        let y = r % d[2]; let r = r / d[2];
        [r / d[1], r % d[1], y, z]
    }
    #[inline(always)]
    pub fn t_of(&self, id: usize) -> usize { self.lex_of_eo[id] / (self.dims[1]*self.dims[2]*self.dims[3]) }
}

pub struct GaugeField {
    pub lat: Lattice,
    /// Periodic U_mu(x) in SU(3) (det=+1), indexed [id * 4 + mu] where id = parity*half + eo.
    pub links: Vec<Su3>,
}

impl GaugeField {
    pub fn unit(lat: Lattice) -> Self {
        let id_mat = [[[1.0,0.0],[0.0,0.0],[0.0,0.0]],[[0.0,0.0],[1.0,0.0],[0.0,0.0]],[[0.0,0.0],[0.0,0.0],[1.0,0.0]]];
        let links = vec![id_mat; lat.vol * 4];
        Self { lat, links }
    }
    #[inline(always)]
    pub fn link(&self, id: usize, mu: usize) -> &Su3 { &self.links[id * 4 + mu] }
    #[inline(always)]
    pub fn step(&self, id: usize, mu: usize, fwd: bool) -> usize {
        let opp = (1 - id / self.lat.half) * self.lat.half;
        opp + if fwd { self.lat.fwd[id][mu] } else { self.lat.bwd[id][mu] }
    }
    /// Average plaquette Re Tr(P_{mu nu}) / 3 across all 6*V plaquettes.
    pub fn avg_plaquette(&self) -> f64 {
        let mut sum = 0.0;
        for id in 0..self.lat.vol {
            for mu in 0..4 { for nu in (mu + 1)..4 {
                let x_mu = self.step(id, mu, true);
                let x_nu = self.step(id, nu, true);
                let p = su3_mul(&su3_mul(self.link(id, mu), self.link(x_mu, nu)),
                                &su3_mul(&su3_dag(self.link(x_nu, mu)), &su3_dag(self.link(id, nu))));
                sum += (p[0][0][0] + p[1][1][0] + p[2][2][0]) / 3.0;
            }}
        }
        sum / (6.0 * self.lat.vol as f64)
    }
}
