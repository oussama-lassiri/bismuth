//! Reference FP64 4D Wilson-Clover operator and even-odd Schur complement (openQCD 2.4.3 basis).

use super::clover::{build_clover_with_bc, CloverF32, CloverF64};
use super::{cadd, cconj, cmul, csub, su3_unpack12, BoundaryCond, C64, GaugeField, Lattice, Su3};

/// One 4-spinor (4 spins x 3 colors = 12 complex numbers).
pub type Spinor = [[C64; 3]; 4];

pub struct DiracOp {
    pub lat: Lattice,
    pub m0: f64,
    pub c_sw: f64,
    pub links12_f64: Vec<[f64; 12]>,
    pub links12_f32: Vec<[f32; 12]>,
    pub clover_f64: Vec<CloverF64>,
    pub clover_inv_f64: Vec<CloverF64>,
    pub clover_f32: Vec<CloverF32>,
    pub clover_inv_f32: Vec<CloverF32>,
    /// Per-site temporal wrap flags: bit 0 = (t == Lt-1, fwd wrap), bit 1 = (t == 0, bwd wrap).
    pub t_wrap: Vec<u8>,
}

impl DiracOp {
    pub fn new(gf: &GaugeField, m0: f64, c_sw: f64) -> Self {
        Self::new_with_bc(gf, m0, c_sw, BoundaryCond::AntiPeriodic)
    }

    pub fn new_with_bc(gf: &GaugeField, m0: f64, c_sw: f64, bc: BoundaryCond) -> Self {
        let _timer = crate::supervisor::monitor::enter("op.new_with_bc");
        let lt = gf.lat.dims[0];
        if bc == BoundaryCond::Open { assert!(lt >= 4, "Open BC requires Lt >= 4"); }
        let (clover_f64, clover_inv_f64) = build_clover_with_bc(gf, m0, c_sw, bc, 1.0);
        let clover_f32 = clover_f64.iter().map(CloverF64::to_f32).collect();
        let clover_inv_f32 = clover_inv_f64.iter().map(CloverF64::to_f32).collect();
        let t_wrap = (0..gf.lat.vol).map(|id| {
            let t = gf.lat.t_of(id);
            match bc {
                BoundaryCond::AntiPeriodic => ((t == lt - 1) as u8) | (((t == 0) as u8) << 1),
                BoundaryCond::Open => (((t == 0 || t == lt - 1) as u8) << 2) | (((t == lt - 2) as u8) << 3) | (((t == 1) as u8) << 4),
            }
        }).collect();
        Self {
            lat: gf.lat.clone(), m0, c_sw,
            links12_f64: gf.pack12_f64(), links12_f32: gf.pack12_f32(),
            clover_f64, clover_inv_f64, clover_f32, clover_inv_f32, t_wrap,
        }
    }

    /// Apply site-local clover A (or A^{-1}) to one parity half-lattice (`parity`: 0=even, 1=odd).
    pub fn apply_clover(&self, parity: usize, inv: bool, x: &[Spinor], y: &mut [Spinor]) {
        let base = parity * self.lat.half;
        let cl = if inv { &self.clover_inv_f64 } else { &self.clover_f64 };
        for s in 0..self.lat.half { y[s] = clover_site(&cl[base + s], &x[s]); }
    }

    /// Apply Wilson hopping D_{parity_out, 1-parity_out} (factor -1/2 included) to one half-lattice.
    pub fn apply_hop(&self, parity_out: usize, x_in: &[Spinor], y_out: &mut [Spinor]) {
        let half = self.lat.half;
        let base_out = parity_out * half;
        let base_in = (1 - parity_out) * half;
        for s in 0..half {
            let id = base_out + s;
            let wrap = self.t_wrap[id];
            let mut acc = [[[0.0; 2]; 3]; 4];
            for mu in 0..4 {
                // Forward neighbor: -1/2 * bc * U_mu(x) * (1 - gamma_mu) * psi(x + mu)
                let nf = self.lat.fwd[id][mu];
                let u_fwd = su3_unpack12(&self.links12_f64[id * 4 + mu]);
                let bc_f = if (wrap & 4) != 0 || (mu == 0 && (wrap & 8) != 0) { 0.0 } else if mu == 0 && (wrap & 1) != 0 { -1.0 } else { 1.0 };
                let (h0, h1) = proj(&x_in[nf], mu, false);
                let (u0, u1) = (su3_vec(&u_fwd, &h0, bc_f), su3_vec(&u_fwd, &h1, bc_f));
                recon_add(&mut acc, &u0, &u1, mu, false);

                // Backward neighbor: -1/2 * bc * U_mu^\dagger(x - mu) * (1 + gamma_mu) * psi(x - mu)
                let nb = self.lat.bwd[id][mu];
                let u_bwd = su3_unpack12(&self.links12_f64[(base_in + nb) * 4 + mu]);
                let bc_b = if (wrap & 4) != 0 || (mu == 0 && (wrap & 16) != 0) { 0.0 } else if mu == 0 && (wrap & 2) != 0 { -1.0 } else { 1.0 };
                let (h0, h1) = proj(&x_in[nb], mu, true);
                let (u0, u1) = (su3_dag_vec(&u_bwd, &h0, bc_b), su3_dag_vec(&u_bwd, &h1, bc_b));
                recon_add(&mut acc, &u0, &u1, mu, true);
            }
            for sp in 0..4 { for c in 0..3 { y_out[s][sp][c] = [-0.5 * acc[sp][c][0], -0.5 * acc[sp][c][1]]; } }
        }
    }

    /// Apply full Wilson-Clover operator D to [even | odd] spinor field.
    pub fn apply_full(&self, x: &[Spinor], y: &mut [Spinor]) {
        let _timer = crate::supervisor::monitor::enter("op.apply_full");
        let h = self.lat.half;
        let (xe, xo) = x.split_at(h);
        let (ye, yo) = y.split_at_mut(h);
        self.apply_hop(0, xo, ye);
        self.apply_hop(1, xe, yo);
        for s in 0..h {
            let ae = clover_site(&self.clover_f64[s], &xe[s]);
            let ao = clover_site(&self.clover_f64[h + s], &xo[s]);
            for sp in 0..4 { for c in 0..3 {
                ye[s][sp][c] = cadd(ye[s][sp][c], ae[sp][c]);
                yo[s][sp][c] = cadd(yo[s][sp][c], ao[sp][c]);
            }}
        }
    }

    /// Apply even-odd Schur complement D_hat_ee = A_ee - D_eo A_oo^{-1} D_oe.
    pub fn apply_schur_ee(&self, xe: &[Spinor], ye: &mut [Spinor], tmp_o: &mut [Spinor], tmp_o2: &mut [Spinor]) {
        let _timer = crate::supervisor::monitor::enter("op.apply_schur_ee");
        let h = self.lat.half;
        self.apply_hop(1, xe, tmp_o);
        self.apply_clover(1, true, tmp_o, tmp_o2);
        self.apply_hop(0, tmp_o2, ye);
        for s in 0..h {
            let ae = clover_site(&self.clover_f64[s], &xe[s]);
            for sp in 0..4 { for c in 0..3 { ye[s][sp][c] = csub(ae[sp][c], ye[s][sp][c]); } }
        }
    }

    pub fn eo_prepare_rhs(&self, b: &[Spinor], b_tilde_e: &mut [Spinor], tmp_o: &mut [Spinor]) {
        let _timer = crate::supervisor::monitor::enter("op.eo_prepare_rhs");
        let h = self.lat.half;
        self.apply_clover(1, true, &b[h..], tmp_o);
        self.apply_hop(0, tmp_o, b_tilde_e);
        for s in 0..h { for sp in 0..4 { for c in 0..3 { b_tilde_e[s][sp][c] = csub(b[s][sp][c], b_tilde_e[s][sp][c]); } } }
    }

    pub fn eo_reconstruct_x(&self, b_o: &[Spinor], xe: &[Spinor], x_full: &mut [Spinor], tmp_o: &mut [Spinor]) {
        let _timer = crate::supervisor::monitor::enter("op.eo_reconstruct_x");
        let h = self.lat.half;
        x_full[..h].copy_from_slice(xe);
        self.apply_hop(1, xe, tmp_o);
        for s in 0..h { for sp in 0..4 { for c in 0..3 { tmp_o[s][sp][c] = csub(b_o[s][sp][c], tmp_o[s][sp][c]); } } }
        self.apply_clover(1, true, tmp_o, &mut x_full[h..]);
    }
}

#[inline(always)]
pub fn clover_site(cl: &CloverF64, x: &Spinor) -> Spinor {
    let mut y = [[[0.0; 2]; 3]; 4];
    for h in 0..2 {
        let v: [C64; 6] = [x[2*h][0], x[2*h][1], x[2*h][2], x[2*h+1][0], x[2*h+1][1], x[2*h+1][2]];
        let mut o = [[0.0; 2]; 6];
        for i in 0..6 { o[i] = [cl.d[h][i] * v[i][0], cl.d[h][i] * v[i][1]]; }
        let mut idx = 0;
        for r in 0..6 {
            for c in (r + 1)..6 {
                let m = cl.u[h][idx]; idx += 1;
                o[r] = cadd(o[r], cmul(m, v[c]));
                o[c] = cadd(o[c], cmul(cconj(m), v[r]));
            }
        }
        for c in 0..3 { y[2*h][c] = o[c]; y[2*h+1][c] = o[c + 3]; }
    }
    y
}

#[inline(always)]
fn su3_vec(u: &Su3, v: &[C64; 3], s: f64) -> [C64; 3] {
    core::array::from_fn(|i| {
        let r = cadd(cadd(cmul(u[i][0], v[0]), cmul(u[i][1], v[1])), cmul(u[i][2], v[2]));
        [s * r[0], s * r[1]]
    })
}
#[inline(always)]
fn su3_dag_vec(u: &Su3, v: &[C64; 3], s: f64) -> [C64; 3] {
    core::array::from_fn(|i| {
        let r = cadd(cadd(cmul(cconj(u[0][i]), v[0]), cmul(cconj(u[1][i]), v[1])), cmul(cconj(u[2][i]), v[2]));
        [s * r[0], s * r[1]]
    })
}
#[inline(always)] fn mul_i(z: C64) -> C64 { [-z[1], z[0]] }
#[inline(always)] fn mul_ni(z: C64) -> C64 { [z[1], -z[0]] }

/// openQCD chiral spin projection: (1 - gamma_mu) if !plus, (1 + gamma_mu) if plus.
#[inline(always)]
fn proj(p: &Spinor, mu: usize, plus: bool) -> ([C64; 3], [C64; 3]) {
    let (mut h0, mut h1) = ([[0.0; 2]; 3], [[0.0; 2]; 3]);
    for c in 0..3 {
        let (p0, p1, p2, p3) = (p[0][c], p[1][c], p[2][c], p[3][c]);
        match (mu, plus) {
            (0, false) => { h0[c] = cadd(p0, p2); h1[c] = cadd(p1, p3); }
            (0, true)  => { h0[c] = csub(p0, p2); h1[c] = csub(p1, p3); }
            (1, false) => { h0[c] = cadd(p0, mul_i(p3)); h1[c] = cadd(p1, mul_i(p2)); }
            (1, true)  => { h0[c] = csub(p0, mul_i(p3)); h1[c] = csub(p1, mul_i(p2)); }
            (2, false) => { h0[c] = cadd(p0, p3); h1[c] = csub(p1, p2); }
            (2, true)  => { h0[c] = csub(p0, p3); h1[c] = cadd(p1, p2); }
            (3, false) => { h0[c] = cadd(p0, mul_i(p2)); h1[c] = csub(p1, mul_i(p3)); }
            (3, true)  => { h0[c] = csub(p0, mul_i(p2)); h1[c] = cadd(p1, mul_i(p3)); }
            _ => unreachable!(),
        }
    }
    (h0, h1)
}

#[inline(always)]
fn recon_add(a: &mut Spinor, h0: &[C64; 3], h1: &[C64; 3], mu: usize, plus: bool) {
    for c in 0..3 {
        let (x, y) = (h0[c], h1[c]);
        a[0][c] = cadd(a[0][c], x);
        a[1][c] = cadd(a[1][c], y);
        let (s2, s3) = match (mu, plus) {
            (0, false) => (x, y),
            (0, true)  => ([-x[0], -x[1]], [-y[0], -y[1]]),
            (1, false) => (mul_ni(y), mul_ni(x)),
            (1, true)  => (mul_i(y), mul_i(x)),
            (2, false) => ([-y[0], -y[1]], x),
            (2, true)  => (y, [-x[0], -x[1]]),
            (3, false) => (mul_ni(x), mul_i(y)),
            (3, true)  => (mul_i(x), mul_ni(y)),
            _ => unreachable!(),
        };
        a[2][c] = cadd(a[2][c], s2);
        a[3][c] = cadd(a[3][c], s3);
    }
}
