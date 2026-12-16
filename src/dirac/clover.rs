//! Exact openQCD 2.4.3 clover field strength, 72-float chiral 6x6 (+) 6x6 blocks, and 6x6 inverse.

use super::{cadd, cconj, cmul, csub, su3_dag, su3_mul, BoundaryCond, C64, GaugeField, Su3};

/// Compact 72-float Hermitian chiral clover site: two 6x6 Hermitian blocks (spins 0..2 and 2..4).
/// Each half stores 6 real diagonals followed by 15 upper-triangle (r < c) complex pairs (re, im).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CloverF64 {
    pub d: [[f64; 6]; 2],
    pub u: [[[f64; 2]; 15]; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CloverF32 {
    pub d: [[f32; 6]; 2],
    pub u: [[[f32; 2]; 15]; 2],
}

impl CloverF64 {
    pub fn to_f32(&self) -> CloverF32 {
        CloverF32 {
            d: core::array::from_fn(|h| core::array::from_fn(|i| self.d[h][i] as f32)),
            u: core::array::from_fn(|h| core::array::from_fn(|i| [self.u[h][i][0] as f32, self.u[h][i][1] as f32])),
        }
    }
}

/// Oriented 4-plaquette clover field strength F_hat_{mu nu}(x) = (Q_{mu nu} - Q_{mu nu}^H) / 8.
pub fn field_strength(gf: &GaugeField, id: usize, mu: usize, nu: usize) -> Su3 {
    let xm = gf.step(id, mu, true);
    let xn = gf.step(id, nu, true);
    let bm = gf.step(id, mu, false);
    let bn = gf.step(id, nu, false);
    let bmn = gf.step(bm, nu, false);
    let xnbm = gf.step(xn, mu, false);
    let xmbn = gf.step(xm, nu, false);

    let q1 = su3_mul(&su3_mul(gf.link(id, mu), gf.link(xm, nu)), &su3_mul(&su3_dag(gf.link(xn, mu)), &su3_dag(gf.link(id, nu))));
    let q2 = su3_mul(&su3_mul(gf.link(id, nu), &su3_dag(gf.link(xnbm, mu))), &su3_mul(&su3_dag(gf.link(bm, nu)), gf.link(bm, mu)));
    let q3 = su3_mul(&su3_mul(&su3_dag(gf.link(bm, mu)), &su3_dag(gf.link(bmn, nu))), &su3_mul(gf.link(bmn, mu), gf.link(bn, nu)));
    let q4 = su3_mul(&su3_mul(&su3_dag(gf.link(bn, nu)), gf.link(bn, mu)), &su3_mul(gf.link(xmbn, nu), &su3_dag(gf.link(id, mu))));

    let mut q = [[[0.0; 2]; 3]; 3];
    for i in 0..3 { for j in 0..3 { q[i][j] = cadd(cadd(q1[i][j], q2[i][j]), cadd(q3[i][j], q4[i][j])); } }
    let qd = su3_dag(&q);
    let mut f = [[[0.0; 2]; 3]; 3];
    for i in 0..3 { for j in 0..3 { let d = csub(q[i][j], qd[i][j]); f[i][j] = [0.125 * d[0], 0.125 * d[1]]; } }
    f
}

/// Pack a 6x6 Hermitian matrix into (d[6], u[15]) and compute its exact 6x6 Hermitian inverse.
fn pack_and_inv6(m: &[[C64; 6]; 6]) -> (([f64; 6], [C64; 15]), ([f64; 6], [C64; 15])) {
    let pack = |a: &[[C64; 6]; 6]| -> ([f64; 6], [C64; 15]) {
        let mut d = [0.0; 6];
        let mut u = [[0.0; 2]; 15];
        let mut idx = 0;
        for r in 0..6 {
            d[r] = a[r][r][0];
            for c in (r + 1)..6 { u[idx] = a[r][c]; idx += 1; }
        }
        (d, u)
    };
    let mut a = *m;
    let mut inv = [[[0.0; 2]; 6]; 6];
    for i in 0..6 { inv[i][i] = [1.0, 0.0]; }
    for col in 0..6 {
        let mut piv = col;
        let mut best = a[col][col][0].hypot(a[col][col][1]);
        for r in (col + 1)..6 {
            let v = a[r][col][0].hypot(a[r][col][1]);
            if v > best { best = v; piv = r; }
        }
        assert!(best > 1e-15, "singular 6x6 clover block");
        a.swap(col, piv);
        inv.swap(col, piv);
        let p = a[col][col];
        let n2 = p[0] * p[0] + p[1] * p[1];
        let pi = [p[0] / n2, -p[1] / n2];
        for j in 0..6 { a[col][j] = cmul(a[col][j], pi); inv[col][j] = cmul(inv[col][j], pi); }
        for r in 0..6 {
            if r == col { continue; }
            let f = a[r][col];
            for j in 0..6 {
                a[r][j] = csub(a[r][j], cmul(f, a[col][j]));
                inv[r][j] = csub(inv[r][j], cmul(f, inv[col][j]));
            }
        }
    }
    // Symmetrize inverse to remove 1e-16 non-Hermitian drift.
    let mut inv_h = [[[0.0; 2]; 6]; 6];
    for r in 0..6 {
        inv_h[r][r] = [inv[r][r][0], 0.0];
        for c in (r + 1)..6 {
            let avg = cadd(inv[r][c], cconj(inv[c][r]));
            inv_h[r][c] = [0.5 * avg[0], 0.5 * avg[1]];
            inv_h[c][r] = cconj(inv_h[r][c]);
        }
    }
    (pack(m), pack(&inv_h))
}

/// Build clover blocks A(x) and A(x)^{-1} for all lattice sites (openQCD 2.4.3 convention).
pub fn build_clover(gf: &GaugeField, m0: f64, c_sw: f64) -> (Vec<CloverF64>, Vec<CloverF64>) {
    build_clover_with_bc(gf, m0, c_sw, BoundaryCond::AntiPeriodic, 1.0)
}

/// Build clover blocks with temporal boundary condition (`Open` = openQCD bc=0: identity at t=0,Lt-1; +c_F-1 at t=1,Lt-2).
pub fn build_clover_with_bc(gf: &GaugeField, m0: f64, c_sw: f64, bc: BoundaryCond, c_f: f64) -> (Vec<CloverF64>, Vec<CloverF64>) {
    let _timer = crate::supervisor::monitor::enter("clover.build_clover_with_bc");
    let lt = gf.lat.dims[0];
    let diag0 = 4.0 + m0;
    let coeff = 0.5 * c_sw;
    let (mut cl, mut cl_inv) = (Vec::with_capacity(gf.lat.vol), Vec::with_capacity(gf.lat.vol));
    for id in 0..gf.lat.vol {
        let t = gf.lat.t_of(id);
        if bc == BoundaryCond::Open && (t == 0 || t == lt - 1) {
            let ident = CloverF64 { d: [[1.0; 6]; 2], u: [[[0.0; 2]; 15]; 2] };
            cl.push(ident); cl_inv.push(ident); continue;
        }
        let diag_site = diag0 + if bc == BoundaryCond::Open && (t == 1 || t == lt - 2) { c_f - 1.0 } else { 0.0 };
        let f01 = field_strength(gf, id, 0, 1);
        let f02 = field_strength(gf, id, 0, 2);
        let f03 = field_strength(gf, id, 0, 3);
        let f12 = field_strength(gf, id, 1, 2);
        let f13 = field_strength(gf, id, 1, 3);
        let f23 = field_strength(gf, id, 2, 3);
        let mut dm = [[0.0; 6]; 2]; let mut um = [[[0.0; 2]; 15]; 2];
        let mut di = [[0.0; 6]; 2]; let mut ui = [[[0.0; 2]; 15]; 2];
        for h in 0..2 {
            // h=0 (upper chiral): +i*coeff*(sigma_1(F01-F23) + sigma_2(F02+F13) + sigma_3(F03-F12))
            // h=1 (lower chiral): -i*coeff*(sigma_1(F01+F23) + sigma_2(F02-F13) + sigma_3(F03+F12))
            let (s_out, s_b) = if h == 0 { (coeff, -1.0) } else { (-coeff, 1.0) };
            let mut blk = [[[0.0; 2]; 6]; 6];
            for i in 0..3 { blk[i][i][0] = diag_site; blk[i + 3][i + 3][0] = diag_site; }
            for i in 0..3 { for j in 0..3 {
                let x1 = cadd(f01[i][j], [s_b * f23[i][j][0], s_b * f23[i][j][1]]);
                let x2 = csub(f02[i][j], [s_b * f13[i][j][0], s_b * f13[i][j][1]]);
                let x3 = cadd(f03[i][j], [s_b * f12[i][j][0], s_b * f12[i][j][1]]);
                // i * s_out * X = (-s_out * Im, +s_out * Re)
                let h1 = [-s_out * x1[1], s_out * x1[0]];
                let h2 = [-s_out * x2[1], s_out * x2[0]];
                let h3 = [-s_out * x3[1], s_out * x3[0]];
                blk[i][j] = cadd(blk[i][j], h3);
                blk[i + 3][j + 3] = csub(blk[i + 3][j + 3], h3);
                blk[i][j + 3] = cadd(h1, [h2[1], -h2[0]]);       // h1 - i*h2
                blk[i + 3][j] = cadd(h1, [-h2[1], h2[0]]);       // h1 + i*h2
            }}
            let ((d0, u0), (d1, u1)) = pack_and_inv6(&blk);
            dm[h] = d0; um[h] = u0; di[h] = d1; ui[h] = u1;
        }
        cl.push(CloverF64 { d: dm, u: um });
        cl_inv.push(CloverF64 { d: di, u: ui });
    }
    (cl, cl_inv)
}
