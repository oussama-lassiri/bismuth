//! Cache-resident Red-Black SAP smoother & Adaptive Two-Grid Multigrid (DD-alphaAMG style).
//! Uses chiral-split near-nullspace aggregation (P^H P = I, exact coarse gamma5-Hermiticity)
//! and executes coarse-grid multi-RHS operator sweeps via `bismuth::cgemm`.

use super::gauge::Rng;
use super::op::{clover_site, DiracOp, Spinor};
use super::{cadd, cconj, cmul, csub, su3_unpack12, C64, Lattice};
use crate::complex::{cgemm, CTranspose};
use crate::{pool, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};

pub struct TwoGridMg {
    pub bdims: [usize; 4],
    pub cdims: [usize; 4],
    pub cvol: usize,
    pub bvol: usize,
    pub nvec: usize,       // chiral pairs -> coarse DOFs per block = nc = 2 * nvec
    pub nc: usize,
    /// `[c_id]` -> fine checkerboard ids of the block. Private because `sap_sweep` writes through these ids from
    /// several threads and relies on no id appearing in two blocks:
    /// ```compile_fail
    /// fn overlap(mg: &mut bismuth::dirac::mg::TwoGridMg) { mg.blk_sites.clear(); }
    /// ```
    blk_sites: Vec<Vec<usize>>,
    pub blk_of_id: Vec<usize>,      // [fine_id] -> c_id
    pub loc_of_id: Vec<usize>,      // [fine_id] -> local index 0..bvol within its block
    pub blk_color: Vec<u8>,         // [c_id] -> 0 (red) or 1 (black)
    pub cfwd: Vec<[usize; 4]>,      // coarse neighbor fwd
    pub cbwd: Vec<[usize; 4]>,      // coarse neighbor bwd
    /// Block-diagonal prolongator P: [c_id][dof 0..nc][local_site 0..bvol] -> Spinor (upper/lower chiral).
    pub p_basis: Vec<Vec<Vec<Spinor>>>,
    /// Coarse operator D_c = P^H D P in column-major `[f32; 2]` blocks: `[c_id][dir 0..9]` (0=diag, 1..5=+mu, 5..9=-mu), each nc*nc.
    pub dc_f32: Vec<Vec<Vec<[f32; 2]>>>,
    /// Exact FP64 coarse operator for gamma5-Hermiticity & reference checks.
    pub dc_f64: Vec<Vec<Vec<C64>>>,
}

#[inline(always)]
fn hop_contrib(op: &DiracOp, id: usize, mu: usize, plus: bool, x_nb: &Spinor) -> Spinor {
    let half = op.lat.half;
    let base_in = (1 - id / half) * half;
    let wrap = op.t_wrap[id];
    // As in DiracOp::apply_hop, an open time face has no hopping term.
    let cut = if plus { 16 } else { 8 };
    if wrap & 4 != 0 || (mu == 0 && wrap & cut != 0) {
        return [[[0.0; 2]; 3]; 4];
    }
    let (link_idx, bc) = if !plus {
        (id * 4 + mu, if mu == 0 && (wrap & 1) != 0 { 0.5 } else { -0.5 })
    } else {
        let nb = op.lat.bwd[id][mu];
        ((base_in + nb) * 4 + mu, if mu == 0 && (wrap & 2) != 0 { 0.5 } else { -0.5 })
    };
    let u = su3_unpack12(&op.links12_f64[link_idx]);
    let mut out = [[[0.0; 2]; 3]; 4];
    let mul_i = |z: C64| [-z[1], z[0]];
    let mul_ni = |z: C64| [z[1], -z[0]];
    let (mut h0, mut h1) = ([[0.0; 2]; 3], [[0.0; 2]; 3]);
    for c in 0..3 {
        let (p0, p1, p2, p3) = (x_nb[0][c], x_nb[1][c], x_nb[2][c], x_nb[3][c]);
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
    for ci in 0..3 {
        let (mut u0, mut u1) = ([0.0; 2], [0.0; 2]);
        for cj in 0..3 {
            let m = if !plus { u[ci][cj] } else { cconj(u[cj][ci]) };
            u0 = cadd(u0, cmul(m, h0[cj]));
            u1 = cadd(u1, cmul(m, h1[cj]));
        }
        let (x, y) = ([bc * u0[0], bc * u0[1]], [bc * u1[0], bc * u1[1]]);
        out[0][ci] = x; out[1][ci] = y;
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
        out[2][ci] = s2; out[3][ci] = s3;
    }
    out
}

/// Apply site `id` of full D to `x`, optionally restricting hops to sites inside block `only_blk`.
fn apply_site_full(op: &DiracOp, blk_of_id: &[usize], id: usize, x: &[Spinor], only_blk: Option<usize>) -> Spinor {
    let half = op.lat.half;
    let opp = (1 - id / half) * half;
    let mut acc = clover_site(&op.clover_f64[id], &x[id]);
    for mu in 0..4 {
        let nf = opp + op.lat.fwd[id][mu];
        if only_blk.map_or(true, |b| blk_of_id[nf] == b) {
            let t = hop_contrib(op, id, mu, false, &x[nf]);
            for sp in 0..4 { for c in 0..3 { acc[sp][c] = cadd(acc[sp][c], t[sp][c]); } }
        }
        let nb = opp + op.lat.bwd[id][mu];
        if only_blk.map_or(true, |b| blk_of_id[nb] == b) {
            let t = hop_contrib(op, id, mu, true, &x[nb]);
            for sp in 0..4 { for c in 0..3 { acc[sp][c] = cadd(acc[sp][c], t[sp][c]); } }
        }
    }
    acc
}

#[derive(Clone, Copy)] struct SyncPtr<T>(*mut T);
impl<T> SyncPtr<T> { #[inline(always)] fn ptr(self) -> *mut T { self.0 } }
unsafe impl<T> Send for SyncPtr<T> {} // SAFETY: threads write disjoint sites, and the borrowed memory outlives the parallel call.
unsafe impl<T> Sync for SyncPtr<T> {}

impl TwoGridMg {
    /// Build adaptive chiral-split Two-Grid MG (DD-alphaAMG style) ONCE per gauge configuration.
    /// The result keeps no link to `op`: pass the same operator to the later calls. With another gauge field,
    /// mass or `c_sw` it is a weak preconditioner; `solve_fgmres_precond` still checks its answer in f64.
    pub fn setup(op: &DiracOp, bdims: [usize; 4], nvec: usize, setup_sweeps: usize, seed: u64) -> Self {
        let _timer = crate::monitor::enter("mg.setup");
        let d = op.lat.dims;
        assert!(bdims.iter().zip(d).all(|(&b, d)| b > 0 && d % b == 0), "TwoGridMg::setup: each block size must be positive and divide the lattice");
        // Two spins and three colours per site and chirality: more vectors than that cannot be independent.
        assert!(nvec <= 6 * bdims.iter().product::<usize>(), "TwoGridMg::setup: at most 6 test vectors per site of a block");
        let cdims = core::array::from_fn(|mu| d[mu] / bdims[mu]);
        let cvol = cdims[0] * cdims[1] * cdims[2] * cdims[3];
        let bvol = bdims[0] * bdims[1] * bdims[2] * bdims[3];
        let mut blk_sites = vec![Vec::with_capacity(bvol); cvol];
        let mut blk_of_id = vec![0usize; op.lat.vol];
        let mut loc_of_id = vec![0usize; op.lat.vol];
        let mut blk_color = vec![0u8; cvol];
        let c_idx = |cc: [usize; 4]| ((cc[0]*cdims[1] + cc[1])*cdims[2] + cc[2])*cdims[3] + cc[3];
        for id in 0..op.lat.vol {
            let x = Lattice::coords_of(d, op.lat.lex_of_eo[id]);
            let cc = core::array::from_fn(|mu| x[mu] / bdims[mu]);
            let cid = c_idx(cc);
            blk_of_id[id] = cid;
            loc_of_id[id] = blk_sites[cid].len();
            blk_sites[cid].push(id);
            blk_color[cid] = ((cc[0] + cc[1] + cc[2] + cc[3]) & 1) as u8;
        }
        let (mut cfwd, mut cbwd) = (vec![[0; 4]; cvol], vec![[0; 4]; cvol]);
        for ct in 0..cdims[0] { for cx in 0..cdims[1] { for cy in 0..cdims[2] { for cz in 0..cdims[3] {
            let cc = [ct, cx, cy, cz];
            let cid = c_idx(cc);
            for mu in 0..4 {
                let (mut cf, mut cb) = (cc, cc);
                cf[mu] = (cc[mu] + 1) % cdims[mu];
                cb[mu] = (cc[mu] + cdims[mu] - 1) % cdims[mu];
                cfwd[cid][mu] = c_idx(cf);
                cbwd[cid][mu] = c_idx(cb);
            }
        }}}}
        let nc = 2 * nvec;
        let mut mg = Self {
            bdims, cdims, cvol, bvol, nvec, nc, blk_sites, blk_of_id, loc_of_id, blk_color, cfwd, cbwd,
            p_basis: vec![vec![vec![[[[0.0;2];3];4]; bvol]; nc]; cvol],
            dc_f32: vec![vec![vec![[0.0f32; 2]; nc * nc]; 9]; cvol],
            dc_f64: vec![vec![vec![[0.0; 2]; nc * nc]; 9]; cvol],
        };

        // 1. Adaptive near-nullspace test vectors via SAP + 2-stage DD-alphaAMG bootstrap!
        let mut rng = Rng(seed);
        let mut tv: Vec<Vec<Spinor>> = (0..nvec).map(|_| {
            (0..op.lat.vol).map(|_| core::array::from_fn(|_| core::array::from_fn(|_| [rng.sym(), rng.sym()]))).collect()
        }).collect();
        let zero_rhs = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        let renorm = |v: &mut [Spinor]| {
            let n = v.iter().flat_map(|s| s.iter().flat_map(|c| c.iter())).map(|z| z[0]*z[0] + z[1]*z[1]).sum::<f64>().sqrt();
            if n > 0.0 { for sp in v.iter_mut() { for s in 0..4 { for c in 0..3 { sp[s][c][0] /= n; sp[s][c][1] /= n; } } } }
        };
        for v in &mut tv {
            for _ in 0..setup_sweeps { mg.sap_sweep(op, &zero_rhs, v, 4); renorm(v); }
        }
        mg.build_p_and_dc(op, &tv);
        // Bootstrap pass: refine test vectors with 2 V-cycles on D v = 0, then rebuild P and D_c once.
        let mut dx_tmp = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        let mut corr = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        for _boot in 0..2 {
            for v in &mut tv {
                op.apply_full(v, &mut dx_tmp);
                mg.vcycle_full(op, &dx_tmp, &mut corr);
                for i in 0..op.lat.vol { for sp in 0..4 { for c in 0..3 { v[i][sp][c] = csub(v[i][sp][c], corr[i][sp][c]); } } }
                renorm(v);
            }
            mg.build_p_and_dc(op, &tv);
        }
        mg
    }

    fn build_p_and_dc(&mut self, op: &DiracOp, tv: &[Vec<Spinor>]) {
        let (cvol, bvol, nvec, nc) = (self.cvol, self.bvol, self.nvec, self.nc);
        for cid in 0..cvol {
            for dof in 0..nc { for li in 0..bvol { self.p_basis[cid][dof][li] = [[[0.0; 2]; 3]; 4]; } }
            for chiral in 0..2 {
                let (s_lo, s_hi) = if chiral == 0 { (0, 2) } else { (2, 4) };
                for k in 0..nvec {
                    let dof = chiral * nvec + k;
                    let mut w = vec![[[[0.0; 2]; 3]; 4]; bvol];
                    for (li, &id) in self.blk_sites[cid].iter().enumerate() {
                        for sp in s_lo..s_hi { w[li][sp] = tv[k][id][sp]; }
                    }
                    for _pass in 0..2 {
                        for j in 0..k {
                            let dj = chiral * nvec + j;
                            let mut dot = [0.0; 2];
                            for li in 0..bvol { for sp in s_lo..s_hi { for c in 0..3 {
                                dot = cadd(dot, cmul(cconj(self.p_basis[cid][dj][li][sp][c]), w[li][sp][c]));
                            }}}
                            for li in 0..bvol { for sp in s_lo..s_hi { for c in 0..3 {
                                w[li][sp][c] = csub(w[li][sp][c], cmul(dot, self.p_basis[cid][dj][li][sp][c]));
                            }}}
                        }
                    }
                    let n = w.iter().flat_map(|s| s.iter().flat_map(|c| c.iter())).map(|z| z[0]*z[0] + z[1]*z[1]).sum::<f64>().sqrt();
                    let inv = if n > 1e-14 { 1.0 / n } else { 0.0 };
                    for li in 0..bvol { for sp in s_lo..s_hi { for c in 0..3 {
                        self.p_basis[cid][dof][li][sp][c] = [w[li][sp][c][0] * inv, w[li][sp][c][1] * inv];
                    }}}
                }
            }
        }
        let half = op.lat.half;
        for cid in 0..cvol {
            for col_dof in 0..nc {
                let mut diag_out = vec![[[[0.0; 2]; 3]; 4]; bvol];
                let mut nb_out = vec![vec![[[[0.0; 2]; 3]; 4]; bvol]; 8];
                for (li, &id) in self.blk_sites[cid].iter().enumerate() {
                    let v = &self.p_basis[cid][col_dof][li];
                    let cl = clover_site(&op.clover_f64[id], v);
                    for sp in 0..4 { for c in 0..3 { diag_out[li][sp][c] = cadd(diag_out[li][sp][c], cl[sp][c]); } }
                    let opp = (1 - id / half) * half;
                    for mu in 0..4 {
                        let nf = opp + op.lat.fwd[id][mu];
                        let t_to_f = hop_contrib(op, nf, mu, true, v);
                        let cf = self.blk_of_id[nf]; let lf = self.loc_of_id[nf];
                        let dst_f = if cf == cid { &mut diag_out[lf] } else { &mut nb_out[mu][lf] };
                        for sp in 0..4 { for c in 0..3 { dst_f[sp][c] = cadd(dst_f[sp][c], t_to_f[sp][c]); } }

                        let nb = opp + op.lat.bwd[id][mu];
                        let t_to_b = hop_contrib(op, nb, mu, false, v);
                        let cb = self.blk_of_id[nb]; let lb = self.loc_of_id[nb];
                        let dst_b = if cb == cid { &mut diag_out[lb] } else { &mut nb_out[4 + mu][lb] };
                        for sp in 0..4 { for c in 0..3 { dst_b[sp][c] = cadd(dst_b[sp][c], t_to_b[sp][c]); } }
                    }
                }
                let proj = |target_c: usize, buf: &[Spinor], dir: usize, mg: &mut TwoGridMg| {
                    for row_dof in 0..nc {
                        let mut s = [0.0; 2];
                        for li in 0..bvol { for sp in 0..4 { for c in 0..3 {
                            s = cadd(s, cmul(cconj(mg.p_basis[target_c][row_dof][li][sp][c]), buf[li][sp][c]));
                        }}}
                        mg.dc_f64[target_c][dir][col_dof * nc + row_dof] = s;
                        mg.dc_f32[target_c][dir][col_dof * nc + row_dof] = [s[0] as f32, s[1] as f32];
                    }
                };
                proj(cid, &diag_out, 0, self);
                for mu in 0..4 {
                    let target_f = self.cfwd[cid][mu];
                    let target_b = self.cbwd[cid][mu];
                    proj(target_f, &nb_out[mu], 5 + mu, self);
                    proj(target_b, &nb_out[4 + mu], 1 + mu, self);
                }
            }
        }
    }

    /// Parallel Red-Black SAP sweep on full lattice (`n_mr` local Dirichlet Minimal Residual steps per block).
    /// Snapshots `x` before each color pass so workers read immutable slices while writing strictly disjoint
    /// block sites (zero Stacked-Borrows aliasing UB, zero periodic odd-extent data races).
    pub fn sap_sweep(&self, op: &DiracOp, rhs: &[Spinor], x: &mut [Spinor], n_mr: usize) {
        assert_eq!(rhs.len(), op.lat.vol, "sap_sweep: rhs length mismatch");
        assert_eq!(x.len(), op.lat.vol, "sap_sweep: x length mismatch");
        let nthr = if self.cvol >= 16 { pool::threads() } else { 1 };
        let mut x_snap = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        for color in 0u8..2 {
            x_snap.copy_from_slice(x);
            let xp = SyncPtr(x.as_mut_ptr());
            let next = AtomicUsize::new(0);
            pool::run(nthr, &|| {
                let mut r_b = vec![[[[0.0; 2]; 3]; 4]; self.bvol];
                let mut ar_b = vec![[[[0.0; 2]; 3]; 4]; self.bvol];
                let mut x_loc = vec![[[[0.0; 2]; 3]; 4]; self.bvol];
                loop {
                    let cid = next.fetch_add(1, Ordering::Relaxed);
                    if cid >= self.cvol { break; }
                    if self.blk_color[cid] != color { continue; }
                    let sites = &self.blk_sites[cid];
                    for (li, &id) in sites.iter().enumerate() {
                        let dx = apply_site_full(op, &self.blk_of_id, id, &x_snap, None);
                        for sp in 0..4 { for c in 0..3 { r_b[li][sp][c] = csub(rhs[id][sp][c], dx[sp][c]); } }
                        x_loc[li] = x_snap[id];
                    }
                    // Local Dirichlet MR iterations (100% cache-resident inside block!)
                    for _ in 0..n_mr {
                        for (li, &id) in sites.iter().enumerate() {
                            let mut acc = clover_site(&op.clover_f64[id], &r_b[li]);
                            let opp = (1 - id / op.lat.half) * op.lat.half;
                            for mu in 0..4 {
                                let nf = opp + op.lat.fwd[id][mu];
                                if self.blk_of_id[nf] == cid {
                                    let lj = self.loc_of_id[nf];
                                    let t = hop_contrib(op, id, mu, false, &r_b[lj]);
                                    for sp in 0..4 { for c in 0..3 { acc[sp][c] = cadd(acc[sp][c], t[sp][c]); } }
                                }
                                let nb = opp + op.lat.bwd[id][mu];
                                if self.blk_of_id[nb] == cid {
                                    let lj = self.loc_of_id[nb];
                                    let t = hop_contrib(op, id, mu, true, &r_b[lj]);
                                    for sp in 0..4 { for c in 0..3 { acc[sp][c] = cadd(acc[sp][c], t[sp][c]); } }
                                }
                            }
                            ar_b[li] = acc;
                        }
                        let (mut num, mut den) = ([0.0; 2], 0.0);
                        for li in 0..self.bvol { for sp in 0..4 { for c in 0..3 {
                            num = cadd(num, cmul(cconj(ar_b[li][sp][c]), r_b[li][sp][c]));
                            den += ar_b[li][sp][c][0]*ar_b[li][sp][c][0] + ar_b[li][sp][c][1]*ar_b[li][sp][c][1];
                        }}}
                        if den < 1e-30 { break; }
                        let om = [num[0] / den, num[1] / den];
                        for li in 0..self.bvol { for sp in 0..4 { for c in 0..3 {
                            x_loc[li][sp][c] = cadd(x_loc[li][sp][c], cmul(om, r_b[li][sp][c]));
                            r_b[li][sp][c] = csub(r_b[li][sp][c], cmul(om, ar_b[li][sp][c]));
                        }}}
                    }
                    // Write updated block back; disjoint blocks guarantee unique site ids per worker.
                    for (li, &id) in sites.iter().enumerate() {
                        // SAFETY: blk_sites partitions 0..vol into disjoint blocks; each cid claimed once via AtomicUsize.
                        unsafe { *xp.ptr().add(id) = x_loc[li]; }
                    }
                }
            });
        }
    }

    /// Apply coarse-grid operator D_c to `nrhs` coarse vectors (each `cvol * nc`) using `bismuth::cgemm`!
    pub fn apply_coarse_f32(&self, nrhs: usize, x: &[[f32; 2]], y: &mut [[f32; 2]]) {
        let nc = self.nc;
        let stride = nc * nrhs;
        for cid in 0..self.cvol {
            let y_blk = &mut y[cid * stride..(cid + 1) * stride];
            cgemm(Layout::ColMajor, CTranspose::NoTrans, CTranspose::NoTrans, nc, nrhs, nc, [1.0, 0.0],
                  &self.dc_f32[cid][0], nc, &x[cid * stride..], nc, [0.0, 0.0], y_blk, nc);
            for mu in 0..4 {
                let nf = self.cfwd[cid][mu];
                cgemm(Layout::ColMajor, CTranspose::NoTrans, CTranspose::NoTrans, nc, nrhs, nc, [1.0, 0.0],
                      &self.dc_f32[cid][1 + mu], nc, &x[nf * stride..], nc, [1.0, 0.0], y_blk, nc);
                let nb = self.cbwd[cid][mu];
                cgemm(Layout::ColMajor, CTranspose::NoTrans, CTranspose::NoTrans, nc, nrhs, nc, [1.0, 0.0],
                      &self.dc_f32[cid][5 + mu], nc, &x[nb * stride..], nc, [1.0, 0.0], y_blk, nc);
            }
        }
    }

    /// Solve coarse system D_c e_c = r_c via restarted f32 GMRES(m) powered by `bismuth::cgemm`.
    fn solve_coarse_gmres(&self, rc: &[[f32; 2]], tol_c: f64, m: usize) -> Vec<[f32; 2]> {
        let n = self.cvol * self.nc;
        let mut ec = vec![[0.0f32; 2]; n];
        let norm2 = |a: &[[f32; 2]]| -> f64 { a.iter().map(|z| (z[0] as f64).powi(2) + (z[1] as f64).powi(2)).sum() };
        let b0 = norm2(rc).sqrt();
        if !(b0 >= 1e-30 && b0.is_finite()) { return ec; }
        let mut r_cur = rc.to_vec();
        let mut ax = vec![[0.0f32; 2]; n];
        for _rst in 0..4 {
            let beta0 = norm2(&r_cur).sqrt();
            if !(beta0 / b0 > tol_c && beta0.is_finite()) { break; }
            let mut v = vec![vec![[0.0f32; 2]; n]; m + 1];
            for i in 0..n { v[0][i] = [(r_cur[i][0] as f64 / beta0) as f32, (r_cur[i][1] as f64 / beta0) as f32]; }
            let mut hess = vec![vec![[0.0f64; 2]; m]; m + 1];
            let mut g = vec![[0.0f64; 2]; m + 1];
            g[0] = [beta0, 0.0];
            let (mut cs, mut sn) = (vec![0.0; m], vec![[0.0; 2]; m]);
            let mut k_done = 0;
            for j in 0..m {
                let (left, right) = v.split_at_mut(j + 1);
                self.apply_coarse_f32(1, &left[j], &mut right[0]);
                for i in 0..=j {
                    let mut h = [0.0f64; 2];
                    for p in 0..n {
                        let (ar, ai, br, bi) = (left[i][p][0] as f64, left[i][p][1] as f64, right[0][p][0] as f64, right[0][p][1] as f64);
                        h[0] += ar*br + ai*bi; h[1] += ar*bi - ai*br;
                    }
                    hess[i][j] = h;
                    for p in 0..n {
                        let (ar, ai) = (left[i][p][0] as f64, left[i][p][1] as f64);
                        right[0][p][0] -= (h[0]*ar - h[1]*ai) as f32;
                        right[0][p][1] -= (h[0]*ai + h[1]*ar) as f32;
                    }
                }
                let hn = norm2(&right[0]).sqrt();
                hess[j+1][j] = [hn, 0.0];
                // Less than the rounding errors of f32 is left of the new vector: it has no direction.
                let before = hess[..=j].iter().fold(hn, |m, row| m.hypot(row[j][0]).hypot(row[j][1]));
                if !before.is_finite() { break; }
                let grows = hn > 1e-7 * before;
                if grows { for p in 0..n { right[0][p][0] = (right[0][p][0] as f64 / hn) as f32; right[0][p][1] = (right[0][p][1] as f64 / hn) as f32; } }
                for i in 0..j {
                    let t0 = cadd([cs[i]*hess[i][j][0], cs[i]*hess[i][j][1]], cmul(sn[i], hess[i+1][j]));
                    let t1 = csub([cs[i]*hess[i+1][j][0], cs[i]*hess[i+1][j][1]], cmul(cconj(sn[i]), hess[i][j]));
                    hess[i][j] = t0; hess[i+1][j] = t1;
                }
                let (a, b_) = (hess[j][j], hess[j+1][j]);
                let (an, bn_) = (a[0].hypot(a[1]), b_[0].hypot(b_[1]));
                let rlen = an.hypot(bn_);
                if rlen > 1e-30 {
                    cs[j] = an / rlen;
                    let ph = if an > 0.0 { [a[0]/an, a[1]/an] } else { [1.0, 0.0] };
                    sn[j] = cmul(ph, [b_[0]/rlen, -b_[1]/rlen]);
                    hess[j][j] = [rlen*ph[0], rlen*ph[1]]; hess[j+1][j] = [0.0, 0.0];
                    let g0 = cadd([cs[j]*g[j][0], cs[j]*g[j][1]], cmul(sn[j], g[j+1]));
                    let g1 = csub([cs[j]*g[j+1][0], cs[j]*g[j+1][1]], cmul(cconj(sn[j]), g[j]));
                    g[j] = g0; g[j+1] = g1;
                }
                k_done = j + 1;
                if !grows || g[j+1][0].hypot(g[j+1][1]) / b0 <= tol_c { break; }
            }
            if k_done == 0 { break; }
            let mut y = vec![[0.0; 2]; k_done];
            for i in (0..k_done).rev() {
                let mut s = g[i];
                for j in (i+1)..k_done { s = csub(s, cmul(hess[i][j], y[j])); }
                let d = hess[i][i][0]*hess[i][i][0] + hess[i][i][1]*hess[i][i][1];
                y[i] = if d > 0.0 { [(s[0]*hess[i][i][0] + s[1]*hess[i][i][1])/d, (s[1]*hess[i][i][0] - s[0]*hess[i][i][1])/d] } else { [0.0, 0.0] };
            }
            for j in 0..k_done { for p in 0..n {
                let (vr, vi) = (v[j][p][0] as f64, v[j][p][1] as f64);
                ec[p][0] += (y[j][0]*vr - y[j][1]*vi) as f32;
                ec[p][1] += (y[j][0]*vi + y[j][1]*vr) as f32;
            }}
            self.apply_coarse_f32(1, &ec, &mut ax);
            for i in 0..n { r_cur[i] = [rc[i][0] - ax[i][0], rc[i][1] - ax[i][1]]; }
        }
        ec
    }

    /// Full-site V-cycle preconditioner M_MG^{-1}: SAP pre-smooth -> coarse solve -> SAP post-smooth.
    pub fn vcycle_full(&self, op: &DiracOp, rhs: &[Spinor], x: &mut [Spinor]) {
        let _timer = crate::monitor::enter("mg.vcycle_full");
        for sp in x.iter_mut() { *sp = [[[0.0; 2]; 3]; 4]; }
        self.sap_sweep(op, rhs, x, 3);
        let mut dx = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        op.apply_full(x, &mut dx);
        let mut rc = vec![[0.0f32; 2]; self.cvol * self.nc];
        for cid in 0..self.cvol {
            for dof in 0..self.nc {
                let mut s = [0.0; 2];
                for (li, &id) in self.blk_sites[cid].iter().enumerate() {
                    for sp in 0..4 { for c in 0..3 {
                        let res = csub(rhs[id][sp][c], dx[id][sp][c]);
                        s = cadd(s, cmul(cconj(self.p_basis[cid][dof][li][sp][c]), res));
                    }}
                }
                rc[cid * self.nc + dof] = [s[0] as f32, s[1] as f32];
            }
        }
        let ec = self.solve_coarse_gmres(&rc, 0.05, 24);
        for cid in 0..self.cvol {
            for dof in 0..self.nc {
                let e = [ec[cid * self.nc + dof][0] as f64, ec[cid * self.nc + dof][1] as f64];
                for (li, &id) in self.blk_sites[cid].iter().enumerate() {
                    for sp in 0..4 { for c in 0..3 {
                        x[id][sp][c] = cadd(x[id][sp][c], cmul(e, self.p_basis[cid][dof][li][sp][c]));
                    }}
                }
            }
        }
        self.sap_sweep(op, rhs, x, 3);
    }

    /// Full-site V-cycle coupled cleanly to even-odd Schur S via (r_e, 0) -> M_MG^{-1} -> e.
    pub fn precondition_schur_vcycle(&self, op: &DiracOp, re: &[Spinor], ze: &mut [Spinor]) {
        let _timer = crate::monitor::enter("mg.precondition_schur_vcycle");
        let h = op.lat.half;
        let mut rhs = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        rhs[..h].copy_from_slice(re);
        let mut x = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        self.vcycle_full(op, &rhs, &mut x);
        ze.copy_from_slice(&x[..h]);
    }
}

#[test]
fn patch_and_coarse_operators_match_direct_application() {
    use super::{BoundaryCond, GaugeField};

    let gauge = GaugeField::thermalized(Lattice::new([6, 4, 4, 4]), 5.8, 3, 0x251);
    for bc in [BoundaryCond::Open, BoundaryCond::AntiPeriodic] {
        let op = DiracOp::new_with_bc(&gauge, 0.15, 1.769, bc);
        let mg = TwoGridMg::setup(&op, [2; 4], 2, 1, 0x125);
        let mut rng = Rng(1234);
        let coeffs: Vec<_> = (0..mg.cvol * mg.nc)
            .map(|_| [rng.sym() as f32, rng.sym() as f32])
            .collect();
        let mut x = vec![[[[0.0; 2]; 3]; 4]; op.lat.vol];
        for (c, sites) in mg.blk_sites.iter().enumerate() {
            for (j, &id) in sites.iter().enumerate() {
                for (k, basis) in mg.p_basis[c].iter().enumerate() {
                    let a = coeffs[c * mg.nc + k].map(f64::from);
                    for (dst, &z) in x[id].iter_mut().flatten().zip(basis[j].iter().flatten()) {
                        *dst = cadd(*dst, cmul(a, z));
                    }
                }
            }
        }
        let mut dx = x.clone();
        op.apply_full(&x, &mut dx);
        let mut coarse = vec![[0.0; 2]; coeffs.len()];
        mg.apply_coarse_f32(1, &coeffs, &mut coarse);
        for (c, sites) in mg.blk_sites.iter().enumerate() {
            for (k, basis) in mg.p_basis[c].iter().enumerate() {
                let mut expected = [0.0; 2];
                for (v, &id) in basis.iter().zip(sites) {
                    for (&a, &b) in v.iter().flatten().zip(dx[id].iter().flatten()) {
                        expected = cadd(expected, cmul(cconj(a), b));
                    }
                }
                let err = csub(coarse[c * mg.nc + k].map(f64::from), expected);
                assert!(err[0].hypot(err[1]) < 3e-6, "{bc:?} block {c} mode {k}: {err:?}");
            }
        }
    }
}

#[test]
fn more_test_vectors_than_a_block_has_room_for_are_refused() {
    let op = DiracOp::new(&super::GaugeField::thermalized(Lattice::new([4; 4]), 5.8, 1, 0x251), 0.15, 1.769);
    assert!(std::panic::catch_unwind(|| TwoGridMg::setup(&op, [1; 4], 7, 1, 1)).is_err());
    assert_eq!(TwoGridMg::setup(&op, [1; 4], 6, 1, 1).nc, 12);
}

/// On a multiple of the identity one vector spans the whole Krylov space. A tolerance of 0 lets only that end a cycle.
#[test]
fn coarse_cycles_without_a_new_direction_end() {
    let op = DiracOp::new(&super::GaugeField::thermalized(Lattice::new([4; 4]), 5.8, 1, 0x251), 0.15, 1.769);
    let mut mg = TwoGridMg::setup(&op, [2; 4], 2, 1, 0x125);
    let nc = mg.nc;
    for blocks in &mut mg.dc_f32 { for (dir, block) in blocks.iter_mut().enumerate() { for (at, z) in block.iter_mut().enumerate() {
        *z = [if dir == 0 && at % (nc + 1) == 0 { 3.0 } else { 0.0 }, 0.0];
    } } }
    let mut rng = Rng(3);
    let mut rc: Vec<_> = (0..mg.cvol * nc).map(|_| [rng.sym() as f32, rng.sym() as f32]).collect();
    let ec = mg.solve_coarse_gmres(&rc, 0.0, 12);
    assert!(ec.iter().flatten().zip(rc.iter().flatten()).all(|(e, r)| (3.0 * e - r).abs() < 1e-6));
    // What is not finite gives no correction instead of spreading.
    rc[1][0] = f32::NAN;
    assert!(mg.solve_coarse_gmres(&rc, 0.0, 12).iter().flatten().all(|&e| e == 0.0));
    rc[1][0] = 1.0;
    mg.dc_f32[0][0][0][0] = f32::INFINITY;
    assert!(mg.solve_coarse_gmres(&rc, 0.0, 12).iter().flatten().all(|e| e.is_finite()));
}
