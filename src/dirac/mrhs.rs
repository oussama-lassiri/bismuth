//! Spill-free AVX2+FMA mRHS Wilson-Clover kernels (W=8 f32, W=4 f64) with fused L1d clover & hybrid 24c stealing.

use super::clover::CloverF32;
#[cfg(target_arch = "x86_64")]
use super::clover::CloverF64;
use super::op::{DiracOp, Spinor};
use crate::pool;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::sync::atomic::{AtomicUsize, Ordering};

/// One SIMD-width tile of `W` RHS on a half-lattice: `[site][24 * W]` where `24 = (spin*3 + color)*2 + re_im`.
pub struct MrhsHalf<T, const W: usize> {
    pub half: usize,
    pub data: Vec<T>,
}

impl<T: Copy + Default, const W: usize> MrhsHalf<T, W> {
    pub fn zeros(half: usize) -> Self { Self { half, data: vec![T::default(); half * 24 * W] } }
}

impl MrhsHalf<f64, 4> {
    pub fn pack_from(&mut self, rhs: &[&[Spinor]]) {
        assert!(rhs.len() <= 4);
        self.data.fill(0.0);
        for (l, src) in rhs.iter().enumerate() {
            for s in 0..self.half {
                let base = s * 96;
                for sp in 0..4 { for c in 0..3 {
                    let k = (sp * 3 + c) * 2;
                    self.data[base + k * 4 + l] = src[s][sp][c][0];
                    self.data[base + (k + 1) * 4 + l] = src[s][sp][c][1];
                }}
            }
        }
    }
    pub fn unpack_to(&self, dst: &mut [&mut [Spinor]]) {
        for (l, out) in dst.iter_mut().enumerate() {
            for s in 0..self.half {
                let base = s * 96;
                for sp in 0..4 { for c in 0..3 {
                    let k = (sp * 3 + c) * 2;
                    out[s][sp][c] = [self.data[base + k * 4 + l], self.data[base + (k + 1) * 4 + l]];
                }}
            }
        }
    }
}

impl MrhsHalf<f32, 8> {
    pub fn pack_from_f64(&mut self, rhs: &[&[Spinor]]) {
        assert!(rhs.len() <= 8);
        self.data.fill(0.0);
        for (l, src) in rhs.iter().enumerate() {
            for s in 0..self.half {
                let base = s * 192;
                for sp in 0..4 { for c in 0..3 {
                    let k = (sp * 3 + c) * 2;
                    self.data[base + k * 8 + l] = src[s][sp][c][0] as f32;
                    self.data[base + (k + 1) * 8 + l] = src[s][sp][c][1] as f32;
                }}
            }
        }
    }
    pub fn unpack_to_f64(&self, dst: &mut [&mut [Spinor]]) {
        for (l, out) in dst.iter_mut().enumerate() {
            for s in 0..self.half {
                let base = s * 192;
                for sp in 0..4 { for c in 0..3 {
                    let k = (sp * 3 + c) * 2;
                    out[s][sp][c] = [self.data[base + k * 8 + l] as f64, self.data[base + (k + 1) * 8 + l] as f64];
                }}
            }
        }
    }
}

/// Reconstruct 3rd row of SU(3) from 12 floats (2 rows) into flat 18-float row-major array.
#[inline(always)]
fn unpack12_f32(p: &[f32; 12]) -> [f32; 18] {
    let cm = |a: (f32,f32), b: (f32,f32), c: (f32,f32), d: (f32,f32)| -> (f32, f32) {
        ((a.0*b.0 - a.1*b.1) - (c.0*d.0 - c.1*d.1), -((a.0*b.1 + a.1*b.0) - (c.0*d.1 + c.1*d.0)))
    };
    let c0 = cm((p[2],p[3]), (p[10],p[11]), (p[4],p[5]), (p[8],p[9]));
    let c1 = cm((p[4],p[5]), (p[6],p[7]), (p[0],p[1]), (p[10],p[11]));
    let c2 = cm((p[0],p[1]), (p[8],p[9]), (p[2],p[3]), (p[6],p[7]));
    [p[0],p[1],p[2],p[3],p[4],p[5], p[6],p[7],p[8],p[9],p[10],p[11], c0.0,c0.1,c1.0,c1.1,c2.0,c2.1]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn unpack12_f64(p: &[f64; 12]) -> [f64; 18] {
    let cm = |a: (f64,f64), b: (f64,f64), c: (f64,f64), d: (f64,f64)| -> (f64, f64) {
        ((a.0*b.0 - a.1*b.1) - (c.0*d.0 - c.1*d.1), -((a.0*b.1 + a.1*b.0) - (c.0*d.1 + c.1*d.0)))
    };
    let c0 = cm((p[2],p[3]), (p[10],p[11]), (p[4],p[5]), (p[8],p[9]));
    let c1 = cm((p[4],p[5]), (p[6],p[7]), (p[0],p[1]), (p[10],p[11]));
    let c2 = cm((p[0],p[1]), (p[8],p[9]), (p[2],p[3]), (p[6],p[7]));
    [p[0],p[1],p[2],p[3],p[4],p[5], p[6],p[7],p[8],p[9],p[10],p[11], c0.0,c0.1,c1.0,c1.1,c2.0,c2.1]
}

macro_rules! define_avx2_kernels {
    (fn $dslash:ident, fn $clover:ident, $T:ty, $W:expr, $V:ty, $Cl:ty,
     $set1:ident, $load:ident, $store:ident, $add:ident, $sub:ident, $mul:ident, $fmadd:ident, $fnmadd:ident) => {
        /// Spill-free AVX2 mRHS single-hop + spin-project/reconstruct kernel (<= 10 live YMM, 0 stack spills).
        /// `u` points to 18 floats (already reconstructed 3x3 SU(3) link, pre-scaled by `bc * (-0.5)`, conjugated+transposed if `plus`).
        /// # Safety
        /// Caller verified AVX2+FMA; `src` and `dst` have >= `24 * W` elements; `u` has 18 elements.
        #[cfg(target_arch = "x86_64")]
        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn $dslash(
            src: *const $T, dst: *mut $T, u: *const $T,
            q0_sp: usize, q1_sp: usize, pmode0: u8, pmode1: u8, rmode0: u8, rmode1: u8,
        ) {
            let proj_c = |sp_hi: usize, sp_lo: usize, mode: u8, c: usize| -> ($V, $V) {
                let (pr, pi) = unsafe { ($load(src.add((sp_hi*3 + c)*2*$W)), $load(src.add(((sp_hi*3 + c)*2 + 1)*$W))) }; // SAFETY: spins below 4 and c < 3 stay inside the 24 * W numbers of src.
                let (qr, qi) = unsafe { ($load(src.add((sp_lo*3 + c)*2*$W)), $load(src.add(((sp_lo*3 + c)*2 + 1)*$W))) }; // SAFETY: as above, with sp_lo below 4.
                match mode {
                    0 => ($add(pr, qr), $add(pi, qi)),
                    1 => ($sub(pr, qr), $sub(pi, qi)),
                    2 => ($sub(pr, qi), $add(pi, qr)),
                    _ => ($add(pr, qi), $sub(pi, qr)),
                }
            };
            for (half_sp, q_sp, pmode, rmode) in [(0usize, q0_sp, pmode0, rmode0), (1usize, q1_sp, pmode1, rmode1)] {
                let (h0r, h0i) = proj_c(half_sp, q_sp, pmode, 0);
                let (h1r, h1i) = proj_c(half_sp, q_sp, pmode, 1);
                let (h2r, h2i) = proj_c(half_sp, q_sp, pmode, 2);
                for ci in 0..3usize {
                    let row = unsafe { u.add(ci * 6) }; // SAFETY: ci < 3: the row covers six of the 18 numbers of u.
                    let (u0r, u0i) = unsafe { ($set1(*row), $set1(*row.add(1))) }; // SAFETY: six numbers per row, see above.
                    let mut ar = $fnmadd(u0i, h0i, $mul(u0r, h0r));
                    let mut ai = $fmadd(u0i, h0r, $mul(u0r, h0i));
                    let (u1r, u1i) = unsafe { ($set1(*row.add(2)), $set1(*row.add(3))) }; // SAFETY: six numbers per row, see above.
                    ar = $fmadd(u1r, h1r, ar); ar = $fnmadd(u1i, h1i, ar);
                    ai = $fmadd(u1r, h1i, ai); ai = $fmadd(u1i, h1r, ai);
                    let (u2r, u2i) = unsafe { ($set1(*row.add(4)), $set1(*row.add(5))) }; // SAFETY: six numbers per row, see above.
                    ar = $fmadd(u2r, h2r, ar); ar = $fnmadd(u2i, h2i, ar);
                    ai = $fmadd(u2r, h2i, ai); ai = $fmadd(u2i, h2r, ai);
                    let p_hi = (half_sp*3 + ci)*2*$W;
                    let p_lo = (q_sp*3 + ci)*2*$W;
                    unsafe { // SAFETY: these offsets stay inside the 24 * W numbers of dst.
                        $store(dst.add(p_hi), $add($load(dst.add(p_hi)), ar));
                        $store(dst.add(p_hi + $W), $add($load(dst.add(p_hi + $W)), ai));
                        let (lr, li) = ($load(dst.add(p_lo)), $load(dst.add(p_lo + $W)));
                        let (nr, ni) = match rmode {
                            0 => ($add(lr, ar), $add(li, ai)),
                            1 => ($sub(lr, ar), $sub(li, ai)),
                            2 => ($sub(lr, ai), $add(li, ar)),
                            _ => ($add(lr, ai), $sub(li, ar)),
                        };
                        $store(dst.add(p_lo), nr);
                        $store(dst.add(p_lo + $W), ni);
                    }
                }
            }
        }

        /// Spill-free AVX2 mRHS site-local 6x6 (+) 6x6 Hermitian clover: `dst = cl*src + beta*dst` (`beta in {0,-1,1}`).
        /// # Safety
        /// Caller verified AVX2+FMA; `src` and `dst` have >= `24 * W` elements.
        #[cfg(target_arch = "x86_64")]
        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn $clover(src: *const $T, dst: *mut $T, cl: *const $Cl, beta: $T) {
            let cl = unsafe { &*cl }; // SAFETY: the caller passes a live clover block.
            let vb = $set1(beta);
            for h in 0..2usize {
                let base_sp = h * 2;
                let off = |k: usize| ((base_sp + k / 3) * 3 + (k % 3)) * 2 * $W;
                for r in 0..6usize {
                    let dr = $set1(cl.d[h][r]);
                    let pr = off(r);
                    let (mut ar, mut ai) = unsafe { // SAFETY: r < 6 keeps both loads inside the 24 * W numbers of src.
                        ($mul(dr, $load(src.add(pr))), $mul(dr, $load(src.add(pr + $W))))
                    };
                    if beta != 0.0 as $T {
                        unsafe { // SAFETY: r < 6 keeps both loads inside the 24 * W numbers of dst.
                            ar = $fmadd(vb, $load(dst.add(pr)), ar);
                            ai = $fmadd(vb, $load(dst.add(pr + $W)), ai);
                        }
                    }
                    // Lower triangle c < r: conj(u[idx(c, r)])
                    for c in 0..r {
                        let idx = c * 5 - (c * c.saturating_sub(1)) / 2 + (r - c - 1);
                        let (mr, mi) = ($set1(cl.u[h][idx][0]), $set1(-cl.u[h][idx][1]));
                        let pc = off(c);
                        let (vr, vi) = unsafe { ($load(src.add(pc)), $load(src.add(pc + $W))) }; // SAFETY: c < 6 keeps both loads inside the 24 * W numbers of src.
                        ar = $fmadd(mr, vr, ar); ar = $fnmadd(mi, vi, ar);
                        ai = $fmadd(mr, vi, ai); ai = $fmadd(mi, vr, ai);
                    }
                    // Upper triangle c > r: u[idx(r, c)]
                    let base_u = r * 5 - (r * r.saturating_sub(1)) / 2;
                    for c in (r + 1)..6 {
                        let idx = base_u + (c - r - 1);
                        let (mr, mi) = ($set1(cl.u[h][idx][0]), $set1(cl.u[h][idx][1]));
                        let pc = off(c);
                        let (vr, vi) = unsafe { ($load(src.add(pc)), $load(src.add(pc + $W))) }; // SAFETY: c < 6 keeps both loads inside the 24 * W numbers of src.
                        ar = $fmadd(mr, vr, ar); ar = $fnmadd(mi, vi, ar);
                        ai = $fmadd(mr, vi, ai); ai = $fmadd(mi, vr, ai);
                    }
                    unsafe { // SAFETY: r < 6 keeps both stores inside the 24 * W numbers of dst.
                        $store(dst.add(pr), ar);
                        $store(dst.add(pr + $W), ai);
                    }
                }
            }
        }
    };
}

define_avx2_kernels!(
    fn bismuth_ukr_dslash_f32_w8, fn bismuth_ukr_clover_f32_w8, f32, 8, __m256, CloverF32,
    _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps,
    _mm256_fmadd_ps, _mm256_fnmadd_ps
);
define_avx2_kernels!(
    fn bismuth_ukr_dslash_f32_w4, fn bismuth_ukr_clover_f32_w4, f32, 4, __m128, CloverF32,
    _mm_set1_ps, _mm_loadu_ps, _mm_storeu_ps, _mm_add_ps, _mm_sub_ps, _mm_mul_ps,
    _mm_fmadd_ps, _mm_fnmadd_ps
);
define_avx2_kernels!(
    fn bismuth_ukr_dslash_f64_w4, fn bismuth_ukr_clover_f64_w4, f64, 4, __m256d, CloverF64,
    _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd,
    _mm256_fmadd_pd, _mm256_fnmadd_pd
);

pub(super) fn check_op_invariants(op: &DiracOp) {
    let (v, h) = (op.lat.vol, op.lat.half);
    assert_eq!(v, h * 2);
    assert!(op.lat.fwd.len() == v && op.lat.bwd.len() == v && op.t_wrap.len() == v);
    assert!(op.links12_f32.len() == v * 4 && op.links12_f64.len() == v * 4);
    assert!(op.clover_f32.len() == v && op.clover_inv_f32.len() == v && op.clover_f64.len() == v && op.clover_inv_f64.len() == v);
    for id in 0..v {
        for mu in 0..4 {
            assert!(op.lat.fwd[id][mu] < h && op.lat.bwd[id][mu] < h, "corrupt lattice neighbor index");
        }
    }
}

/// (q0_sp, q1_sp, pmode0, pmode1, rmode0, rmode1) for (mu, plus).
const HOP_CFG: [[(usize, usize, u8, u8, u8, u8); 2]; 4] = [
    [(2, 3, 0, 0, 0, 0), (2, 3, 1, 1, 1, 1)],
    [(3, 2, 2, 2, 3, 3), (3, 2, 3, 3, 2, 2)],
    [(3, 2, 0, 1, 0, 1), (3, 2, 1, 0, 1, 0)],
    [(2, 3, 2, 3, 3, 2), (2, 3, 3, 2, 2, 3)],
];

#[inline(always)]
fn prep_u_f32(p: &[f32; 12], dag: bool, s: f32) -> [f32; 18] {
    let u = unpack12_f32(p);
    let mut o = [0.0f32; 18];
    for r in 0..3 { for c in 0..3 {
        if !dag { o[r*6 + c*2] = u[r*6 + c*2] * s; o[r*6 + c*2 + 1] = u[r*6 + c*2 + 1] * s; }
        else    { o[r*6 + c*2] = u[c*6 + r*2] * s; o[r*6 + c*2 + 1] = -u[c*6 + r*2 + 1] * s; }
    }}
    o
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prep_u_f64(p: &[f64; 12], dag: bool, s: f64) -> [f64; 18] {
    let u = unpack12_f64(p);
    let mut o = [0.0f64; 18];
    for r in 0..3 { for c in 0..3 {
        if !dag { o[r*6 + c*2] = u[r*6 + c*2] * s; o[r*6 + c*2 + 1] = u[r*6 + c*2 + 1] * s; }
        else    { o[r*6 + c*2] = u[c*6 + r*2] * s; o[r*6 + c*2 + 1] = -u[c*6 + r*2 + 1] * s; }
    }}
    o
}

#[derive(Clone, Copy)] struct SendPtr<T>(*mut T);
impl<T> SendPtr<T> { #[inline(always)] fn ptr(self) -> *mut T { self.0 } }
unsafe impl<T> Send for SendPtr<T> {} // SAFETY: threads write disjoint sites, and the borrowed memory outlives the parallel call.
unsafe impl<T> Sync for SendPtr<T> {}

/// Portable lane-by-lane fallbacks for CPUs without AVX2+FMA; callers have validated the operator and all lengths.
impl DiracOp {
    fn hop_fused_portable_f32<const W: usize>(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f32, W>,
        x_diag: Option<&MrhsHalf<f32, W>>, y_out: &mut MrhsHalf<f32, W>,
    ) {
        let stride = 24 * W;
        let lane = |v: &MrhsHalf<f32, W>, l: usize| -> Vec<[f32; 24]> {
            v.data.chunks_exact(stride).map(|site| core::array::from_fn(|k| site[k * W + l])).collect()
        };
        let mut y = vec![[0.0f32; 24]; x_in.half];
        for l in 0..W {
            let xd = x_diag.map(|d| lane(d, l));
            self.apply_hop_fused_single_f32(parity_out, inv_clover, &lane(x_in, l), xd.as_deref(), &mut y);
            for (site, v) in y_out.data.chunks_exact_mut(stride).zip(&y) { for k in 0..24 { site[k * W + l] = v[k]; } }
        }
    }

    fn hop_fused_portable_f64_w4(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f64, 4>,
        x_diag: Option<&MrhsHalf<f64, 4>>, y_out: &mut MrhsHalf<f64, 4>,
    ) {
        // Lanes 0..4 hold the input (reused for the result), lanes 4..8 the diagonal term.
        let mut f = vec![vec![[[[0.0f64; 2]; 3]; 4]; x_in.half]; 8];
        let (xs, ds) = f.split_at_mut(4);
        let mut hop = vec![[[[0.0f64; 2]; 3]; 4]; x_in.half];
        x_in.unpack_to(&mut xs.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>());
        if let Some(d) = x_diag { d.unpack_to(&mut ds.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>()); }
        for (x, d) in xs.iter_mut().zip(ds.iter()) {
            self.apply_hop(parity_out, x, &mut hop);
            if x_diag.is_some() {
                self.apply_clover(parity_out, inv_clover, d, x);
                for (a, b) in x.as_flattened_mut().as_flattened_mut().as_flattened_mut().iter_mut().zip(hop.as_flattened().as_flattened().as_flattened()) { *a -= b; }
            } else if inv_clover { self.apply_clover(parity_out, true, &hop, x); } else { x.copy_from_slice(&hop); }
        }
        y_out.pack_from(&xs.iter().map(|v| v.as_slice()).collect::<Vec<_>>());
    }
}

/// Fused L1d-hot `y_o = A_oo^{-1} D_oe x_e` (or `y_e = A_ee x_e - D_eo y_o`) for `W=8`/`W=4` f32 on 24 cores.
impl DiracOp {
    fn apply_hop_fused_f32<const W: usize>(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f32, W>,
        x_diag: Option<&MrhsHalf<f32, W>>, y_out: &mut MrhsHalf<f32, W>,
    ) {
        assert!(parity_out < 2);
        let (half, stride) = (self.lat.half, 24 * W);
        check_op_invariants(self);
        assert!(x_in.half == half && x_in.data.len() == half * stride);
        assert!(y_out.half == half && y_out.data.len() == half * stride);
        if let Some(xd) = x_diag { assert!(xd.half == half && xd.data.len() == half * stride); }
        #[cfg(target_arch = "x86_64")]
        if crate::avx2_fma() {
            return self.hop_fused_avx_f32::<W>(parity_out, inv_clover, x_in, x_diag, y_out);
        }
        self.hop_fused_portable_f32::<W>(parity_out, inv_clover, x_in, x_diag, y_out)
    }

    pub fn apply_hop_fused_f32_w8(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f32, 8>,
        x_diag: Option<&MrhsHalf<f32, 8>>, y_out: &mut MrhsHalf<f32, 8>,
    ) {
        self.apply_hop_fused_f32::<8>(parity_out, inv_clover, x_in, x_diag, y_out)
    }

    pub fn apply_hop_fused_f32_w4(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f32, 4>,
        x_diag: Option<&MrhsHalf<f32, 4>>, y_out: &mut MrhsHalf<f32, 4>,
    ) {
        self.apply_hop_fused_f32::<4>(parity_out, inv_clover, x_in, x_diag, y_out)
    }

    #[cfg(target_arch = "x86_64")]
    fn hop_fused_avx_f32<const W: usize>(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f32, W>,
        x_diag: Option<&MrhsHalf<f32, W>>, y_out: &mut MrhsHalf<f32, W>,
    ) {
        let (half, stride) = (self.lat.half, 24 * W);
        let base_out = parity_out * half;
        let base_in = (1 - parity_out) * half;
        let cl = if inv_clover { &self.clover_inv_f32 } else { &self.clover_f32 };
        let next = AtomicUsize::new(0);
        let yp = SendPtr(y_out.data.as_mut_ptr());
        let xp = SendPtr(x_in.data.as_ptr() as *mut f32);
        let dp = x_diag.map(|d| SendPtr(d.data.as_ptr() as *mut f32));
        let chunk = 64usize;
        let nthr = if half >= 256 { pool::threads() } else { 1 };
        pool::run(nthr, &|| {
            let mut l1 = [0.0f32; 192];
            loop {
                let s0 = next.fetch_add(chunk, Ordering::Relaxed);
                if s0 >= half { break; }
                let s1 = (s0 + chunk).min(half);
                for s in s0..s1 {
                    let id = base_out + s;
                    let wrap = self.t_wrap[id];
                    l1[..stride].fill(0.0);
                    for mu in 0..4 {
                        let nf = self.lat.fwd[id][mu];
                        let nb = self.lat.bwd[id][mu];
                        let sf = if (wrap & 4) != 0 || (mu == 0 && (wrap & 8) != 0) { 0.0f32 } else if mu == 0 && (wrap & 1) != 0 { 0.5f32 } else { -0.5f32 };
                        let sb = if (wrap & 4) != 0 || (mu == 0 && (wrap & 16) != 0) { 0.0f32 } else if mu == 0 && (wrap & 2) != 0 { 0.5f32 } else { -0.5f32 };
                        let uf = prep_u_f32(&self.links12_f32[id * 4 + mu], false, sf);
                        let ub = prep_u_f32(&self.links12_f32[(base_in + nb) * 4 + mu], true, sb);
                        let (cf, cb) = (HOP_CFG[mu][0], HOP_CFG[mu][1]);
                        // SAFETY: AVX2+FMA verified at runtime; pointers are strictly in bounds for W in {4, 8}.
                        unsafe {
                            if W == 4 {
                                bismuth_ukr_dslash_f32_w4(xp.ptr().add(nf * stride), l1.as_mut_ptr(), uf.as_ptr(), cf.0, cf.1, cf.2, cf.3, cf.4, cf.5);
                                bismuth_ukr_dslash_f32_w4(xp.ptr().add(nb * stride), l1.as_mut_ptr(), ub.as_ptr(), cb.0, cb.1, cb.2, cb.3, cb.4, cb.5);
                            } else {
                                bismuth_ukr_dslash_f32_w8(xp.ptr().add(nf * stride), l1.as_mut_ptr(), uf.as_ptr(), cf.0, cf.1, cf.2, cf.3, cf.4, cf.5);
                                bismuth_ukr_dslash_f32_w8(xp.ptr().add(nb * stride), l1.as_mut_ptr(), ub.as_ptr(), cb.0, cb.1, cb.2, cb.3, cb.4, cb.5);
                            }
                        }
                    }
                    // SAFETY: l1[..stride] and yp+s*stride have `stride` initialized f32s.
                    unsafe {
                        let out_ptr = yp.ptr().add(s * stride);
                        if let Some(dptr) = dp {
                            core::ptr::copy_nonoverlapping(l1.as_ptr(), out_ptr, stride);
                            if W == 4 { bismuth_ukr_clover_f32_w4(dptr.ptr().add(s * stride), out_ptr, &cl[id], -1.0); }
                            else { bismuth_ukr_clover_f32_w8(dptr.ptr().add(s * stride), out_ptr, &cl[id], -1.0); }
                        } else if inv_clover {
                            if W == 4 { bismuth_ukr_clover_f32_w4(l1.as_ptr(), out_ptr, &cl[id], 0.0); }
                            else { bismuth_ukr_clover_f32_w8(l1.as_ptr(), out_ptr, &cl[id], 0.0); }
                        } else {
                            core::ptr::copy_nonoverlapping(l1.as_ptr(), out_ptr, stride);
                        }
                    }
                }
            }
        });
    }

    pub fn apply_schur_f32_w8(&self, xe: &MrhsHalf<f32, 8>, ye: &mut MrhsHalf<f32, 8>, tmp_o: &mut MrhsHalf<f32, 8>) {
        self.apply_hop_fused_f32_w8(1, true, xe, None, tmp_o);
        self.apply_hop_fused_f32_w8(0, false, tmp_o, Some(xe), ye);
    }

    pub fn apply_schur_f32_w4(&self, xe: &MrhsHalf<f32, 4>, ye: &mut MrhsHalf<f32, 4>, tmp_o: &mut MrhsHalf<f32, 4>) {
        self.apply_hop_fused_f32_w4(1, true, xe, None, tmp_o);
        self.apply_hop_fused_f32_w4(0, false, tmp_o, Some(xe), ye);
    }

    pub fn apply_hop_fused_f64_w4(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f64, 4>,
        x_diag: Option<&MrhsHalf<f64, 4>>, y_out: &mut MrhsHalf<f64, 4>,
    ) {
        assert!(parity_out < 2);
        let half = self.lat.half;
        check_op_invariants(self);
        assert!(x_in.half == half && x_in.data.len() == half * 96);
        assert!(y_out.half == half && y_out.data.len() == half * 96);
        if let Some(xd) = x_diag { assert!(xd.half == half && xd.data.len() == half * 96); }
        #[cfg(target_arch = "x86_64")]
        if crate::avx2_fma() {
            return self.hop_fused_avx_f64_w4(parity_out, inv_clover, x_in, x_diag, y_out);
        }
        self.hop_fused_portable_f64_w4(parity_out, inv_clover, x_in, x_diag, y_out)
    }

    #[cfg(target_arch = "x86_64")]
    fn hop_fused_avx_f64_w4(
        &self, parity_out: usize, inv_clover: bool, x_in: &MrhsHalf<f64, 4>,
        x_diag: Option<&MrhsHalf<f64, 4>>, y_out: &mut MrhsHalf<f64, 4>,
    ) {
        let half = self.lat.half;
        let base_out = parity_out * half;
        let base_in = (1 - parity_out) * half;
        let cl = if inv_clover { &self.clover_inv_f64 } else { &self.clover_f64 };
        let next = AtomicUsize::new(0);
        let yp = SendPtr(y_out.data.as_mut_ptr());
        let xp = SendPtr(x_in.data.as_ptr() as *mut f64);
        let dp = x_diag.map(|d| SendPtr(d.data.as_ptr() as *mut f64));
        let chunk = 64usize;
        let nthr = if half >= 256 { pool::threads() } else { 1 };
        pool::run(nthr, &|| {
            let mut l1 = [0.0f64; 96];
            loop {
                let s0 = next.fetch_add(chunk, Ordering::Relaxed);
                if s0 >= half { break; }
                let s1 = (s0 + chunk).min(half);
                for s in s0..s1 {
                    let id = base_out + s;
                    let wrap = self.t_wrap[id];
                    l1.fill(0.0);
                    for mu in 0..4 {
                        let nf = self.lat.fwd[id][mu];
                        let nb = self.lat.bwd[id][mu];
                        let sf = if (wrap & 4) != 0 || (mu == 0 && (wrap & 8) != 0) { 0.0f64 } else if mu == 0 && (wrap & 1) != 0 { 0.5f64 } else { -0.5f64 };
                        let sb = if (wrap & 4) != 0 || (mu == 0 && (wrap & 16) != 0) { 0.0f64 } else if mu == 0 && (wrap & 2) != 0 { 0.5f64 } else { -0.5f64 };
                        let uf = prep_u_f64(&self.links12_f64[id * 4 + mu], false, sf);
                        let ub = prep_u_f64(&self.links12_f64[(base_in + nb) * 4 + mu], true, sb);
                        let (cf, cb) = (HOP_CFG[mu][0], HOP_CFG[mu][1]);
                        // SAFETY: AVX2+FMA verified; pointers in bounds.
                        unsafe {
                            bismuth_ukr_dslash_f64_w4(xp.ptr().add(nf * 96), l1.as_mut_ptr(), uf.as_ptr(), cf.0, cf.1, cf.2, cf.3, cf.4, cf.5);
                            bismuth_ukr_dslash_f64_w4(xp.ptr().add(nb * 96), l1.as_mut_ptr(), ub.as_ptr(), cb.0, cb.1, cb.2, cb.3, cb.4, cb.5);
                        }
                    }
                    // SAFETY: l1 and yp+s*96 have 96 initialized f64s.
                    unsafe {
                        let out_ptr = yp.ptr().add(s * 96);
                        if let Some(dptr) = dp {
                            core::ptr::copy_nonoverlapping(l1.as_ptr(), out_ptr, 96);
                            bismuth_ukr_clover_f64_w4(dptr.ptr().add(s * 96), out_ptr, &cl[id], -1.0);
                        } else if inv_clover {
                            bismuth_ukr_clover_f64_w4(l1.as_ptr(), out_ptr, &cl[id], 0.0);
                        } else {
                            core::ptr::copy_nonoverlapping(l1.as_ptr(), out_ptr, 96);
                        }
                    }
                }
            }
        });
    }

    pub fn apply_schur_f64_w4(&self, xe: &MrhsHalf<f64, 4>, ye: &mut MrhsHalf<f64, 4>, tmp_o: &mut MrhsHalf<f64, 4>) {
        self.apply_hop_fused_f64_w4(1, true, xe, None, tmp_o);
        self.apply_hop_fused_f64_w4(0, false, tmp_o, Some(xe), ye);
    }

    /// Multi-tile `W=8` f32 fused hop+clover: reuses unpacked SU(3) links & clover across `nb` tiles (`R = 8*nb`).
    pub fn apply_hop_fused_batch_f32(
        &self, parity_out: usize, inv_clover: bool, x_in: &[MrhsHalf<f32, 8>],
        x_diag: Option<&[MrhsHalf<f32, 8>]>, y_out: &mut [MrhsHalf<f32, 8>],
    ) {
        let nb = x_in.len();
        assert!(nb > 0 && y_out.len() == nb && parity_out < 2);
        if nb == 1 {
            return self.apply_hop_fused_f32_w8(parity_out, inv_clover, &x_in[0], x_diag.map(|d| &d[0]), &mut y_out[0]);
        }
        check_op_invariants(self);
        let half = self.lat.half;
        for b in 0..nb {
            assert!(x_in[b].half == half && x_in[b].data.len() == half * 192);
            assert!(y_out[b].half == half && y_out[b].data.len() == half * 192);
        }
        if let Some(xd) = x_diag {
            assert_eq!(xd.len(), nb);
            for b in 0..nb { assert!(xd[b].half == half && xd[b].data.len() == half * 192); }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::avx2_fma() {
            return self.hop_fused_batch_avx_f32(parity_out, inv_clover, x_in, x_diag, y_out);
        }
        for b in 0..nb {
            self.hop_fused_portable_f32::<8>(parity_out, inv_clover, &x_in[b], x_diag.map(|d| &d[b]), &mut y_out[b]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn hop_fused_batch_avx_f32(
        &self, parity_out: usize, inv_clover: bool, x_in: &[MrhsHalf<f32, 8>],
        x_diag: Option<&[MrhsHalf<f32, 8>]>, y_out: &mut [MrhsHalf<f32, 8>],
    ) {
        let (half, nb) = (self.lat.half, x_in.len());
        let (base_out, base_in) = (parity_out * half, (1 - parity_out) * half);
        let cl = if inv_clover { &self.clover_inv_f32 } else { &self.clover_f32 };
        let next = AtomicUsize::new(0);
        let xps: Vec<SendPtr<f32>> = x_in.iter().map(|v| SendPtr(v.data.as_ptr() as *mut f32)).collect();
        let yps: Vec<SendPtr<f32>> = y_out.iter_mut().map(|v| SendPtr(v.data.as_mut_ptr())).collect();
        let dps: Vec<SendPtr<f32>> = x_diag.map(|d| d.iter().map(|v| SendPtr(v.data.as_ptr() as *mut f32)).collect()).unwrap_or_default();
        let has_diag = x_diag.is_some();
        let chunk = 64usize;
        let nthr = if half >= 256 { pool::threads() } else { 1 };
        pool::run(nthr, &|| {
            let mut l1 = vec![0.0f32; nb * 192];
            let mut ufs = [[0.0f32; 18]; 4];
            let mut ubs = [[0.0f32; 18]; 4];
            loop {
                let s0 = next.fetch_add(chunk, Ordering::Relaxed);
                if s0 >= half { break; }
                let s1 = (s0 + chunk).min(half);
                for s in s0..s1 {
                    let id = base_out + s;
                    let wrap = self.t_wrap[id];
                    let (fwd_s, bwd_s) = (self.lat.fwd[id], self.lat.bwd[id]);
                    for mu in 0..4 {
                        let sf = if (wrap & 4) != 0 || (mu == 0 && (wrap & 8) != 0) { 0.0f32 } else if mu == 0 && (wrap & 1) != 0 { 0.5f32 } else { -0.5f32 };
                        let sb = if (wrap & 4) != 0 || (mu == 0 && (wrap & 16) != 0) { 0.0f32 } else if mu == 0 && (wrap & 2) != 0 { 0.5f32 } else { -0.5f32 };
                        ufs[mu] = prep_u_f32(&self.links12_f32[id * 4 + mu], false, sf);
                        ubs[mu] = prep_u_f32(&self.links12_f32[(base_in + bwd_s[mu]) * 4 + mu], true, sb);
                    }
                    for b in 0..nb {
                        let buf = &mut l1[b * 192..(b + 1) * 192];
                        buf.fill(0.0);
                        let xp = xps[b].ptr();
                        for mu in 0..4 {
                            let (cf, cb) = (HOP_CFG[mu][0], HOP_CFG[mu][1]);
                            // SAFETY: AVX2+FMA verified; pointers in bounds.
                            unsafe {
                                bismuth_ukr_dslash_f32_w8(xp.add(fwd_s[mu] * 192), buf.as_mut_ptr(), ufs[mu].as_ptr(), cf.0, cf.1, cf.2, cf.3, cf.4, cf.5);
                                bismuth_ukr_dslash_f32_w8(xp.add(bwd_s[mu] * 192), buf.as_mut_ptr(), ubs[mu].as_ptr(), cb.0, cb.1, cb.2, cb.3, cb.4, cb.5);
                            }
                        }
                        // SAFETY: buf and out_ptr have 192 initialized f32s.
                        unsafe {
                            let out_ptr = yps[b].ptr().add(s * 192);
                            if has_diag {
                                core::ptr::copy_nonoverlapping(buf.as_ptr(), out_ptr, 192);
                                bismuth_ukr_clover_f32_w8(dps[b].ptr().add(s * 192), out_ptr, &cl[id], -1.0);
                            } else if inv_clover {
                                bismuth_ukr_clover_f32_w8(buf.as_ptr(), out_ptr, &cl[id], 0.0);
                            } else {
                                core::ptr::copy_nonoverlapping(buf.as_ptr(), out_ptr, 192);
                            }
                        }
                    }
                }
            }
        });
    }

    pub fn apply_schur_batch_f32(&self, xe: &[MrhsHalf<f32, 8>], ye: &mut [MrhsHalf<f32, 8>], tmp_o: &mut [MrhsHalf<f32, 8>]) {
        self.apply_hop_fused_batch_f32(1, true, xe, None, tmp_o);
        self.apply_hop_fused_batch_f32(0, false, tmp_o, Some(xe), ye);
    }

    /// Fair optimized 24-core fused single-RHS f32 baseline (same L1d clover fusion, 12-float SU(3), spin-proj, dynamic stealing).
    pub fn apply_hop_fused_single_f32(
        &self, parity_out: usize, inv_clover: bool, x_in: &[[f32; 24]],
        x_diag: Option<&[[f32; 24]]>, y_out: &mut [[f32; 24]],
    ) {
        assert!(parity_out < 2);
        check_op_invariants(self);
        let half = self.lat.half;
        assert!(x_in.len() == half && y_out.len() == half);
        if let Some(xd) = x_diag { assert_eq!(xd.len(), half); }
        let (base_out, base_in) = (parity_out * half, (1 - parity_out) * half);
        let cl = if inv_clover { &self.clover_inv_f32 } else { &self.clover_f32 };
        let next = AtomicUsize::new(0);
        let yp = SendPtr(y_out.as_mut_ptr() as *mut [f32; 24]);
        let chunk = 64usize;
        let nthr = if half >= 256 { pool::threads() } else { 1 };
        pool::run(nthr, &|| {
            loop {
                let s0 = next.fetch_add(chunk, Ordering::Relaxed);
                if s0 >= half { break; }
                let s1 = (s0 + chunk).min(half);
                for s in s0..s1 {
                    let id = base_out + s;
                    let wrap = self.t_wrap[id];
                    let mut acc = [0.0f32; 24];
                    for mu in 0..4 {
                        let nf = self.lat.fwd[id][mu];
                        let nb = self.lat.bwd[id][mu];
                        let sf = if (wrap & 4) != 0 || (mu == 0 && (wrap & 8) != 0) { 0.0f32 } else if mu == 0 && (wrap & 1) != 0 { 0.5f32 } else { -0.5f32 };
                        let sb = if (wrap & 4) != 0 || (mu == 0 && (wrap & 16) != 0) { 0.0f32 } else if mu == 0 && (wrap & 2) != 0 { 0.5f32 } else { -0.5f32 };
                        let uf = prep_u_f32(&self.links12_f32[id * 4 + mu], false, sf);
                        let ub = prep_u_f32(&self.links12_f32[(base_in + nb) * 4 + mu], true, sb);
                        single_hop_f32(&x_in[nf], &mut acc, &uf, HOP_CFG[mu][0]);
                        single_hop_f32(&x_in[nb], &mut acc, &ub, HOP_CFG[mu][1]);
                    }
                    let out = if let Some(xd) = x_diag {
                        let mut c = clover_single_f32(&cl[id], &xd[s]);
                        for i in 0..24 { c[i] -= acc[i]; }
                        c
                    } else if inv_clover {
                        clover_single_f32(&cl[id], &acc)
                    } else {
                        acc
                    };
                    // SAFETY: disjoint site index s in [s0, s1).
                    unsafe { *yp.ptr().add(s) = out; }
                }
            }
        });
    }

    pub fn apply_schur_single_f32(&self, xe: &[[f32; 24]], ye: &mut [[f32; 24]], tmp_o: &mut [[f32; 24]]) {
        self.apply_hop_fused_single_f32(1, true, xe, None, tmp_o);
        self.apply_hop_fused_single_f32(0, false, tmp_o, Some(xe), ye);
    }
}

#[inline(always)]
fn single_hop_f32(src: &[f32; 24], dst: &mut [f32; 24], u: &[f32; 18], cfg: (usize, usize, u8, u8, u8, u8)) {
    for (hs, q_sp, pm, rm) in [(0usize, cfg.0, cfg.2, cfg.4), (1usize, cfg.1, cfg.3, cfg.5)] {
        let mut hr = [0.0f32; 3]; let mut hi = [0.0f32; 3];
        for c in 0..3 {
            let (pr, pi) = (src[(hs*3 + c)*2], src[(hs*3 + c)*2 + 1]);
            let (qr, qi) = (src[(q_sp*3 + c)*2], src[(q_sp*3 + c)*2 + 1]);
            let (r, i) = match pm { 0 => (pr+qr, pi+qi), 1 => (pr-qr, pi-qi), 2 => (pr-qi, pi+qr), _ => (pr+qi, pi-qr) };
            hr[c] = r; hi[c] = i;
        }
        for ci in 0..3 {
            let b = ci * 6;
            let ar = u[b]*hr[0] - u[b+1]*hi[0] + u[b+2]*hr[1] - u[b+3]*hi[1] + u[b+4]*hr[2] - u[b+5]*hi[2];
            let ai = u[b]*hi[0] + u[b+1]*hr[0] + u[b+2]*hi[1] + u[b+3]*hr[1] + u[b+4]*hi[2] + u[b+5]*hr[2];
            let ph = (hs*3 + ci)*2; let pl = (q_sp*3 + ci)*2;
            dst[ph] += ar; dst[ph+1] += ai;
            match rm {
                0 => { dst[pl] += ar; dst[pl+1] += ai; }
                1 => { dst[pl] -= ar; dst[pl+1] -= ai; }
                2 => { dst[pl] -= ai; dst[pl+1] += ar; }
                _ => { dst[pl] += ai; dst[pl+1] -= ar; }
            }
        }
    }
}

#[inline(always)]
fn clover_single_f32(cl: &CloverF32, x: &[f32; 24]) -> [f32; 24] {
    let mut y = [0.0f32; 24];
    for h in 0..2 {
        let o = h * 12;
        for r in 0..6 {
            let (mut ar, mut ai) = (cl.d[h][r] * x[o + r*2], cl.d[h][r] * x[o + r*2 + 1]);
            for c in 0..r {
                let idx = c * 5 - (c * c.saturating_sub(1)) / 2 + (r - c - 1);
                let (mr, mi) = (cl.u[h][idx][0], -cl.u[h][idx][1]);
                let (vr, vi) = (x[o + c*2], x[o + c*2 + 1]);
                ar += mr*vr - mi*vi; ai += mr*vi + mi*vr;
            }
            let bu = r * 5 - (r * r.saturating_sub(1)) / 2;
            for c in (r + 1)..6 {
                let idx = bu + (c - r - 1);
                let (mr, mi) = (cl.u[h][idx][0], cl.u[h][idx][1]);
                let (vr, vi) = (x[o + c*2], x[o + c*2 + 1]);
                ar += mr*vr - mi*vi; ai += mr*vi + mi*vr;
            }
            y[o + r*2] = ar; y[o + r*2 + 1] = ai;
        }
    }
    y
}

#[path = "shared/mod.rs"]
pub mod shared;
