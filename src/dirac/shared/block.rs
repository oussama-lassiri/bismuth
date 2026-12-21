//! Local even/odd solve. All prefactors live with their directed edges.
use super::vector::{add, dot};
use super::*;
pub(super) struct Edge {
    pub(super) u: [f32; 18],
    pub(super) source: usize,
    pub(super) dir: usize,
}
impl Edge {
    pub(super) fn at(op: &DiracOp, id: usize, dir: usize) -> Option<Self> {
        let mu = dir / 2;
        let back = dir % 2 == 1;
        let wrap = op.t_wrap[id];
        let cut = if back { 16 } else { 8 };
        if wrap & 4 != 0 || (mu == 0 && wrap & cut != 0) {
            return None;
        }
        let opp = if id < op.lat.half { op.lat.half } else { 0 };
        let source = opp
            + if back {
                op.lat.bwd[id][mu]
            } else {
                op.lat.fwd[id][mu]
            };
        let flip = if back { 2 } else { 1 };
        let factor = if mu == 0 && wrap & flip != 0 {
            0.5
        } else {
            -0.5
        };
        let raw = &op.links12_f32[4 * (if back { source } else { id }) + mu];
        Some(Self {
            u: prep_u_f32(raw, back, factor),
            dir,
            source,
        })
    }

    #[inline]
    pub(super) fn accumulate(&self, input: &Site, out: &mut Site) {
        #[cfg(target_arch = "x86_64")]
        {
            let c = HOP_CFG[self.dir / 2][self.dir % 2];
            // SAFETY: private constructor checked AVX2/FMA, sites contain 24*8 f32,
            // link has 18 entries, and all projection indices come from HOP_CFG.
            unsafe {
                bismuth_ukr_dslash_f32_w8(
                    input.as_ptr().cast(),
                    out.as_mut_ptr().cast(),
                    self.u.as_ptr(),
                    c.0,
                    c.1,
                    c.2,
                    c.3,
                    c.4,
                    c.5,
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (input, out);
            unreachable!("prototype requires AVX2+FMA");
        }
    }
}
pub(super) struct Cell {
    pub(super) coeff: CloverF32,
    pub(super) start: usize,
    pub(super) end: usize,
}
impl Cell {
    fn hop(&self, edges: &[Edge], input: &[Site]) -> Site {
        let mut acc = ZERO;
        for edge in &edges[self.start..self.end] {
            edge.accumulate(&input[edge.source], &mut acc);
        }
        acc
    }
    fn clover(&self, input: &Site, out: &mut Site, beta: f32) {
        clover(&self.coeff, input, out, beta);
    }
}

pub(super) fn clover(coeff: &CloverF32, input: &Site, out: &mut Site, beta: f32) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as for Edge, all sites contain 192 floats. Coeff is an
    // initialized CloverF32 and input and output are disjoint.
    unsafe {
        bismuth_ukr_clover_f32_w8(input.as_ptr().cast(), out.as_mut_ptr().cast(), coeff, beta)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (coeff, input, out, beta);
        unreachable!("prototype requires AVX2+FMA");
    }
}
pub(super) struct Block {
    pub(super) cells: Vec<Cell>,
    pub(super) edges: Vec<Edge>,
    pub(super) send: Vec<usize>,
    pub(super) receive: [Vec<(usize, Edge)>; 2],
    pub(super) color: usize,
}
pub(super) struct Scratch {
    odd: Field,
    even: Field,
    pub(super) step: Field,
    pub(super) active: usize,
    pub(super) elapsed: f64,
}
impl Scratch {
    pub(super) fn new(h: usize) -> Self {
        Self {
            active: 0,
            elapsed: 0.,
            odd: vec![ZERO; h],
            even: vec![ZERO; h],
            step: vec![ZERO; 2 * h],
        }
    }
}
impl Block {
    pub(super) fn solve(&self, r: &mut [Site], z: &mut [Site], work: &mut Scratch, iters: usize) {
        let h = self.cells.len() / 2;
        let (even, odd) = self.cells.split_at(h);
        let (re, ro) = r.split_at_mut(h);
        let (xe, xo) = work.step.split_at_mut(h);
        xe.fill(ZERO);
        for i in 0..h {
            odd[i].clover(&ro[i], &mut xo[i], 0.);
            ro[i] = ZERO;
        }
        for i in 0..h {
            re[i] = sub(&re[i], &even[i].hop(&self.edges, xo));
        }
        for _ in 0..iters {
            for i in 0..h {
                let a = odd[i].hop(&self.edges, re);
                odd[i].clover(&a, &mut work.odd[i], 0.);
            }
            for i in 0..h {
                let mut a = even[i].hop(&self.edges, &work.odd);
                even[i].clover(&re[i], &mut a, -1.);
                work.even[i] = a;
            }
            let mut omega = dot(&work.even, re);
            let den = dot(&work.even, &work.even)[0];
            for row in &mut omega {
                for l in 0..8 {
                    row[l] = if den[l] > 1e-40 { row[l] / den[l] } else { 0. };
                }
            }
            add(xe, re, omega, 1.);
            add(re, &work.even, omega, -1.);
            add(xo, &work.odd, omega, -1.);
        }
        for (dst, src) in z.iter_mut().zip(&work.step) {
            for k in 0..24 {
                for l in 0..8 {
                    dst[k][l] += src[k][l];
                }
            }
        }
    }
}
