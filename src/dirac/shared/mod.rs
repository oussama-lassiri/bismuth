//! Experimental, opt-in, region-based Wilson–Clover solver.
//!
//! Keep one [Solver] for a stream of related right-hand sides. Group the
//! four spins of each spatial vector together. The original batched solver
//! remains available, and is used if a trial cannot be certified.
//! Memory is bounded in the length of the stream, not the lattice volume.
use super::{
    bismuth_ukr_clover_f32_w8, bismuth_ukr_dslash_f32_w8, check_op_invariants, has_avx2_fma,
    prep_u_f32, HOP_CFG,
};
use crate::dirac::{
    clover::CloverF32,
    op::{DiracOp, Spinor},
    Lattice,
};
use crate::pool;
use std::sync::Mutex;
mod block;
mod coarse;
use block::{Block, Cell, Edge, Scratch};
mod history;
mod krylov;
mod vector;
pub use krylov::{Config, Report, Solver};
use vector::sub;
type Lane = [f32; 8];
type Site = [Lane; 24];
type Field = Vec<Site>;
const ZERO: Site = [[0.; 8]; 24];
type Coeff = [[f64; 8]; 2];

fn parallel<I: Iterator + Send>(parts: I, f: impl Fn(I::Item) + Sync) {
    let count = parts.size_hint().0.max(1).min(pool::threads());
    let iter = Mutex::new(parts);
    pool::run(count, &|| loop {
        let Some(item) = iter.lock().unwrap().next() else {
            break;
        };
        f(item);
    })
}

/// Non-overlapping components of local_s. Remaining local time includes
/// scratch allocation and input/output copies. Setup is charged separately.
#[derive(Default, Debug, Clone, Copy)]
pub struct Profile {
    pub interior_s: f64,
    /// Sum over phases of the average and maximum chunk times. The
    /// difference includes load imbalance, not just scheduler waiting.
    pub mean_chunk_s: f64,
    pub max_chunk_s: f64,
    pub active_blocks: usize,
    pub peak_blocks: usize,
    pub exchange_s: f64,
    pub norm_s: f64,
    pub transfer_s: f64,
    pub coarse_s: f64,
    pub coarse_steps: usize,
}

impl Profile {
    fn merge(&mut self, other: Self) {
        self.interior_s += other.interior_s;
        self.mean_chunk_s += other.mean_chunk_s;
        self.max_chunk_s += other.max_chunk_s;
        self.active_blocks += other.active_blocks;
        self.peak_blocks += other.peak_blocks;
        self.exchange_s += other.exchange_s;
        self.norm_s += other.norm_s;
        self.transfer_s += other.transfer_s;
        self.coarse_s += other.coarse_s;
        self.coarse_steps += other.coarse_steps;
    }
}

/// One immutable operator per workspace. The borrow prevents changes to
/// gauge, mass, boundaries or neighbour indices while the cache is live.
struct Patches<'a> {
    op: &'a DiracOp,
    ids: Vec<usize>,
    blocks: Vec<Block>,
    face: Field,
    scratch: Vec<Scratch>,
    width: usize,
    stride: usize,
    grid: Option<coarse::Grid>,
    window: usize,
    profile: Profile,
}
impl<'a> Patches<'a> {
    pub fn new(op: &'a DiracOp, shape: [usize; 4]) -> Self {
        assert!(has_avx2_fma(), "prototype requires AVX2+FMA");
        check_op_invariants(op);
        let lat = &op.lat;
        let width = shape.iter().product::<usize>();
        let dims = std::array::from_fn::<_, 4, _>(|mu| {
            let b = shape[mu];
            assert!(b >= 2 && b % 2 == 0 && lat.dims[mu] % b == 0);
            lat.dims[mu] / b
        });
        let count = lat.vol / width;
        let mut groups = vec![Vec::with_capacity(width); count];
        let mut colors = vec![0; count];
        let mut loc = vec![0; lat.vol];
        for id in 0..lat.vol {
            let coords = Lattice::coords_of(lat.dims, lat.lex_of_eo[id]);
            let mut blk = 0;
            let mut color = 0;
            for k in 0..4 {
                let b = coords[k] / shape[k];
                blk = blk * dims[k] + b;
                color ^= b & 1;
            }
            colors[blk] = color;
            let index = groups[blk].len();
            assert_eq!(index / (width / 2), id / lat.half);
            loc[id] = blk * width + index;
            groups[blk].push(id);
        }
        let ids: Vec<usize> = groups.into_iter().flatten().collect();
        let mut offsets = vec![usize::MAX; lat.vol];
        let mut send = vec![Vec::new(); count];
        let mut blocks = Vec::with_capacity(count);
        for (b, sites) in ids.chunks_exact(width).enumerate() {
            let mut edges = Vec::new();
            let mut cells = Vec::with_capacity(width);
            let mut receive = [vec![], vec![]];
            for (p, &id) in sites.iter().enumerate() {
                let start = edges.len();
                for dir in 0..8 {
                    let Some(Edge { source: src, u, .. }) = Edge::at(op, id, dir) else {
                        continue;
                    };
                    let other = loc[src] / width;
                    let j = loc[src] % width;
                    if other == b {
                        edges.push(Edge {
                            u,
                            source: j % (width / 2),
                            dir,
                        });
                    } else {
                        if offsets[src] == usize::MAX {
                            offsets[src] = send[other].len();
                            send[other].push(j);
                        }
                        let edge = Edge {
                            u,
                            source: src,
                            dir,
                        };
                        receive[colors[other]].push((p, edge));
                    }
                }
                let coeff = if id < lat.half {
                    op.clover_f32[id]
                } else {
                    op.clover_inv_f32[id]
                };
                cells.push(Cell {
                    coeff,
                    start,
                    end: edges.len(),
                });
            }
            blocks.push(Block {
                cells,
                edges,
                send: vec![],
                receive,
                color: colors[b],
            });
        }
        let stride = send.iter().map(Vec::len).max().unwrap().max(1);
        for (block, send) in blocks.iter_mut().zip(send) {
            block.send = send;
            for (_, edge) in block.receive.iter_mut().flatten() {
                let id = edge.source;
                edge.source = loc[id] / width * stride + offsets[id];
                for a in &mut edge.u {
                    *a = -*a;
                }
            }
        }
        let nthr = pool::threads().min(count);
        let scratch = (0..nthr).map(|_| Scratch::new(width / 2)).collect();
        Self {
            op,
            ids,
            blocks,

            face: vec![ZERO; count * stride],
            scratch,
            width,
            stride,
            grid: None,
            window: 2,
            profile: Profile::default(),
        }
    }

    /// The two phases are deliberately separate. Even when an odd number of
    /// blocks wraps to the same color, no peer can observe a partial update.
    fn sweep(&mut self, r: &mut [Site], z: &mut [Site], iters: usize) {
        let n = self.blocks.len().div_ceil(self.scratch.len());
        let w = self.width;
        let stride = self.stride;
        for color in 0..2 {
            let start = std::time::Instant::now();
            let parts = self
                .blocks
                .chunks(n)
                .zip(self.scratch.iter_mut())
                .zip(r.chunks_mut(w * n))
                .zip(z.chunks_mut(w * n))
                .zip(self.face.chunks_mut(stride * n));
            parallel(parts, |((((blocks, work), res), out), face)| {
                let clock = std::time::Instant::now();
                work.active = 0;
                for (j, b) in blocks.iter().enumerate() {
                    if b.color != color {
                        continue;
                    }
                    let span = j * w..(j + 1) * w;
                    // A localized source often cannot yet reach this region.
                    // Clear the outbound face: last sweep's data must not leak.
                    if res[span.clone()]
                        .iter()
                        .flatten()
                        .flatten()
                        .all(|&x| x == 0.)
                    {
                        face[j * stride..j * stride + b.send.len()].fill(ZERO);
                        continue;
                    }
                    work.active += 1;
                    b.solve(&mut res[span.clone()], &mut out[span], work, iters);
                    for (k, &p) in b.send.iter().enumerate() {
                        face[j * stride + k] = work.step[p];
                    }
                }
                work.elapsed = clock.elapsed().as_secs_f64();
            });
            let chunks = &self.scratch[..self.blocks.len().div_ceil(n)];
            self.profile.active_blocks += chunks.iter().map(|w| w.active).sum::<usize>();
            self.profile.peak_blocks += chunks.iter().map(|w| w.active).max().unwrap_or(0);
            self.profile.mean_chunk_s +=
                chunks.iter().map(|w| w.elapsed).sum::<f64>() / chunks.len() as f64;
            self.profile.max_chunk_s += chunks.iter().map(|w| w.elapsed).fold(0., f64::max);
            self.profile.interior_s += start.elapsed().as_secs_f64();
            let start = std::time::Instant::now();
            let face = &self.face;
            parallel(
                self.blocks.chunks(n).zip(r.chunks_mut(w * n)),
                |(blocks, res)| {
                    for (block, sites) in blocks.iter().zip(res.chunks_mut(w)) {
                        for (idx, e) in &block.receive[color] {
                            e.accumulate(&face[e.source], &mut sites[*idx]);
                        }
                    }
                },
            );
            self.profile.exchange_s += start.elapsed().as_secs_f64();
        }
    }
    fn apply(
        &mut self,
        rhs: &[Site],
        z: &mut [Site],
        image: &mut [Site],
        cycles: usize,
        iters: usize,
        goal: Option<[f64; 8]>,
    ) -> usize {
        assert_eq!(rhs.len(), self.ids.len());
        assert_eq!(rhs.len(), z.len());
        assert_eq!(rhs.len(), image.len());
        parallel(image.chunks_mut(128).zip(rhs.chunks(128)), |(v, b)| {
            v.copy_from_slice(b)
        });
        if let Some(grid) = &self.grid {
            let mut stats = Profile::default();
            grid.correct(self, image, z, &mut stats);
            self.profile.merge(stats);
        } else {
            parallel(z.chunks_mut(128), |part| part.fill(ZERO));
        }
        let mut performed = 0;
        for i in 0..cycles {
            self.sweep(image, z, iters);
            performed += 1;
            // image still stores the remaining local error. Avoid extra
            // sweeps once it already meets every active lane's budget.
            if performed % 2 == 0 && i + 1 < cycles {
                if let Some(target) = goal {
                    let start = std::time::Instant::now();
                    let norms = vector::norm(image);
                    self.profile.norm_s += start.elapsed().as_secs_f64();
                    if norms.iter().zip(target).all(|(&v, t)| v <= t) {
                        break;
                    }
                }
            }
        }
        parallel(image.chunks_mut(128).zip(rhs.chunks(128)), |(v, b)| {
            for (dst, src) in v.iter_mut().zip(b) {
                *dst = sub(src, dst);
            }
        });
        performed
    }
}
#[cfg(test)]
mod tests;
