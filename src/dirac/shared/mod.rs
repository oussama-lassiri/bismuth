//! Experimental, opt-in, region-based Wilson–Clover solver.
//!
//! Keep one [Solver] for a stream of related right-hand sides. Group the
//! four spins of each spatial vector together. The original batched solver
//! remains available, and is used if a trial cannot be certified.
//! Memory is bounded in the length of the stream, not the lattice volume.
#[cfg(target_arch = "x86_64")]
use super::{bismuth_ukr_clover_f32_w8, bismuth_ukr_dslash_f32_w8};
use super::{check_op_invariants, prep_u_f32, HOP_CFG};
use crate::avx2_fma as has_avx2_fma;
use crate::dirac::{
    clover::CloverF32,
    op::{DiracOp, Spinor},
    Lattice,
};
use crate::pool;
use std::sync::Mutex;
mod block;
mod coarse;
use self::block::{Block, Cell, Edge, Scratch};
mod history;
mod krylov;
mod vector;
pub use self::krylov::{Config, Report, Solver};
use self::vector::sub;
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
    /// Subintervals of local_s outside the grid and region sweeps.
    pub direction_s: f64,
    pub copy_s: f64,
    pub clear_s: f64,
    pub image_s: f64,
    /// Outside both local_s and projection_s, exclusive of method setup.
    pub scale_s: f64,
    pub workspace_s: f64,
    pub defect_s: f64,
    pub pack_s: f64,
    pub scatter_s: f64,
    pub unscale_s: f64,
    pub release_s: f64,
    pub verify_s: f64,
    /// Subinterval of projection_s, and number of old directions tried.
    pub orthogonalize_s: f64,
    pub old_directions: usize,
    pub interior_s: f64,
    /// Sum over phases of the average and maximum chunk times. The
    /// difference includes load imbalance, not just scheduler waiting.
    pub mean_chunk_s: f64,
    pub max_chunk_s: f64,
    pub active_blocks: usize,
    pub peak_blocks: usize,
    /// Incoming updates performed in the region pass count toward interior_s.
    pub exchange_s: f64,
    /// Separate parallel exchange passes, excluding folded updates.
    pub exchange_passes: usize,
    /// Logical outgoing payload including cleared sites, not hardware traffic.
    pub face_bytes: u64,
    pub norm_s: f64,
    pub transfer_s: f64,
    pub coarse_s: f64,
    pub coarse_steps: usize,
    pub coarse_calls: usize,
    pub coarse_at_limit: usize,
    /// Optional recomputations of the unmodified small equation (not full solves).
    pub coarse_checks: usize,
    pub coarse_misses: usize,
    pub coarse_worst: f64,
}

impl Profile {
    fn merge(&mut self, other: Self) {
        self.direction_s += other.direction_s;
        self.copy_s += other.copy_s;
        self.clear_s += other.clear_s;
        self.image_s += other.image_s;
        self.scale_s += other.scale_s;
        self.workspace_s += other.workspace_s;
        self.defect_s += other.defect_s;
        self.pack_s += other.pack_s;
        self.scatter_s += other.scatter_s;
        self.unscale_s += other.unscale_s;
        self.release_s += other.release_s;
        self.verify_s += other.verify_s;
        self.orthogonalize_s += other.orthogonalize_s;
        self.old_directions += other.old_directions;
        self.interior_s += other.interior_s;
        self.mean_chunk_s += other.mean_chunk_s;
        self.max_chunk_s += other.max_chunk_s;
        self.active_blocks += other.active_blocks;
        self.peak_blocks += other.peak_blocks;
        self.exchange_s += other.exchange_s;
        self.exchange_passes += other.exchange_passes;
        self.face_bytes += other.face_bytes;
        self.norm_s += other.norm_s;
        self.transfer_s += other.transfer_s;
        self.coarse_s += other.coarse_s;
        self.coarse_steps += other.coarse_steps;
        self.coarse_calls += other.coarse_calls;
        self.coarse_at_limit += other.coarse_at_limit;
        self.coarse_checks += other.coarse_checks;
        self.coarse_misses += other.coarse_misses;
        self.coarse_worst = self.coarse_worst.max(other.coarse_worst);
    }
}

/// One immutable operator per workspace. The borrow prevents changes to
/// gauge, mass, boundaries or neighbour indices while the cache is live.
struct Patches<'a> {
    op: &'a DiracOp,
    ids: Vec<usize>,
    blocks: Vec<Block>,
    face: Field,
    // Optional second buffer for disjoint incoming and outgoing updates.
    inbox: Option<Field>,
    bytes_per_sweep: u64,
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
            bytes_per_sweep: blocks.iter().map(|b| b.send.len() as u64).sum::<u64>()
                * std::mem::size_of::<Site>() as u64,
            blocks,
            face: vec![ZERO; count * stride],
            inbox: None,
            scratch,
            width,
            stride,
            grid: None,
            window: 2,
            profile: Profile::default(),
        }
    }

    fn sweep(&mut self, r: &mut [Site], z: &mut [Site], iters: usize) {
        self.sweep_phases(r, z, iters, false, false);
    }

    // Only defer to a region of the opposite color. Finish both phases
    // before every norm check, early exit or use by a different caller.
    fn sweep_phases(
        &mut self,
        r: &mut [Site],
        z: &mut [Site],
        iters: usize,
        pending: bool,
        defer: bool,
    ) {
        let n = self.blocks.len().div_ceil(self.scratch.len());
        let w = self.width;
        let stride = self.stride;
        self.profile.face_bytes += self.bytes_per_sweep;
        for color in 0..2 {
            let start = std::time::Instant::now();
            let incoming = self.inbox.as_deref().filter(|_| color == 1 || pending);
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
                    if let Some(previous) = incoming {
                        for (idx, e) in &b.receive[1 - color] {
                            e.accumulate(&previous[e.source], &mut res[j * w + idx]);
                        }
                    }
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
            if let Some(previous) = &mut self.inbox {
                if color == 0 || defer {
                    std::mem::swap(&mut self.face, previous);
                    continue;
                }
            }
            self.profile.exchange_passes += 1;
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
        first_in_restart: bool,
    ) -> usize {
        assert_eq!(rhs.len(), self.ids.len());
        assert_eq!(rhs.len(), z.len());
        assert_eq!(rhs.len(), image.len());
        let copy = std::time::Instant::now();
        parallel(image.chunks_mut(128).zip(rhs.chunks(128)), |(v, b)| {
            v.copy_from_slice(b)
        });
        self.profile.copy_s += copy.elapsed().as_secs_f64();
        if let Some(grid) = self
            .grid
            .as_ref()
            .filter(|g| first_in_restart || !g.restart_only)
        {
            let mut stats = Profile::default();
            grid.correct(self, image, z, &mut stats);
            self.profile.merge(stats);
        } else {
            let clear = std::time::Instant::now();
            parallel(z.chunks_mut(128), |part| part.fill(ZERO));
            self.profile.clear_s += clear.elapsed().as_secs_f64();
        }
        let mut performed = 0;
        for i in 0..cycles {
            let defer = i % 2 == 0 && i + 1 < cycles;
            self.sweep_phases(image, z, iters, i % 2 == 1, defer);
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
        let finish = std::time::Instant::now();
        parallel(image.chunks_mut(128).zip(rhs.chunks(128)), |(v, b)| {
            for (dst, src) in v.iter_mut().zip(b) {
                *dst = sub(src, dst);
            }
        });
        self.profile.image_s += finish.elapsed().as_secs_f64();
        performed
    }
}
#[cfg(test)]
mod tests;
