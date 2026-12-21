//! Two-level correction on the same regions as the local solver. P splits
//! each sample into upper and lower spin pairs. Only nonzero halves are
//! stored. The coarse matrix is P* D P, with a separate link per direction.
use super::*;
use std::time::Instant;

mod basis;
mod schur;
mod solve;
use self::basis::Basis;
type Complex = [f32; 2];
type Batch = [Lane; 2];
const MAX_STEPS: usize = 16;
const TARGET: f64 = 0.02;
const EMPTY: Batch = [[0.; 8]; 2];

#[inline]
fn accumulate(y: &mut Batch, [a, b]: Complex, x: &Batch) {
    for l in 0..8 {
        y[0][l] += a * x[0][l] - b * x[1][l];
        y[1][l] += a * x[1][l] + b * x[0][l];
    }
}

struct Row {
    neighbours: [usize; 9],
    // Row-major dense blocks, one for self and one per face.
    matrix: Vec<Complex>,
}

pub(super) struct Grid {
    basis: Basis,
    rows: Vec<Row>,
    reduced: Option<schur::Schur>,
    pub(super) restart_only: bool,
    pub(super) diagnostics: bool,
}

impl Grid {
    pub(super) fn build(p: &mut Patches, vectors: usize, seed: Option<&[Site]>) -> Option<Self> {
        let basis = Basis::build(p, vectors, seed, None)?;
        Some(Self::assemble(p, basis))
    }

    pub(super) fn adaptive(p: &mut Patches, vectors: usize) -> Result<Self, &'static str> {
        let basis = {
            let mut probes = Vec::new();
            let initial = Basis::build(p, vectors, None, Some(&mut probes))
                .ok_or("invalid initial probes")?;
            let mut guide = Self::assemble(p, initial);
            guide.reduce(&p.blocks)?;
            Basis::improve(p, &guide, &probes).ok_or("invalid improved probes")?
        };
        let mut grid = Self::assemble(p, basis);
        grid.reduce(&p.blocks)?;
        Ok(grid)
    }

    fn assemble(p: &Patches, basis: Basis) -> Self {
        let n = 2 * basis.vectors;
        let mut rows: Vec<_> = (0..p.blocks.len())
            .map(|i| Row {
                neighbours: [i; 9],
                matrix: vec![[0.; 2]; 9 * n * n],
            })
            .collect();
        // One batch of columns at a time: never materialize D P or a full
        // field per (region, direction) pair. Keep opposing faces distinct
        // even when a short periodic dimension has the same neighbour twice.
        let mut cols = vec![ZERO; p.ids.len()];
        for col in (0..n).step_by(8) {
            basis.columns(col, &mut cols);
            parallel(rows.iter_mut().enumerate(), |(i, row)| {
                let mut projected = vec![EMPTY; 9 * n];
                let block = &p.blocks[i];
                let base = i * p.width;
                for j in 0..p.width {
                    let u = p.interior(i, j, &cols);
                    basis.reduce(base + j, &u, &mut projected[..n]);
                }
                for &(j, ref e) in block.receive.iter().flatten() {
                    let (other, src) = p.face_source(e);
                    let d = e.dir + 1;
                    row.neighbours[d] = other;
                    let mut u = ZERO;
                    e.accumulate(&cols[src], &mut u);
                    // The exchange lists store minus the hopping term.
                    basis.reduce(base + j, &u, &mut projected[d * n..(d + 1) * n]);
                }
                for (j, chunk) in row.matrix.chunks_exact_mut(n).enumerate() {
                    let sign = if j < n { 1. } else { -1. };
                    for (l, dest) in chunk[col..col + 8].iter_mut().enumerate() {
                        *dest = [sign * projected[j][0][l], sign * projected[j][1][l]];
                    }
                }
            });
        }
        Self {
            basis,
            rows,
            reduced: None,
            restart_only: false,
            diagnostics: false,
        }
    }

    pub(super) fn reduce(&mut self, blocks: &[Block]) -> Result<(), &'static str> {
        let colors: Vec<_> = blocks.iter().map(|b| b.color).collect();
        self.reduced = Some(schur::Schur::build(
            &self.rows,
            2 * self.basis.vectors,
            &colors,
        )?);
        Ok(())
    }

    fn apply(&self, x: &[Batch], y: &mut [Batch]) {
        let n = 2 * self.basis.vectors;
        parallel(y.chunks_mut(n * 8).enumerate(), |(k, part)| {
            for (dest, row) in part.chunks_exact_mut(n).zip(&self.rows[k * 8..]) {
                dest.fill(EMPTY);
                for (&other, mat) in row.neighbours.iter().zip(row.matrix.chunks_exact(n * n)) {
                    let src = &x[other * n..(other + 1) * n];
                    for (v, coeff) in dest.iter_mut().zip(mat.chunks_exact(n)) {
                        for (&a, u) in coeff.iter().zip(src) {
                            accumulate(v, a, u);
                        }
                    }
                }
            }
        });
    }

    pub(super) fn correct(&self, p: &Patches, r: &mut [Site], z: &mut [Site], stats: &mut Profile) {
        let start = Instant::now();
        let rhs = self.basis.restrict(r);
        stats.transfer_s += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let original = self.diagnostics.then(|| rhs.clone());
        let (x, steps) = match &self.reduced {
            Some(s) => s.solve(rhs),
            None => solve::gcr(rhs, |d, y| self.apply(d, y)),
        };
        stats.coarse_calls += 1;
        stats.coarse_at_limit += usize::from(steps == MAX_STEPS);
        if let Some(b) = original {
            self.measure(&b, &x, stats);
        }
        stats.coarse_steps += steps;
        stats.coarse_s += start.elapsed().as_secs_f64();
        let start = Instant::now();
        self.basis.expand(&x, z);
        p.subtract_image(z, r);
        stats.transfer_s += start.elapsed().as_secs_f64();
    }
}

impl Patches<'_> {
    fn face_source(&self, e: &Edge) -> (usize, usize) {
        let other = e.source / self.stride;
        (
            other,
            other * self.width + self.blocks[other].send[e.source % self.stride],
        )
    }

    fn interior(&self, b: usize, j: usize, x: &[Site]) -> Site {
        let base = b * self.width;
        let half = self.width / 2;
        let opposite = if j < half { base + half } else { base };
        let block = &self.blocks[b];
        let cell = &block.cells[j];
        let mut y = ZERO;
        for e in &block.edges[cell.start..cell.end] {
            e.accumulate(&x[opposite + e.source], &mut y);
        }
        // Block::solve stores the inverse on odd sites. Here we need D.
        block::clover(
            &self.op.clover_f32[self.ids[base + j]],
            &x[base + j],
            &mut y,
            1.,
        );
        y
    }

    fn subtract_image(&self, z: &[Site], r: &mut [Site]) {
        parallel(r.chunks_mut(self.width).enumerate(), |(b, sites)| {
            for (j, v) in sites.iter_mut().enumerate() {
                *v = sub(v, &self.interior(b, j, z));
            }
            for &(j, ref e) in self.blocks[b].receive.iter().flatten() {
                e.accumulate(&z[self.face_source(e).1], &mut sites[j]);
            }
        });
    }
}

#[cfg(test)]
mod tests;
