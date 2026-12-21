//! Eliminate one color of the small grid. Keep the unmodified matrix for
//! diagnostics and for reverting to the ordinary grid if setup is rejected.
use super::*;
use crate::{CTranspose::NoTrans, Layout::RowMajor};

struct Equation {
    original: usize,
    inverse: Vec<Complex>,
    links: Vec<(usize, Vec<Complex>)>,
}

pub(super) struct Schur {
    n: usize,
    sets: [Vec<Equation>; 2],
}

fn norm_inf(m: &[[f64; 2]], n: usize) -> f64 {
    m.chunks_exact(n)
        .map(|r| r.iter().map(|z| z[0].abs() + z[1].abs()).sum())
        .fold(0., f64::max)
}

fn equation(
    row: &Row,
    original: usize,
    n: usize,
    indices: &[usize],
    colors: &[usize],
) -> Result<Equation, &'static str> {
    let len = n * n;
    if !row.matrix.iter().flatten().all(|v| v.is_finite()) {
        return Err("nonfinite projected matrix");
    }
    let mut inverse: Vec<_> = row.matrix[..len].iter().map(|a| a.map(f64::from)).collect();
    let norm = norm_inf(&inverse, n);
    let mut pivots = vec![0; n];
    // The column-major routines see D transposed. Transposing the inverse
    // back by reading it row-major gives precisely D^-1, not its adjoint.
    crate::zgetrf(n, n, &mut inverse, n, &mut pivots)
        .map_err(|_| "singular diagonal block or dependent probes")?;
    crate::zgetri(n, &mut inverse, n, &pivots)
        .map_err(|_| "singular diagonal block or dependent probes")?;
    // Require roundoff amplification below 1e-3 before rounding to f32.
    let condition = norm * norm_inf(&inverse, n);
    if !condition.is_finite() || condition * f32::EPSILON as f64 > 1e-3 {
        return Err("ill-conditioned diagonal block");
    }
    let mut links = Vec::new();
    let mut product = vec![[0.; 2]; len];
    for (&j, link) in row.neighbours[1..]
        .iter()
        .zip(row.matrix[len..].chunks_exact(len))
    {
        if link.iter().flatten().all(|&x| x == 0.) {
            continue;
        }
        if colors[j] == colors[original] {
            return Err("same-color coupling");
        }
        let block: Vec<_> = link.iter().map(|a| a.map(f64::from)).collect();
        crate::zgemm(
            RowMajor,
            NoTrans,
            NoTrans,
            n,
            n,
            n,
            [-1., 0.],
            &inverse,
            n,
            &block,
            n,
            [0., 0.],
            &mut product,
            n,
        );
        links.push((indices[j], narrow(&product)?));
    }
    Ok(Equation {
        original,
        inverse: narrow(&inverse)?,
        links,
    })
}

fn narrow(matrix: &[[f64; 2]]) -> Result<Vec<Complex>, &'static str> {
    let m: Vec<_> = matrix.iter().map(|z| z.map(|v| v as f32)).collect();
    m.iter()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(m)
        .ok_or("nonfinite single-precision block")
}

fn multiply_add(out: &mut [Batch], matrix: &[Complex], src: &[Batch]) {
    let n = out.len();
    for (dst, row) in out.iter_mut().zip(matrix.chunks_exact(n)) {
        for (&a, b) in row.iter().zip(src) {
            accumulate(dst, a, b);
        }
    }
}

enum Combine<'a> {
    Add,
    Replace,
    SubtractFrom(&'a [Batch]),
}

impl Schur {
    pub(super) fn build(rows: &[Row], n: usize, colors: &[usize]) -> Result<Self, &'static str> {
        let mut counts = [0; 2];
        let indices: Vec<_> = colors
            .iter()
            .map(|&c| {
                let j = counts[c];
                counts[c] += 1;
                j
            })
            .collect();
        if counts.contains(&0) {
            return Err("only one region color");
        }
        let mut ready: Vec<_> = (0..rows.len()).map(|_| Err("missing block")).collect();
        parallel(ready.iter_mut().enumerate(), |(i, dst)| {
            *dst = equation(&rows[i], i, n, &indices, colors);
        });
        let mut sets = counts.map(Vec::with_capacity);
        for (r, &c) in ready.into_iter().zip(colors) {
            sets[c].push(r?);
        }
        Ok(Self { n, sets })
    }

    // T_c = -D_c^-1 H_c. Clear and combine in the same worker as the
    // matrix product, so no serial scan of the whole small grid is needed.
    fn hop(&self, c: usize, x: &[Batch], y: &mut [Batch], mode: Combine<'_>) {
        let n = self.n;
        parallel(y.chunks_mut(8 * n).enumerate(), |(i, part)| {
            if !matches!(mode, Combine::Add) {
                part.fill(EMPTY);
            }
            for (dst, eq) in part.chunks_mut(n).zip(&self.sets[c][8 * i..]) {
                for (j, m) in &eq.links {
                    multiply_add(dst, m, &x[j * n..][..n]);
                }
            }
            if let Combine::SubtractFrom(input) = mode {
                let src = &input[i * 8 * n..];
                for (a, b) in part
                    .iter_mut()
                    .flatten()
                    .flatten()
                    .zip(src.iter().flatten().flatten())
                {
                    *a = *b - *a;
                }
            }
        });
    }

    pub(super) fn solve(&self, mut rhs: Vec<Batch>) -> (Vec<Batch>, usize) {
        let n = self.n;
        let [mut even, mut odd] = self.sets.each_ref().map(|set| {
            let mut u = vec![EMPTY; set.len() * n];
            parallel(u.chunks_mut(n).zip(set.iter()), |(dst, eq)| {
                multiply_add(dst, &eq.inverse, &rhs[eq.original * n..][..n]);
            });
            u
        });
        // (I - T_e T_o) x_e = u_e + T_e u_o. Reconstruct x_o once.
        self.hop(0, &odd, &mut even, Combine::Add);
        let mut scratch = vec![EMPTY; odd.len()];
        let (x, steps) = solve::gcr(even, |d, y| {
            self.hop(1, d, &mut scratch, Combine::Replace);
            self.hop(0, &scratch, y, Combine::SubtractFrom(d));
        });
        self.hop(1, &x, &mut odd, Combine::Add);
        for (set, data) in self.sets.iter().zip([x, odd]) {
            for (eq, chunk) in set.iter().zip(data.chunks_exact(n)) {
                rhs[eq.original * n..][..n].copy_from_slice(chunk);
            }
        }
        (rhs, steps)
    }
}
