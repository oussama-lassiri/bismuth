//! Streaming End-to-End Distillation Perambulator Builder; the projection uses `bismuth::zgemm`.
//! Projects tau(t_sink, t_src) = V^H(t_sink) D^{-1} V(t_src) in small streaming RHS blocks so full 4D
//! propagators are never retained in memory.

use super::gauge::Rng;
use super::op::{DiracOp, Spinor};
use super::{cadd, cconj, cmul, csub, C64, Lattice};
use crate::complex::{zgemm, CTranspose};
use crate::Layout;

/// Distillation vectors `V(t)` per time slice: column-major `(3 * V3) x n_ev` orthonormal columns. For
/// physics fill `vecs` with the eigenvectors of the spatial Laplacian; `random_orthonormal` does not compute them.
pub struct DistillationBasis {
    pub lt: usize,
    pub v3: usize,
    pub n_ev: usize,
    /// `vecs[t]` has length `3 * v3 * n_ev` (col-major: spatial-color row `sc`, eigenvector column `k`).
    pub vecs: Vec<Vec<C64>>,
}

impl DistillationBasis {
    /// Generate an orthonormal spatial basis `V(t)` (`V(t)^H V(t) = I_{n_ev}`) on every time slice `t`.
    pub fn random_orthonormal(lat: &Lattice, n_ev: usize, seed: u64) -> Self {
        let _timer = crate::monitor::enter("distill.random_orthonormal");
        let lt = lat.dims[0];
        let v3 = lat.dims[1] * lat.dims[2] * lat.dims[3];
        let nrow = 3 * v3;
        assert!(n_ev <= nrow, "n_ev ({}) > 3*V3 ({})", n_ev, nrow);
        let mut rng = Rng(seed);
        let mut vecs = Vec::with_capacity(lt);
        for _t in 0..lt {
            let mut v = vec![[0.0; 2]; nrow * n_ev];
            for k in 0..n_ev {
                let col = k * nrow;
                for i in 0..nrow { v[col + i] = [rng.sym(), rng.sym()]; }
                // MGS2 orthonormalization
                for _pass in 0..2 {
                    for j in 0..k {
                        let cj = j * nrow;
                        let mut dot = [0.0; 2];
                        for i in 0..nrow { dot = cadd(dot, cmul(cconj(v[cj + i]), v[col + i])); }
                        for i in 0..nrow { v[col + i] = csub(v[col + i], cmul(dot, v[cj + i])); }
                    }
                }
                let n = v[col..col + nrow].iter().map(|z| z[0]*z[0] + z[1]*z[1]).sum::<f64>().sqrt();
                for i in 0..nrow { v[col + i][0] /= n; v[col + i][1] /= n; }
            }
            vecs.push(v);
        }
        Self { lt, v3, n_ev, vecs }
    }
}

/// Build perambulators `tau[t_sink]` (each col-major `(4*n_ev) x (4*n_ev)`, row = `sp_sink*n_ev + k_sink`,
/// col = `sp_src*n_ev + k_src`) for a fixed source time slice `t_src`, streaming in batches of `batch_size` RHS!
/// `solve_batch` takes a slice of `<= batch_size` full source spinor fields and returns their `D^{-1} b` solutions.
pub fn build_perambulator_slice<F>(
    op: &DiracOp,
    basis: &DistillationBasis,
    t_src: usize,
    batch_size: usize,
    mut solve_batch: F,
) -> Vec<Vec<C64>>
where
    F: FnMut(&[Vec<Spinor>]) -> Vec<Vec<Spinor>>,
{
    let _timer = crate::monitor::enter("distill.build_perambulator_slice");
    let Ok(result) = stream_slice(op, basis, t_src, batch_size, false, |b| {
        Ok::<_, std::convert::Infallible>(solve_batch(b))
    });
    result
}

/// Preserve public spin-major column numbering even when sources are
/// visited in groups of four spins of the same spatial vector.
pub(crate) fn stream_slice<E>(
    op: &DiracOp,
    basis: &DistillationBasis,
    t_src: usize,
    batch_size: usize,
    group_spins: bool,
    solve_batch: impl FnMut(&[Vec<Spinor>]) -> Result<Vec<Vec<Spinor>>, E>,
) -> Result<Vec<Vec<C64>>, E> {
    let _timer = crate::monitor::enter("distill.stream_slice");
    let (lt, v3) = (op.lat.dims[0], op.lat.vol / op.lat.dims[0]);
    assert!(basis.lt == lt && basis.v3 == v3, "perambulator: the basis was built for another lattice");
    stream_columns(
        op,
        basis.n_ev,
        |t| &basis.vecs[t],
        t_src,
        0..4 * basis.n_ev,
        batch_size,
        group_spins,
        solve_batch,
    )
}

/// Borrow the immutable basis; produce only the assigned columns per sink.
/// Grouped spin order is only defined for a complete slice.
#[allow(clippy::too_many_arguments)]
pub fn stream_columns<'a, E>(
    op: &DiracOp,
    n_ev: usize,
    basis: impl Fn(usize) -> &'a [C64],
    t_src: usize,
    columns: std::ops::Range<usize>,
    batch_size: usize,
    group_spins: bool,
    mut solve_batch: impl FnMut(&[Vec<Spinor>]) -> Result<Vec<Vec<Spinor>>, E>,
) -> Result<Vec<Vec<C64>>, E> {
    let lat = &op.lat;
    let lt = lat.dims[0];
    let v3 = lat.vol / lt;
    let total_rhs = columns.len();
    assert!(batch_size > 0 && t_src < lt && columns.start <= columns.end);
    assert!(columns.end <= 4 * n_ev && (!group_spins || total_rhs == 4 * n_ev));
    let output_column = |index: usize| {
        if group_spins {
            (index % 4) * n_ev + index / 4
        } else {
            index
        }
    };
    let nrow = 3 * v3;
    assert!((0..lt).all(|t| basis(t).len() == nrow * n_ev), "perambulator: a basis slice needs 3 * V3 * n_ev entries");
    let dim = 4 * n_ev;
    let mut taus = vec![vec![[0.0; 2]; dim * total_rhs]; lt];
    let mut x_slice = vec![[0.0; 2]; nrow * batch_size];
    let mut proj = vec![[0.0; 2]; n_ev * batch_size];

    for r0 in (0..total_rhs).step_by(batch_size) {
        let b_cur = (total_rhs - r0).min(batch_size);
        let mut bs = vec![vec![[[[0.0; 2]; 3]; 4]; lat.vol]; b_cur];
        for j in 0..b_cur {
            let rhs_idx = columns.start + output_column(r0 + j);
            let sp_src = rhs_idx / n_ev;
            let k_src = rhs_idx % n_ev;
            let vcol = &basis(t_src)[k_src * nrow..(k_src + 1) * nrow];
            for xyz in 0..v3 {
                let lex = t_src * v3 + xyz;
                let id = lat.eo_of_lex[lex];
                for c in 0..3 { bs[j][id][sp_src][c] = vcol[xyz * 3 + c]; }
            }
        }
        // Solve batch of b_cur RHS (CPU AVX2 or RTX 5080 GPU!) and immediately discard full 4D propagators after projection!
        let xs = solve_batch(&bs)?;
        let full = xs.len() == b_cur && xs.iter().all(|x| x.len() == lat.vol);
        assert!(full, "perambulator: solve_batch must return one full solution per source (did the solve fail?)");
        for t_sink in 0..lt {
            for sp_sink in 0..4 {
                for j in 0..b_cur {
                    let dst = &mut x_slice[j * nrow..(j + 1) * nrow];
                    for xyz in 0..v3 {
                        let id = lat.eo_of_lex[t_sink * v3 + xyz];
                        for c in 0..3 { dst[xyz * 3 + c] = xs[j][id][sp_sink][c]; }
                    }
                }
                // proj (n_ev x b_cur) = V(t_sink)^H (n_ev x nrow) * x_slice (nrow x b_cur) via Bismuth ZGEMM!
                zgemm(
                    Layout::ColMajor,
                    CTranspose::ConjTrans,
                    CTranspose::NoTrans,
                    n_ev,
                    b_cur,
                    nrow,
                    [1.0, 0.0],
                    basis(t_sink),
                    nrow,
                    &x_slice[..nrow * b_cur],
                    nrow,
                    [0.0, 0.0],
                    &mut proj[..n_ev * b_cur],
                    n_ev,
                );
                for j in 0..b_cur {
                    let col_idx = output_column(r0 + j);
                    for k_sink in 0..n_ev {
                        let row_idx = sp_sink * n_ev + k_sink;
                        taus[t_sink][col_idx * dim + row_idx] = proj[j * n_ev + k_sink];
                    }
                }
            }
        }
    }
    Ok(taus)
}

/// Check exact perambulator gamma5-Hermiticity: `tau(t1, t0) == gamma5 * tau(t0, t1)^H * gamma5`.
pub fn perambulator_g5_error(tau_10: &[C64], tau_01: &[C64], n_ev: usize) -> f64 {
    let _timer = crate::monitor::enter("distill.perambulator_g5_error");
    let dim = 4 * n_ev;
    let half = 2 * n_ev;
    let (mut num, mut den) = (0.0, 0.0);
    for col in 0..dim {
        let sg_c = if col < half { 1.0 } else { -1.0 };
        for row in 0..dim {
            let sg_r = if row < half { 1.0 } else { -1.0 };
            let a = tau_10[col * dim + row];
            let b = cconj(tau_01[row * dim + col]);
            let expected = [sg_r * sg_c * b[0], sg_r * sg_c * b[1]];
            let d = csub(a, expected);
            num += d[0]*d[0] + d[1]*d[1];
            den += a[0]*a[0] + a[1]*a[1];
        }
    }
    (num / den.max(1e-300)).sqrt()
}
