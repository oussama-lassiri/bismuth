use super::{abs, compute, conj, sub, Z};

/// Real nonsymmetric eigendecomposition. For each conjugate pair, the
/// positive imaginary eigenvalue comes first. The corresponding adjacent
/// vector columns contain the real and imaginary parts of its eigenvector.
pub struct RealEigen<T> {
    pub wr: Vec<T>,
    pub wi: Vec<T>,
    pub left: Vec<T>,
    pub right: Vec<T>,
}

enum Slot { Real(usize), Pair(usize, usize) }

fn group(values: &[Z], tol: f64) -> Option<Vec<Slot>> {
    let n = values.len();
    let mut used = vec![false; n];
    let mut out = Vec::new();
    for i in 0..n {
        if used[i] { continue }
        used[i] = true;
        let z = values[i];
        let partner = (i + 1..n).filter(|&j| !used[j] && z[1].signum() == -values[j][1].signum())
            .filter(|&j| z[1] != 0.0 && values[j][1] != 0.0)
            .map(|j| (j, abs(sub(conj(z), values[j]))))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        // Preserve even a tiny genuine pair when its conjugate agrees
        // relative to the pair separation, not only to the whole matrix norm.
        if let Some((j, _)) = partner.filter(|&(_, d)| d <= (0.25 * z[1].abs()).min(tol)
                                            || (z[1].abs() > tol && d <= tol)) {
            used[j] = true;
            out.push(if z[1] > 0.0 { Slot::Pair(i, j) } else { Slot::Pair(j, i) });
        } else if z[1].abs() <= tol {
            out.push(Slot::Real(i));
        } else {
            return None;
        }
    }
    Some(out)
}

fn pack<T>(n: usize, order: &[Slot], src: &[Z], put: fn(f64) -> T) -> Vec<T> {
    if src.is_empty() { return Vec::new() }
    let mut out = Vec::with_capacity(src.len());
    for slot in order {
        match *slot {
            Slot::Real(j) => {
                let col = &src[n * j..][..n];
                let norm = col.iter().map(|z| z[0] * z[0]).sum::<f64>().sqrt();
                out.extend(col.iter().map(|z| put(z[0] / norm)));
            }
            Slot::Pair(j, _) => {
                let col = &src[n * j..][..n];
                out.extend(col.iter().map(|z| put(z[0])));
                out.extend(col.iter().map(|z| put(z[1])));
            }
        }
    }
    out
}

fn real_eigen<T: Copy>(n: usize, a: &[T], lda: usize, left: bool, right: bool,
                      get: fn(T) -> Z, put: fn(f64) -> T) -> Result<RealEigen<T>, usize> {
    let (result, info) = compute(n, a, lda, left, right, get, |z| z);
    if info != 0 { return Err(n) }
    let max = result.values.iter().map(|&z| abs(z)).fold(0.0, f64::max);
    let tol = (64.0 * f64::EPSILON * n as f64) * max;
    let order = group(&result.values, tol).ok_or(n)?;
    let (mut wr, mut wi) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for slot in &order {
        match *slot {
            Slot::Real(i) => {
                wr.push(put(result.values[i][0]));
                wi.push(put(0.0));
            }
            Slot::Pair(i, j) => {
                let (a, b) = (result.values[i], result.values[j]);
                let re = a[0] * 0.5 + b[0] * 0.5;
                let im = a[1] * 0.5 - b[1] * 0.5;
                wr.extend([put(re), put(re)]);
                wi.extend([put(im), put(-im)]);
            }
        }
    }
    let left = pack(n, &order, &result.left, put);
    let right = pack(n, &order, &result.right, put);
    Ok(RealEigen { wr, wi, left, right })
}

/// Real single-precision nonsymmetric eigenproblem with LAPACK pair packing.
pub fn sgeev(n: usize, a: &[f32], lda: usize, left: bool, right: bool) -> Result<RealEigen<f32>, usize> {
    real_eigen(n, a, lda, left, right, |x| [x as f64, 0.0], |x| x as f32)
}

/// Real double-precision nonsymmetric eigenproblem with LAPACK pair packing.
pub fn dgeev(n: usize, a: &[f64], lda: usize, left: bool, right: bool) -> Result<RealEigen<f64>, usize> {
    real_eigen(n, a, lda, left, right, |x| [x, 0.0], |x| x)
}
