use super::{factor::eliminate, Band, CTranspose};
use crate::{loops::Scalar, tridiagonal::Ops};

pub(super) fn check_rhs(n: usize, nrhs: usize, len: usize, ldb: usize) {
    assert!(ldb >= n.max(1), "band solve: ldb is smaller than the row count");
    if n > 0 && nrhs > 0 {
        assert!(len >= n && (len - n) / ldb >= nrhs - 1, "band solve: RHS is too short");
    }
}

pub(super) fn solve<T: Scalar>(
    trans: CTranspose, band: Band, nrhs: usize, ab: &[T], piv: &[usize], b: &mut [T], ldb: usize, ops: Ops<T>,
) {
    let n = band.n;
    check_rhs(n, nrhs, b.len(), ldb);
    if n == 0 || nrhs == 0 { return }
    band.check(ab.len());
    assert!(piv.len() >= n && piv[..n].iter().enumerate().all(|(j, &p)| p >= j && p - j <= band.kl && p < n),
        "band solve: invalid pivot");
    for rhs in b.chunks_mut(ldb).take(nrhs) {
        let rhs = &mut rhs[..n];
        if trans == CTranspose::NoTrans {
            // SAFETY: fastest! takes the AVX2 copy only on a CPU that has it.
            unsafe { fastest!(by_columns(band, ab, piv, rhs, ops.div)) }
        } else {
            let conj = trans == CTranspose::ConjTrans;
            for j in 0..n {
                let above = j.min(band.kv);
                let u = &ab[band.at(j - above, j)..][..=above];
                let v = less_products(rhs[j], &u[..above], &rhs[j - above..j], conj);
                rhs[j] = (ops.div)(v, if conj { u[above].conj() } else { u[above] });
            }
            for j in (0..n - 1).rev() {
                let below = (n - 1 - j).min(band.kl);
                rhs[j] = less_products(rhs[j], &ab[band.at(j, j) + 1..][..below], &rhs[j + 1..][..below], conj);
                rhs.swap(j, piv[j]);
            }
        }
    }
}

/// Solves `L U x = P b` one column of the factors at a time: a column is adjacent in storage, a row of U is not.
#[inline(always)]
fn by_columns<T: Scalar>(band: Band, ab: &[T], piv: &[usize], rhs: &mut [T], div: fn(T, T) -> T) {
    let n = rhs.len();
    for j in 0..n - 1 {
        rhs.swap(j, piv[j]);
        let below = (n - 1 - j).min(band.kl);
        let (head, tail) = rhs.split_at_mut(j + 1);
        eliminate(&ab[band.at(j, j) + 1..][..below], head[j], &mut tail[..below]);
    }
    for j in (0..n).rev() {
        let above = j.min(band.kv);
        let u = &ab[band.at(j - above, j)..][..=above];
        let (head, tail) = rhs.split_at_mut(j);
        tail[0] = div(tail[0], u[above]);
        eliminate(&u[..above], tail[0], &mut head[j - above..]);
    }
}

/// `v - sum of op(a[i]) x[i]`, where op conjugates if `conj`. A long sum goes to the shared loop, which fills the vector
/// registers and adds in another order; a short one is as fast one after the other.
#[inline(always)]
fn less_products<T: Scalar>(v: T, a: &[T], x: &[T], conj: bool) -> T {
    let term = move |a: T, x: T| (if conj { a.conj() } else { a }).mul(x).neg();
    let n = a.len().min(x.len());
    if n < 16 { return a.iter().zip(x).fold(v, |v, (&a, &x)| v.add(term(a, x))) }
    // SAFETY: both slices have at least n elements.
    unsafe { crate::loops::sum(v, n, (a.as_ptr(), 1), (x.as_ptr(), 1), term) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::band_lu::{dgbtrf, dgbtrs, zgbtrf, zgbtrs};
    use crate::loops::Scalar;

    /// Bands on both sides of the length from which the sums are vectorized.
    fn residuals<T: Scalar>(
        trf: fn(usize, usize, usize, usize, &mut [T], usize, &mut [usize]) -> Result<(), usize>,
        trs: fn(CTranspose, usize, usize, usize, usize, &[T], usize, &[usize], &mut [T], usize),
    ) {
        let mut seed = 1u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        let (n, ldb) = (70, 72);
        for &(kl, ku) in &[(0, 0), (1, 1), (3, 2), (0, 25), (25, 0), (20, 20), (75, 4)] {
            // The band and the right-hand sides lie in larger arrays, and the slices end with the last entry of each.
            let height = 2 * kl + ku + 1;
            let ld = height + 3;
            let band = Band::new(n, n, kl, ku, ld).unwrap();
            let mut ab = vec![T::default(); ld * (n - 1) + height];
            for j in 0..n { for i in band.rows(j, false) { ab[band.at(i, j)] = T::new([next(), next()]) } }
            let (mut lu, mut piv) = (ab.clone(), vec![0; n]);
            trf(n, n, kl, ku, &mut lu, ld, &mut piv).unwrap();
            let b: Vec<T> = (0..ldb + n).map(|_| T::new([next(), next()])).collect();
            for &trans in &[CTranspose::NoTrans, CTranspose::Trans, CTranspose::ConjTrans] {
                let mut x = b.clone();
                trs(trans, n, kl, ku, 2, &lu, ld, &piv, &mut x, ldb);
                for (x, b) in x.chunks(ldb).zip(b.chunks(ldb)) {
                    let norm = x[..n].iter().fold(1.0, |m: f64, v| m.max(v.pair()[0].abs()).max(v.pair()[1].abs()));
                    for r in 0..n {
                        let mut rest = b[r];
                        for c in 0..n {
                            let (i, j) = if trans == CTranspose::NoTrans { (r, c) } else { (c, r) };
                            if !band.rows(j, false).contains(&i) { continue }
                            let a = ab[band.at(i, j)];
                            let a = if trans == CTranspose::ConjTrans { a.conj() } else { a };
                            rest = rest.add(a.mul(x[c]).neg());
                        }
                        let [re, im] = rest.pair();
                        assert!(re.abs().max(im.abs()) <= 1e-11 * norm, "kl={} ku={} row {}: {} {}", kl, ku, r, re, im);
                    }
                }
            }
        }
    }

    #[test]
    fn every_transpose_solves_narrow_and_wide_bands() {
        residuals::<f64>(dgbtrf, dgbtrs);
        residuals::<[f64; 2]>(zgbtrf, zgbtrs);
    }
}
