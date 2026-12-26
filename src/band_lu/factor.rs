use super::Band;
use crate::{loops::Scalar, tridiagonal::Ops};

pub(super) fn factor<T: Scalar>(
    band: Band, ab: &mut [T], piv: &mut [usize], ops: Ops<T>,
) -> Result<(), usize> {
    let count = band.m.min(band.n);
    assert!(piv.len() >= count, "band pivot array is too short");
    if count == 0 { return Ok(()) }
    band.check(ab.len());
    let zero = T::default();
    for col in 0..band.n {
        let first = band.rows(col, true).start;
        let last = band.rows(col, false).start.min(band.m);
        if first < last { ab[band.at(first, col)..][..last - first].fill(zero) }
    }
    let (mut last, mut singular) = (0, None);
    for j in 0..count {
        let bottom = band.m.saturating_sub(1).min(j.saturating_add(band.kl));
        let p = (j + 1..=bottom).fold(j, |best, i| {
            if (ops.abs1)(ab[band.at(i, j)]) > (ops.abs1)(ab[band.at(best, j)]) { i } else { best }
        });
        piv[j] = p;
        let pivot = ab[band.at(p, j)];
        if pivot == zero {
            singular.get_or_insert(j);
            continue
        }
        last = last.max((band.n - 1).min(p.saturating_add(band.ku)));
        if p != j {
            for col in j..=last { ab.swap(band.at(j, col), band.at(p, col)) }
        }
        // SAFETY: fastest! takes the AVX2 copy only on a CPU that has it.
        unsafe { fastest!(step(band, ab, j, bottom, last, pivot)) }
    }
    singular.map_or(Ok(()), Err)
}

/// Divides column `j` below the diagonal by the pivot and subtracts its products with row `j` from the columns up to
/// `last`. What is below row `j` of a column is adjacent, so these loops use the vector registers.
#[inline(always)]
fn step<T: Scalar>(band: Band, ab: &mut [T], j: usize, bottom: usize, last: usize, pivot: T) {
    let below = bottom - j;
    // The storage may end with the last entry of the last column, before its `ld` entries are full.
    let next = ((j + 1) * band.ld).min(ab.len());
    let (done, rest) = ab.split_at_mut(next);
    let l = &mut done[band.at(j, j) + 1..][..below];
    for v in l.iter_mut() { *v = v.div(pivot) }
    for col in j + 1..=last {
        let start = band.at(j, col) - next;
        let (&mut u, y) = rest[start..][..=below].split_first_mut().unwrap();
        eliminate(l, u, y);
    }
}

/// `y[i] -= x[i] * u`: a product, then a sum, each rounded on its own.
#[inline(always)]
pub(super) fn eliminate<T: Scalar>(x: &[T], u: T, y: &mut [T]) {
    for (y, &x) in y.iter_mut().zip(x) { *y = y.add(x.mul(u).neg()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tridiagonal::{D, Z};

    /// The same elimination one element at a time.
    fn plain<T: Copy + PartialEq + Default>(band: Band, ab: &mut [T], ops: Ops<T>) {
        for col in 0..band.n {
            for row in band.rows(col, true).start..band.rows(col, false).start.min(band.m) { ab[band.at(row, col)] = T::default() }
        }
        let mut last = 0;
        for j in 0..band.m.min(band.n) {
            let bottom = band.m.saturating_sub(1).min(j.saturating_add(band.kl));
            let p = (j + 1..=bottom).fold(j, |best, i| {
                if (ops.abs1)(ab[band.at(i, j)]) > (ops.abs1)(ab[band.at(best, j)]) { i } else { best }
            });
            let pivot = ab[band.at(p, j)];
            if pivot == T::default() { continue }
            last = last.max((band.n - 1).min(p + band.ku));
            for col in j..=last { ab.swap(band.at(j, col), band.at(p, col)) }
            for i in j + 1..=bottom { ab[band.at(i, j)] = (ops.div)(ab[band.at(i, j)], pivot) }
            for col in j + 1..=last {
                for i in j + 1..=bottom {
                    let product = (ops.mul)(ab[band.at(i, j)], ab[band.at(j, col)]);
                    ab[band.at(i, col)] = (ops.sub)(ab[band.at(i, col)], product);
                }
            }
        }
    }

    /// Small numbers and both zeros, so that sums cancel exactly and a different order or sign shows in the bits.
    fn compare<T: Scalar>(ops: Ops<T>) {
        let mut seed = 1u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            [0.0, -0.0, 1.0, -1.0, 2.0, 0.5, 3.0, -7.0][(seed >> 61) as usize]
        };
        for &(m, n, kl, ku) in &[(30, 30, 3, 2), (40, 25, 9, 0), (25, 40, 0, 5), (20, 20, 23, 3), (50, 50, 1, 1), (60, 60, 17, 12)] {
            // Columns with a gap between them, and none after the last one.
            let height = Band::height(kl, ku).unwrap();
            let band = Band::new(m, n, kl, ku, height + 1).unwrap();
            for _ in 0..20 {
                let mut a: Vec<T> = (0..band.ld * n - 1).map(|_| T::new([next(), next()])).collect();
                let mut b = a.clone();
                let _ = factor(band, &mut a, &mut vec![0; m.min(n)], ops);
                plain(band, &mut b, ops);
                let bits = |v: &T| v.pair().map(f64::to_bits);
                let same = a.iter().map(bits).eq(b.iter().map(bits));
                assert!(same, "m={} n={} kl={} ku={}", m, n, kl, ku);
            }
        }
    }

    #[test]
    fn same_bits_as_one_element_at_a_time() {
        compare::<f64>(D);
        compare::<[f64; 2]>(Z);
    }
}
