use super::Band;
use crate::tridiagonal::Ops;

pub(super) fn factor<T: Copy + Default + PartialEq>(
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
        for row in first..last { ab[band.at(row, col)] = zero }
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
        for i in j + 1..=bottom {
            let l = band.at(i, j);
            ab[l] = (ops.div)(ab[l], pivot);
        }
        for col in j + 1..=last {
            let u = ab[band.at(j, col)];
            for i in j + 1..=bottom {
                let at = band.at(i, col);
                ab[at] = (ops.sub)(ab[at], (ops.mul)(ab[band.at(i, j)], u));
            }
        }
    }
    singular.map_or(Ok(()), Err)
}
