use super::{given, BlasInt, Vector};
use crate::loops::sum;

/// The position of the first largest `abs` of `n` elements, each `step` after the last. Nothing is larger than a first
/// one that is not a number; later ones of that kind do not count. Out of line, and with the C convention, which does not
/// unwind, so that a jump reaches it and short vectors save nothing.
/// # Safety
/// `n` is positive and the elements are readable and initialized.
#[inline(never)]
unsafe extern "C" fn first_largest<T: Copy, R: Copy + PartialOrd>(n: usize, x: *const T, step: usize, abs: impl Fn(T) -> R + Copy) -> usize {
    #[inline(always)]
    unsafe fn run<T: Copy, R: Copy + PartialOrd>(n: usize, x: *const T, step: usize, abs: impl Fn(T) -> R) -> usize {
        // SAFETY: the caller's; every i is below n.
        let at = |i: usize| abs(unsafe { x.add(i * step).read_unaligned() });
        let (mut max, mut found) = (at(0), 0);
        // Sixteen lanes find the largest of each block, and only the first block with the largest is searched again.
        for start in (0..n).step_by(512) {
            let len = (n - start).min(512);
            let mut lanes = [max; 16];
            for block in 0..len / 16 { for (k, m) in lanes.iter_mut().enumerate() { let v = at(start + block * 16 + k); *m = if v > *m { v } else { *m } } }
            let rest = (start + len / 16 * 16..start + len).map(at);
            let peak = lanes.into_iter().chain(rest).fold(max, |m, v| if v > m { v } else { m });
            if peak > max { (max, found) = (peak, start) }
        }
        // Only a first element that is not a number equals nothing.
        (found..n.min(found + 512)).find(|&i| at(i) == max).unwrap_or(0)
    }
    // SAFETY: the caller's. Adjacent elements get their own copy of the loop.
    unsafe { if step == 1 { fastest!(run(n, x, 1, abs)) } else { run(n, x, step, abs) } }
}

fn scaled_norm(components: impl Iterator<Item = f64>) -> f64 {
    let (mut scale, mut sum) = (0.0, 0.0);
    let mut components = components.map(f64::abs);
    while let Some(abs) = components.next() {
        // Infinity stays unless an element that is not a number follows.
        if !abs.is_finite() { return components.fold(abs, |sum, abs| sum + abs) }
        if abs > scale {
            let ratio = scale / abs;
            sum = 1.0 + sum * ratio * ratio;
            scale = abs;
        } else if abs > 0.0 {
            let ratio = abs / scale;
            sum += ratio * ratio;
        }
    }
    scale * sum.sqrt()
}

macro_rules! reduction_f77 { ($fortran:ident, $cblas:ident, $ty:ty, $ret:ty) => {
    #[no_mangle] pub unsafe extern "C" fn $fortran(n: *const BlasInt, x: *const $ty, inc: *const BlasInt) -> $ret {
        if [n, inc].into_iter().any(|p| !given(p)) { return <$ret>::default() }
        // SAFETY: Fortran caller supplies the scalar arguments by reference.
        unsafe { $cblas(*n, x, *inc) }
    }
}; }

macro_rules! reductions {
    ($ty:ty, $real:ty, $abs:expr, $components:expr, $asum:ident, $fasum:ident, $norm:ident, $fnorm:ident, $imax:ident, $fimax:ident) => {
        #[no_mangle] pub unsafe extern "C" fn $asum(n: BlasInt, x: *const $ty, inc: BlasInt) -> $real {
            if inc <= 0 { return 0.0 }
            let Some(v) = Vector::new(n, x, inc) else { return 0.0 };
            // SAFETY: each indexed element is initialized per the ABI; stride gaps are not read.
            unsafe { sum(0.0, v.len, v.line(x), v.line(x), |x, _| ($abs)(x)) }
        }

        #[no_mangle] pub unsafe extern "C" fn $norm(n: BlasInt, x: *const $ty, inc: BlasInt) -> $real {
            let Some(v) = Vector::new(n, x, inc) else { return 0.0 };
            // SAFETY: each indexed element is initialized per the ABI; stride gaps are not read.
            let squares = unsafe { sum(0.0, v.len, v.line(x), v.line(x), |x, _| ($components)(x).iter().map(|v| v * v).sum::<f64>()) };
            // No square has overflowed, and what the tiny ones lost does not count.
            if (1e-270..=f64::MAX).contains(&squares) { return squares.sqrt() as $real }
            // SAFETY: as above.
            let parts = v.indices().flat_map(|i| ($components)(unsafe { x.add(i).read_unaligned() }));
            scaled_norm(parts) as $real
        }

        #[no_mangle] pub unsafe extern "C" fn $imax(n: BlasInt, x: *const $ty, inc: BlasInt) -> usize {
            if inc <= 0 { return 0 }
            let Some(v) = Vector::new(n, x, inc) else { return 0 };
            // SAFETY: as in the loop below, which is faster for a few elements.
            if v.len >= 16 { return unsafe { first_largest(v.len, x, inc as usize, $abs) } }
            // SAFETY: positive validated length and initialized entries at the vector's live offsets.
            let mut max = ($abs)(unsafe { x.read_unaligned() });
            let mut best = 0;
            for (j, i) in v.indices().enumerate().skip(1) {
                // SAFETY: only live elements are read.
                let abs = ($abs)(unsafe { x.add(i).read_unaligned() });
                if abs > max { best = j; max = abs; }
            }
            best
        }

        reduction_f77!($fasum, $asum, $ty, $real);
        reduction_f77!($fnorm, $norm, $ty, $real);
        #[no_mangle] pub unsafe extern "C" fn $fimax(n: *const BlasInt, x: *const $ty, inc: *const BlasInt) -> BlasInt {
            if [n, inc].into_iter().any(|p| !given(p)) { return 0 }
            // SAFETY: valid Fortran scalar references and a vector supplied by the caller.
            unsafe {
                if *inc <= 0 || Vector::new(*n, x, *inc).is_none() { return 0 }
                $imax(*n, x, *inc) as BlasInt + 1
            }
        }
    };
}

reductions!(f32, f32, f32::abs, |x| [f64::from(x)], cblas_sasum, sasum_, cblas_snrm2, snrm2_, cblas_isamax, isamax_);
reductions!(f64, f64, f64::abs, |x| [x], cblas_dasum, dasum_, cblas_dnrm2, dnrm2_, cblas_idamax, idamax_);
reductions!([f32; 2], f32, |[r, i]: [f32; 2]| r.abs() + i.abs(), |x: [f32; 2]| x.map(f64::from),
    cblas_scasum, scasum_, cblas_scnrm2, scnrm2_, cblas_icamax, icamax_);
reductions!([f64; 2], f64, |[r, i]: [f64; 2]| r.abs() + i.abs(), |x| x,
    cblas_dzasum, dzasum_, cblas_dznrm2, dznrm2_, cblas_izamax, izamax_);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_largest_element() {
        macro_rules! check { ($imax:ident, $element:expr, $abs:expr) => {
            for n in (1..=40).chain([511, 512, 513, 1023, 1024, 1025, 1550]) {
                for step in [1, 2] {
                    // Zeros of both signs and many ties. The elements that the step skips are larger.
                    let mut x = vec![$element(f64::INFINITY); n * step];
                    for i in 0..n { x[i * step] = $element([0.0, -0.0, 1.0, -1.0, -0.0][i % 5]) }
                    let places = [0, 1, 15, 16, 17, n / 2, 511, 512, 1023, 1024, n - 1].map(|i| i.min(n - 1) * step);
                    for (p, q) in places.into_iter().flat_map(|p| places.map(|q| (p, q))) {
                        for (a, b) in [(7.0, -7.0), (7.0, 8.0), (f64::NAN, 7.0), (7.0, f64::NAN), (f64::NAN, -f64::INFINITY)] {
                            let old = (x[p], x[q]);
                            (x[p], x[q]) = ($element(a), $element(b));
                            let mut best = 0;
                            for i in 1..n { if $abs(x[i * step]) > $abs(x[best * step]) { best = i } }
                            // SAFETY: n elements, each `step` after the last.
                            let found = unsafe { $imax(n as BlasInt, x.as_ptr(), step as BlasInt) };
                            assert_eq!(found, best, "n {n}, step {step}, {a} at {p}, {b} at {q}");
                            (x[q], x[p]) = (old.1, old.0);
                        }
                    }
                }
            }
        }; }
        check!(cblas_isamax, |v| v as f32, f32::abs);
        check!(cblas_idamax, |v| v, f64::abs);
        check!(cblas_icamax, |v| [v as f32 * 0.25, v as f32 * -0.75], |[r, i]: [f32; 2]| r.abs() + i.abs());
        check!(cblas_izamax, |v| [v * 0.25, v * -0.75], |[r, i]: [f64; 2]| r.abs() + i.abs());
    }
}
