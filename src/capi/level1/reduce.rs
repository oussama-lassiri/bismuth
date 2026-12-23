use super::{given, BlasInt, Vector};
use crate::loops::sum;

fn scaled_norm(components: impl Iterator<Item = f64>) -> f64 {
    let (mut scale, mut sum) = (0.0, 0.0);
    for abs in components.map(f64::abs) {
        if !abs.is_finite() { return abs }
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
